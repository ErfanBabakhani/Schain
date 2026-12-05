"""The EXPAND loop.

    seeds -> frontier -> tier queries -> retrieval -> origin filter -> rank
          -> process multiple docs (per-entity + global budgets)
          -> Prompt 1 -> Prompt 2 -> validate -> facts -> edge_support
          -> frontier from expansion-relevant suppliesTo -> next tier

The frontier lives in SQLite, so an interrupted run continues where it stopped instead of
restarting from the seeds.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import numpy as np

from .. import state
from ..config import REPO_ROOT, seed_entities, storage_path
from ..run_config import ensure_run_snapshot
from ..kg.relation_evidence import (
    classify_supply_direction,
    UPSTREAM_EXPLICIT,
    DOWNSTREAM_EXPLICIT,
    DIRECTION_AMBIGUOUS,
    load_relation_evidence,
)
from .budget import (
    entity_document_limits,
    breadth_caps,
    remaining_target_reserve,
    documents_per_run_limit,
    scheduling_batch_sizes,
)
from .telemetry import (
    empty_prompt1_drop_counts,
    graph_growth_snapshot,
    low_discovery_yield_warning,
    premature_discovery_exhaustion_warning,
    rejection_category_counts,
)
from ..documents import make_document
from ..kg.facts import FACT_COLUMNS
from ..kg.support import load_edge_support, refresh_edge_support
from ..kg.extract import build_snippet_batch_prompt, extract_snippet_batch
from ..pipeline import process_document
from ..sources import manifest as mf
from ..sources.retrieve import document_kwargs_from_result, retrieve_for_entity
from ..sources.retrieve import fetch_selected_full_text
from ..sources.ranking import discovery_candidate_is_meaningful
from ..sources.origin import origin_name_variants
from .adaptive import LinUCB, build_document_contexts, choose_action, normalize_reward
from ..llm.provider import InputBudgetLLM, InputTokenBudgetExceeded, RuntimeDeadlineExceeded, load_tokenizer
from .input_budget import budgeted_llm
from .frontier import discover_upstream, seed_frontier

logger = logging.getLogger(__name__)

DEFAULT_MAX_CONSECUTIVE_FAILURES = 5


def _facts_for_entity(config: dict[str, Any], connection, entity_key: str) -> pd.DataFrame:
    """Facts extracted from the documents retrieved for this entity."""
    path = storage_path(config, "extracted_facts")
    if not path.exists():
        return pd.DataFrame(columns=FACT_COLUMNS)
    doc_ids = state.document_ids_for_entity(connection, entity_key)
    if not doc_ids:
        return pd.DataFrame(columns=FACT_COLUMNS)
    frame = pd.read_parquet(path)
    return frame[frame.doc_id.isin(doc_ids)].reset_index(drop=True)


def _entity_document_limits(expansion: dict[str, Any], tier: int = 0) -> tuple[int, int]:
    """Compatibility wrapper around the tier-aware policy."""
    return entity_document_limits(expansion, tier)


def _record_adaptive_decision(config, run_id, record) -> None:
    path = Path(config.get("storage", {}).get("logs", REPO_ROOT / "logs"))
    path.mkdir(parents=True, exist_ok=True)
    with (path / f"adaptive_decisions_{run_id}.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=float) + "\n")
    if online := config.get("_online_recorder"):
        online.emit("adaptive_decision", **record)


def _affordable_action_indices(indices, choices, choice_details, remaining_tokens, max_count=None):
    selected = []
    reserved = 0
    for index in indices:
        if max_count is not None and len(selected) >= max_count:
            break
        action = choices[index]
        cost = int(choice_details[index][1].get(action) or 0)
        if reserved + cost > remaining_tokens:
            continue
        selected.append(index)
        reserved += cost
    return selected


def _release_adaptive_reservation(connection, run_id, decision_data) -> None:
    reserved = int(decision_data.get("reserved_cost", 0))
    if not reserved:
        return
    key = f"input_budget:{run_id}"
    budget = state.run_value(connection, key)
    budget["reserved_estimate"] = max(0, int(budget["reserved_estimate"]) - reserved)
    state.set_run_value(connection, key, budget)
    decision_data["reserved_cost"] = 0


def _record_virtual_queue_update(connection, run_id, *, before, after, input_tokens, candidates):
    key = f"adaptive_virtual_queue_history:{run_id}"
    history = state.run_value(connection, key, [])
    history.append({
        "queue_before": before, "queue_after": after,
        "input_tokens": int(input_tokens), "candidate_count": int(candidates),
    })
    state.set_run_value(connection, key, history)


def _settle_adaptive_cost(connection, run_id, decision_data, selection_cfg, *,
                          actual_cost=None) -> None:
    """Release the action reservation and pace using measured proxy request cost."""
    if decision_data.get("cost_settled"):
        return
    _release_adaptive_reservation(connection, run_id, decision_data)
    budget_key = f"input_budget:{run_id}"
    budget = state.run_value(connection, budget_key)
    queue_spent_key = f"adaptive_queue_spent:{run_id}"
    previous_spend = int(state.run_value(connection, queue_spent_key, 0))
    spent_delta = (max(0, int(budget["spent_estimate"]) - previous_spend)
                   if actual_cost is None else max(0, int(actual_cost)))
    queue_key = f"adaptive_virtual_price:{run_id}"
    price = float(state.run_value(connection, queue_key, decision_data["decision"]["queue_before"]))
    target = float(selection_cfg["target_tokens_per_candidate"])
    reference = float(selection_cfg.get("cost_reference_tokens", 1000))
    updated_price = max(0.0, price + (spent_delta - target) / reference)
    state.set_run_value(connection, queue_key, updated_price)
    state.set_run_value(connection, queue_spent_key, int(budget["spent_estimate"]))
    _record_virtual_queue_update(
        connection, run_id, before=price, after=updated_price,
        input_tokens=spent_delta, candidates=1,
    )
    decision_data["cost_settled"] = True


def _settle_adaptive_skips(connection, run_id, count, selection_cfg) -> None:
    budget = state.run_value(connection, f"input_budget:{run_id}")
    queue_spent_key = f"adaptive_queue_spent:{run_id}"
    previous_spend = int(state.run_value(connection, queue_spent_key, 0))
    allocated = max(0, int(budget["spent_estimate"]) - previous_spend)
    queue_key = f"adaptive_virtual_price:{run_id}"
    price = float(state.run_value(connection, queue_key,
                                  selection_cfg.get("initial_virtual_queue", 0.0)))
    target = float(selection_cfg["target_tokens_per_candidate"])
    reference = float(selection_cfg.get("cost_reference_tokens", 1000))
    updated_price = max(0.0, price + (allocated - count * target) / reference)
    state.set_run_value(connection, queue_key, updated_price)
    state.set_run_value(connection, queue_spent_key, int(budget["spent_estimate"]))
    _record_virtual_queue_update(
        connection, run_id, before=price, after=updated_price,
        input_tokens=allocated, candidates=count,
    )


def _finish_adaptive_reservations(connection, run_id, decisions, selection_cfg, *, defer_batch=False):
    for decision_data in decisions:
        _release_adaptive_reservation(connection, run_id, decision_data)
        batch_share = int(decision_data.get("batch_input_tokens", 0))
        if batch_share and not defer_batch and not decision_data.get("cost_settled"):
            _settle_adaptive_cost(
                connection, run_id, decision_data, selection_cfg, actual_cost=batch_share,
            )


def _quality_summary(config: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    """Build the CLI quality block from persisted artifacts."""
    facts_path = storage_path(config, "extracted_facts")
    rejected_path = storage_path(config, "rejected_facts")
    support = load_edge_support(config)
    facts_n = len(pd.read_parquet(facts_path)) if facts_path.exists() else 0
    rejected_n = len(pd.read_parquet(rejected_path)) if rejected_path.exists() else 0
    status_counts: dict[str, int] = {}
    frontier_eligible = 0
    expansion_edges = 0
    if not support.empty and "quality_status" in support.columns:
        for status, count in support.quality_status.value_counts().items():
            status_counts[str(status)] = int(count)
        frontier_eligible = int(support.frontier_eligible.fillna(False).sum())
        if "expansion_relevant" in support.columns:
            expansion_edges = int(support.expansion_relevant.fillna(False).sum())

    known = unknown = full_text = snippet = 0
    if facts_path.exists() and facts_n:
        facts = pd.read_parquet(facts_path)
        if "source_known" in facts.columns:
            known_flags = facts.source_known.eq(True)
            known = int(known_flags.sum())
            unknown = int((~known_flags).sum())
        if "content_source" in facts.columns:
            full_text = int((facts.content_source == "full_text").sum())
            snippet = int((facts.content_source == "title_snippet").sum())

    return {
        "discovery_documents": summary.get("documents_processed_cumulative", summary.get("documents_processed", 0)),
        "discovery_document_budget": documents_per_run_limit(config.get("expansion") or {}) or 0,
        "documents_processed_this_run": summary.get("documents_processed_this_run", summary.get("documents_processed", 0)),
        "lifetime_documents_processed": summary.get("lifetime_documents_processed",
                                                   summary.get("documents_processed_cumulative", 0)),
        "facts_accepted": facts_n,
        "facts_rejected": rejected_n,
        "accepted_unique_facts": facts_n,
        "rejected_unique_facts": rejected_n,
        "semantic_edges": len(support) if support is not None and not support.empty else 0,
        "quality_status": status_counts,
        "frontier_eligible_edges": frontier_eligible,
        "expansion_relevant_edges": expansion_edges,
        "known_source_evidence_items": known,
        "unknown_source_evidence_items": unknown,
        "full_text_evidence": full_text,
        "snippet_only_evidence": snippet,
        "documents_by_origin_entity": summary.get("documents_by_origin") or {},
        "elapsed_seconds": summary.get("elapsed_seconds"),
        "stop_reason": summary.get("stop_reason"),
    }


def _frontier_completion(
    connection,
    max_tier: int,
    stop_reason: Optional[str],
    *,
    lifetime_documents: int = 0,
    documents_this_run: int = 0,
) -> dict[str, Any]:
    """Experiment is complete only when no expandable PENDING/PROCESSING work remains."""
    counts = state.frontier_counts(connection)
    pending = int(state.pending_frontier_count(connection, max_tier))
    processing = int(counts.get(state.PROCESSING, 0) or 0)
    done = int(counts.get(state.DONE, 0) or 0)
    failed = int(counts.get(state.FAILED, 0) or 0)
    # Terminal rows (tier >= max_tier or expandable=0) must not block completion.
    terminal = int(connection.execute(
        "SELECT COUNT(*) FROM frontier WHERE expandable=0 OR tier>=?",
        (max_tier,),
    ).fetchone()[0])
    tiers = state.frontier_tier_counts(connection)
    highest = max((t for t in tiers if t is not None), default=0)
    complete = pending == 0 and processing == 0
    # Runtime / document ceilings pause work — they never mean experiment complete.
    if stop_reason in (
        "runtime_budget", "runtime_reserve", "max_documents", "document_budget",
    ):
        complete = False if (pending > 0 or processing > 0) else complete
    return {
        "complete": complete,
        "stop_reason": stop_reason,
        "pending_frontier": pending,
        "pending_expandable_frontier": pending,
        "terminal_frontier": terminal,
        "processing_frontier": processing,
        "done_frontier": done,
        "failed_frontier": failed,
        "highest_reached_tier": highest,
        "highest_discovery_tier": highest,
        "lifetime_documents_processed": lifetime_documents,
        "documents_processed_this_run": documents_this_run,
    }


def _persisted_graph_counts(config: dict[str, Any], connection) -> dict[str, int]:
    """Accurate graph-size signals from persisted facts/frontier (works with --no-neo4j)."""
    facts_path = storage_path(config, "extracted_facts")
    support = load_edge_support(config)
    accepted_facts = 0
    subject_object_ids: set[str] = set()
    if facts_path.exists():
        facts = pd.read_parquet(facts_path)
        accepted_facts = len(facts)
        if not facts.empty:
            for col in ("subject_id", "object_id"):
                if col in facts.columns:
                    subject_object_ids.update(str(v) for v in facts[col].dropna().tolist())
    tiered = sum(state.frontier_tier_counts(connection).values())
    frontier_ids = {
        str(row["entity_key"])
        for row in connection.execute("SELECT entity_key FROM frontier").fetchall()
    }
    total_nodes = len(subject_object_ids | frontier_ids) if subject_object_ids or frontier_ids else tiered
    context_nodes = max(0, total_nodes - tiered)
    expansion_edges = 0
    supply_core = 0
    total_edges = 0
    if support is not None and not support.empty:
        total_edges = len(support)
        if "expansion_relevant" in support.columns:
            expansion_edges = int(support.expansion_relevant.fillna(False).sum())
        if "frontier_eligible" in support.columns:
            supply_core = int(support.frontier_eligible.fillna(False).sum())
        elif expansion_edges:
            supply_core = expansion_edges
    return {
        "total_nodes": total_nodes,
        "tiered_nodes": tiered,
        "context_nodes": context_nodes,
        "total_edges": total_edges,
        "supply_chain_core_edges": supply_core,
        "expansion_relevant_edges": expansion_edges,
        "accepted_facts": accepted_facts,
    }


def print_quality_summary(quality: dict[str, Any]) -> None:
    status = quality.get("quality_status") or {}
    lines = [
        "SChain Quality Summary",
        "----------------------",
        f"Discovery documents       : {quality.get('discovery_documents')} / "
        f"{quality.get('discovery_document_budget') or '∞'}",
        f"Facts accepted            : {quality.get('facts_accepted')}",
        f"Facts rejected            : {quality.get('facts_rejected')}",
        f"Semantic edges            : {quality.get('semantic_edges')}",
        f"Accepted                  : {status.get('accepted', 0)}",
        f"Accepted (high reputation): {status.get('accepted_high_reputation', 0)}",
        f"Contested                 : {status.get('contested', 0)}",
        f"Frontier eligible edges   : {quality.get('frontier_eligible_edges')}",
        f"Expansion-relevant edges  : {quality.get('expansion_relevant_edges')}",
        f"Known-source evidence     : {quality.get('known_source_evidence_items')}",
        f"Unknown-source evidence   : {quality.get('unknown_source_evidence_items')}",
        f"Full-text evidence        : {quality.get('full_text_evidence')}",
        f"Snippet-only evidence     : {quality.get('snippet_only_evidence')}",
        f"Elapsed time              : {quality.get('elapsed_seconds')}s",
        f"Stop reason               : {quality.get('stop_reason')}",
    ]
    for line in lines:
        logger.info(line)


def _origin_edge_keys(config, entity_key: str) -> set[str]:
    support = load_edge_support(config)
    if support.empty:
        return set()
    mask = (support.object_id == entity_key) & (support.frontier_eligible == True)
    return set(support.loc[mask, "edge_key"].tolist())


def _set_rescue_mode(connection, entity_key: str, enabled: bool) -> None:
    connection.execute(
        "UPDATE frontier SET rescue_mode=? WHERE entity_key=?",
        (1 if enabled else 0, entity_key),
    )
    connection.commit()


def _admit_above_target(
    *,
    used: int,
    target: int,
    hard: int,
    direction: str,
    existing_keys: set[str],
    zero_gain: int,
    patience: int,
    min_docs: int,
    rescue_enabled: bool,
    connection,
    config: dict[str, Any],
    max_documents: int,
    source_domains: int = 0,
    query_families: int = 0,
    min_source_domains: int = 0,
    min_query_families: int = 0,
) -> tuple[bool, Optional[str], bool]:
    """Return (admit, stop_reason, rescue_active).

    TARGET is a normal allocation checkpoint, not an unconditional stop.
    MAX is the useful spend ceiling. Zero-yield entities escalate to MAX.
    Productive entities may continue above target when strong candidates remain
    and deeper-tier reservation allows it.
    """
    if not target or used < target:
        return True, None, False
    if hard and used >= hard:
        return False, "entity_document_cap", bool(not existing_keys)
    if max_documents and connection is not None:
        reserve = remaining_target_reserve(connection, config)
        # max_documents here is the remaining allowance for THIS run (caller-adjusted).
        if max_documents <= reserve:
            return False, "deeper_tier_budget_reserve", False

    zero_yield = not existing_keys
    if zero_yield and rescue_enabled:
        # Rescue: keep spending competitive (non-downstream) candidates up to hard.
        return True, None, True

    # CASE D / A: productive entity with remaining high-quality upstream candidates.
    source_coverage_met = (
        source_domains >= min_source_domains and query_families >= min_query_families
    )
    if existing_keys and direction == UPSTREAM_EXPLICIT and (not hard or used < hard):
        if used >= max(target, min_docs) and zero_gain >= patience and source_coverage_met:
            return False, "diminishing_returns", False
        return True, None, False

    if direction != UPSTREAM_EXPLICIT:
        # CASE B: one supplier already found — allow bounded ambiguous continuation.
        if len(existing_keys) == 1 and direction == DIRECTION_AMBIGUOUS and (not hard or used < hard):
            return True, None, False
        return False, "target_met_no_strong_upstream_candidate", False

    if used >= max(target, min_docs) and zero_gain >= patience and source_coverage_met:
        return False, "diminishing_returns", False
    return True, None, False


_ESCALATION_LADDER = (
    ("primary", ["directional", "broad"]),
    ("rescue", ["directional", "broad", "component"]),
    ("llm_planned", ["directional", "broad", "component", "llm_planned"]),
    ("official", ["directional", "broad", "component", "llm_planned", "official_pdf"]),
)


def _escalation_stages_for(connection, entity_key: str) -> list[str]:
    row = connection.execute(
        "SELECT escalation_stage FROM frontier WHERE entity_key=?", (entity_key,),
    ).fetchone()
    label = (row["escalation_stage"] if row and "escalation_stage" in row.keys() else None) or "primary"
    for name, stages in _ESCALATION_LADDER:
        if name == label:
            return list(stages)
    return list(_ESCALATION_LADDER[0][1])


def _advance_escalation(
    connection, entity_key: str, *, max_rounds: int | None = None,
) -> Optional[str]:
    row = connection.execute(
        "SELECT escalation_stage FROM frontier WHERE entity_key=?", (entity_key,),
    ).fetchone()
    current = (row["escalation_stage"] if row and "escalation_stage" in row.keys() else None) or "primary"
    labels = [name for name, _ in _ESCALATION_LADDER]
    if max_rounds is not None:
        labels = labels[:max(1, min(len(labels), int(max_rounds)))]
    if current not in labels:
        current = "primary"
    idx = labels.index(current)
    if idx >= len(labels) - 1:
        return None
    nxt = labels[idx + 1]
    connection.execute(
        "UPDATE frontier SET escalation_stage=?, rescue_mode=1 WHERE entity_key=?",
        (nxt, entity_key),
    )
    connection.commit()
    return nxt


def _usage_metrics(connection, config=None) -> dict[str, Any]:
    rows = connection.execute("SELECT * FROM expansion_document_usage").fetchall()
    metrics = {"documents_selected": len({r["doc_id"] for r in rows}),
               "documents_completed": len({r["doc_id"] for r in rows if r["completed"]}),
               "document_attempts": sum(r["attempts"] for r in rows),
               "document_seconds": sum(r["elapsed_seconds"] for r in rows)}
    for key in ("extraction_chunks", "extraction_calls", "extraction_cache_hits",
                "extraction_retries", "candidate_facts", "accepted_facts", "rejected_facts"):
        metrics[key] = sum((json.loads(r["metrics_json"] or "{}") or {}).get(key, 0) or 0 for r in rows)
    attempts = metrics["document_attempts"]
    metrics["average_seconds_per_attempt"] = metrics["document_seconds"] / attempts if attempts else None
    if config is not None:
        # Per-document meters include failed calls and cache-hit resumes. Their
        # cumulative totals are more accurate than adding the latest return values.
        meter_dir = storage_path(config, "extractions") / "metrics"
        meters = []
        for doc_id in {row["doc_id"] for row in rows}:
            path = meter_dir / f"{doc_id}.json"
            if path.exists():
                try:
                    meters.append(json.loads(path.read_text(encoding="utf-8")))
                except (ValueError, OSError):
                    logger.warning("unreadable document metrics: %s", path)
        metrics["llm_calls"] = sum(int(m.get("total_llm_calls") or 0) for m in meters)
        metrics["documents_with_llm_metrics"] = len(meters)
        metrics["average_llm_calls_per_metered_document"] = metrics["llm_calls"] / len(meters) if meters else None
    return metrics


def run_expand(
    config: dict[str, Any], connection, llm, ontology: dict[str, Any], driver=None,
    checkpoint_manager=None, *, allowed_entity_keys: Optional[set[str]] = None,
    initialize_seeds: bool = True, retrieval_checkpoint=None,
    document_checkpoint_sink=None,
    should_pause=None,
    max_total_documents=None,
    progress_sink=None, benchmark=None,
) -> dict[str, Any]:
    """Expand under persisted budgets; all accepted facts survive scheduling stops.

    Runtime is enforced at cancellable unit boundaries. An in-flight model call can
    finish after the deadline; observed timings prevent starting likely overruns.
    """
    ensure_run_snapshot(config)
    expansion, runtime = config.get("expansion", {}), config.get("runtime", {})
    max_tier = int(expansion.get("max_tier", 3))
    # Per-run document ceiling pauses the run; lifetime usage remains in SQLite.
    max_documents = documents_per_run_limit(expansion)
    max_seconds = float(runtime.get("max_minutes") or 0) * 60
    max_failures = int(runtime.get("max_consecutive_failures", DEFAULT_MAX_CONSECUTIVE_FAILURES))
    max_attempts = int(runtime.get("max_document_attempts", 2))
    retrieval_cfg = expansion.get("retrieval") or {}
    selection_cfg = expansion.get("selection") or {}
    adaptive = selection_cfg.get("policy", "legacy") == "adaptive_linucb"
    aligned_mode = selection_cfg.get("policy") == "aligned_linucb"
    online = benchmark if getattr(benchmark, "online", False) else None
    if online:
        from ..benchmark_online import checkpoint_adaptive
    relation_policy = load_relation_evidence(
        ((config.get("validation") or {}).get("evidence") or {}).get("policy_file"))
    patience = int(retrieval_cfg.get("zero_gain_patience", 3))
    min_docs = int(retrieval_cfg.get("min_documents_before_diminishing_returns", 3))
    min_source_domains = int(retrieval_cfg.get("min_source_domains_before_stop", 0))
    min_query_families = int(retrieval_cfg.get("min_query_families_before_stop", 0))
    rescue_enabled = bool(retrieval_cfg.get("zero_yield_rescue", True))
    prompt1_drops = empty_prompt1_drop_counts()
    entity_stop_reasons: dict[str, int] = {}
    zero_yield_origins = 0
    graph_growth: list[dict[str, Any]] = []
    started = time.monotonic()
    elapsed_before = float(state.run_value(connection, "elapsed_seconds", 0))
    docs_at_run_start = state.document_usage_count(connection)
    run_new_claims_by_tier: dict[int, int] = {}
    run_id = state.run_value(connection, "run_id") or datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S_%f")
    state.set_run_value(connection, "run_id", run_id)
    adaptive_model = None
    adaptive_state_key = f"adaptive_model:{run_id}"
    input_budget_key = f"input_budget:{run_id}"
    budget_limit = selection_cfg.get("total_input_tokens")
    llm_config = config.get("llm") or {}
    tokenizer_model = str(llm_config.get("tokenizer_model") or llm_config.get("model") or "")
    if (adaptive or aligned_mode) and llm is None:
        raise ValueError("adaptive selection requires a configured LLM")
    budget_tokenizer = None
    if budget_limit is not None and llm is not None:
        budget_tokenizer = (benchmark.tokenizer if benchmark is not None
                            else load_tokenizer(tokenizer_model))
    if (adaptive or aligned_mode) and budget_limit is None:
        raise ValueError("adaptive selection requires expansion.selection.total_input_tokens")

    def check_aligned_request():
        if should_pause is not None and should_pause():
            from ..benchmark_online import BenchmarkPaused

            raise BenchmarkPaused("aligned selection pause requested")
        if max_seconds and elapsed_before + time.monotonic() - started >= max_seconds:
            raise RuntimeDeadlineExceeded("aligned selection runtime limit reached")

    if budget_limit is not None:
        request_hooks = ({"observer": online.emit, "before_request": online.check_time} if online else {})
        if aligned_mode and not online:
            request_hooks["before_request"] = check_aligned_request
        llm = budgeted_llm(config, connection, run_id, llm, budget_tokenizer, tokenizer_model,
                           strict=benchmark is not None or aligned_mode,
                           **request_hooks)
    if adaptive and not isinstance(llm, InputBudgetLLM):
        raise ValueError("adaptive selection requires tokenizer-based InputBudgetLLM accounting")
    if adaptive:
        model_data = state.run_value(connection, adaptive_state_key)
        adaptive_model = LinUCB.from_dict(model_data) if model_data else LinUCB(
            ridge_lambda=float(selection_cfg.get("ridge_lambda", 1.0)),
            alpha=float(selection_cfg.get("linucb_alpha", 0.5)),
        )
        if (adaptive_model.ridge_lambda != float(selection_cfg.get("ridge_lambda", 1.0)) or
                adaptive_model.alpha != float(selection_cfg.get("linucb_alpha", 0.5))):
            raise ValueError("adaptive model settings changed; start a fresh EXPAND state")
        state.set_run_value(connection, adaptive_state_key, adaptive_model.to_dict())
    aligned = None
    if aligned_mode:
        from .aligned import AlignedJournal, settings
        from .aligned_expand import open_arrival, run_arrival

        config["_strict_selection_feedback"] = True
        aligned = AlignedJournal(connection, settings(selection_cfg), budget_limit)
    log_dir = Path(config.get("storage", {}).get("logs", REPO_ROOT / "logs"))
    manifest = mf.RetrievalManifest(log_dir / f"retrieval_manifest_{run_id}.csv", run_id)
    requeued = state.requeue_stale_processing(connection)
    if requeued:
        logger.info("returned %d interrupted frontier entries to pending", requeued)
    if initialize_seeds:
        seed_frontier(connection, config, ontology)
    # Legacy permanent beam-exclusion markers must not block resume.
    connection.execute(
        "UPDATE frontier SET stop_reason=NULL WHERE status=? AND stop_reason='frontier_beam_cap'",
        (state.PENDING,),
    )
    connection.commit()
    # A crash may occur after pipeline persistence and before usage bookkeeping.
    for doc in connection.execute("SELECT doc_id FROM documents WHERE status IN (?, ?)",
                                  (state.COMMITTED, state.RESOLVED if driver is None else state.COMMITTED)).fetchall():
        state.reconcile_completed_usage(connection, doc["doc_id"])
    # Existing legacy checkpoints may include terminal nodes as pending Companies.
    connection.execute("UPDATE frontier SET status=?, expandable=0, stop_reason='terminal_tier' WHERE tier>=?", (state.DONE, max_tier))
    connection.commit()
    # Repair the crash window between accepted fact persistence and frontier update,
    # even if the resumed run has no document/runtime budget left for more work.
    if storage_path(config, "extracted_facts").exists():
        refresh_edge_support(config)
        for known_tier in range(max_tier):
            parents = connection.execute("SELECT * FROM frontier WHERE tier=?", (known_tier,)).fetchall()
            for parent in parents:
                discover_upstream(connection, config, ontology, parent["entity_name"],
                    parent["entity_key"], known_tier, pd.DataFrame(columns=FACT_COLUMNS))
    summary = {"entities_expanded": 0, "documents_processed": 0, "documents_skipped": 0,
               "documents_failed": 0, "facts": 0, "nodes_merged": 0,
               "relationships_merged": 0, "accepted_supply_edges": 0,
               "discovered": {}, "documents_by_origin": {}, "stop_reason": None}
    consecutive_failures = 0
    pending_adaptive_decisions = []

    def elapsed():
        return elapsed_before + time.monotonic() - started

    def checkpoint_time():
        state.set_run_value(connection, "elapsed_seconds", elapsed())

    def time_reason(*, estimate=False):
        if should_pause is not None and should_pause():
            return "pause_requested"
        remaining = max_seconds - elapsed()
        if not max_seconds:
            return None
        if remaining <= 0:
            return "runtime_budget"
        if estimate:
            observed = _usage_metrics(connection).get("average_seconds_per_attempt")
            if observed and observed * 1.15 > remaining:
                return "runtime_reserve"
        return None

    def finalize_entity(entity_name, entity_key, tier):
        # Required even after the final admitted document or a deadline: the graph
        # must retain every defensible supplier discovered by completed extraction.
        refresh_edge_support(config)
        facts = _facts_for_entity(config, connection, entity_key)
        found = discover_upstream(connection, config, ontology, entity_name, entity_key, tier, facts)
        if found:
            summary["discovered"].setdefault(entity_name, [])
            summary["discovered"][entity_name] = list(dict.fromkeys(summary["discovered"][entity_name] + found))
            if online:
                online.emit("frontier_discovery", company=entity_name, company_id=entity_key,
                            tier=tier, suppliers=found)
        checkpoint_time()
        manifest.flush()

    try:
        while True:
            stop = time_reason(estimate=True)
            if stop:
                summary["stop_reason"] = stop
                break
            if (online or aligned) and not (aligned and aligned.current) and (
                    state.run_value(connection, input_budget_key)["spent_estimate"] >= budget_limit):
                summary["stop_reason"] = "token_budget"
                break
            allowed = None
            docs_this_run = state.document_usage_count(connection) - docs_at_run_start
            if max_documents and docs_this_run >= max_documents:
                allowed = state.incomplete_usage_entities(connection, max_attempts)
                if not allowed:
                    summary["stop_reason"] = "document_budget"
                    break
            effective_allowed = allowed_entity_keys
            if allowed is not None:
                effective_allowed = (
                    allowed if allowed_entity_keys is None else allowed & allowed_entity_keys
                )
            if aligned and aligned.current:
                # The only open arrival owns the next transaction until it closes.
                effective_allowed = {aligned.current["arrival_id"]}
            row = state.next_frontier_entity(
                connection, max_tier,
                max_expandable_entities_by_tier=scheduling_batch_sizes(expansion),
                run_new_claims_by_tier=run_new_claims_by_tier,
                allowed_entity_keys=effective_allowed,
            )
            if row is None:
                if aligned and aligned.current:
                    raise ValueError("the open aligned arrival is missing from the eligible frontier")
                summary["stop_reason"] = "frontier_empty"
                break
            entity_name, entity_key, tier = row["entity_name"], row["entity_key"], int(row["tier"])
            if online:
                online.emit("frontier_claimed", company=entity_name, company_id=entity_key, tier=tier)
            if int(row["attempts"] or 0) == 1:
                run_new_claims_by_tier[tier] = int(run_new_claims_by_tier.get(tier, 0)) + 1
            if aligned and entity_key in aligned.data["closed"]:
                finalize_entity(entity_name, entity_key, tier)
                state.set_frontier_status(connection, entity_key, state.DONE, stop_reason="aligned_arrival_closed")
                continue
            target, hard = _entity_document_limits(expansion, tier)
            used = state.document_usage_count(connection, entity_key)
            zero_gain = int(row["zero_gain_streak"])
            existing_keys = _origin_edge_keys(config, entity_key)
            logger.info("entity=%s type=%s tier=%s used=%s target=%s max=%s global=%s/%s",
                        entity_name, row["entity_type"], tier, used, target, hard,
                        state.document_usage_count(connection), max_documents or "unlimited")
            if not aligned and hard and used >= hard:
                retryable = entity_key in state.incomplete_usage_entities(connection, max_attempts)
                if not retryable:
                    finalize_entity(entity_name, entity_key, tier)
                    state.set_frontier_status(connection, entity_key, state.DONE, stop_reason="entity_document_cap")
                    continue
            try:
                stages = _escalation_stages_for(connection, entity_key)
                results = [] if aligned and aligned.current else (
                    retrieval_checkpoint.load(entity_key, tier, stages=stages)
                    if retrieval_checkpoint is not None else None
                )
                if results is None:
                    if benchmark is not None and not online:
                        raise RuntimeError(f"missing frozen retrieval for {entity_key} at tier {tier}")
                    if online:
                        llm.benchmark_phase = "retrieval"
                    results = retrieve_for_entity(
                        config, entity_name, entity_key, tier, connection, manifest,
                        llm=llm, escalation_stages=stages,
                        **({"online": online} if online else {}),
                    )
                    if retrieval_checkpoint is not None:
                        retrieval_checkpoint.save(entity_key, tier, results, stages=stages)
            except Exception as error:
                checkpoint_time()
                if aligned and (reason := getattr(error, "stop_reason", None)) in ("runtime_deadline", "pause_requested"):
                    reason = "runtime_budget" if reason == "runtime_deadline" else reason
                    summary["stop_reason"] = reason
                    state.set_frontier_status(connection, entity_key, state.PENDING, stop_reason=reason)
                    break
                if benchmark is not None and getattr(error, "stop_reason", None) != "token_budget":
                    raise
                if getattr(error, "stop_reason", None) == "token_budget":
                    summary["stop_reason"] = "token_budget"
                    state.set_frontier_status(connection, entity_key, state.PENDING,
                                              str(error), stop_reason="token_budget")
                    break
                retriable = int(row["attempts"]) + 1 < int(runtime.get("max_retrieval_attempts", 2))
                state.set_frontier_status(connection, entity_key, state.PENDING if retriable else state.FAILED,
                                          str(error), stop_reason="retrieval_failed")
                continue
            checkpoint_time()
            if aligned:
                if not aligned.current:
                    aligned.sync_nonselection(state.run_value(connection, input_budget_key)["spent_estimate"])
                    open_arrival(aligned, config, ontology, entity_key, tier, entity_name, results)
                stop, totals = run_arrival(aligned, config, llm, ontology, manifest, benchmark, input_budget_key,
                                           time_reason=time_reason, driver=driver,
                                           checkpoint_sink=document_checkpoint_sink, progress_sink=progress_sink)
                for metric, count in totals.items():
                    summary[metric] += count
                if totals["documents_processed"]:
                    summary["documents_by_origin"][entity_name] = totals["documents_processed"]
                finalize_entity(entity_name, entity_key, tier)
                state.set_frontier_status(connection, entity_key, state.PENDING if stop else state.DONE,
                                          stop_reason=stop or "aligned_arrival_closed")
                if stop:
                    summary["stop_reason"] = stop
                    break
                summary["entities_expanded"] += 1
                continue
            if adaptive:
                budget = state.run_value(connection, input_budget_key)
                state.set_run_value(
                    connection, f"adaptive_queue_spent:{run_id}",
                    int(budget["spent_estimate"]),
                )
            reason, retry_pending = "candidate_pool_exhausted", False
            # Incomplete admitted documents must be retried before unseen candidates,
            # even when the global hard ceiling has already been reached.
            prepared = []
            adaptive_decisions = {}
            entity_aliases = origin_name_variants(entity_name, (ontology.get("aliases") or {}).get("Company"))
            for result in results:
                candidate_view = replace(result, text=None) if adaptive else result
                if adaptive:
                    candidate_view.discovery_direction = None
                    if not (candidate_view.title or candidate_view.snippet):
                        _record_adaptive_decision(config, run_id, {
                            "run_id": run_id, "entity_id": entity_key, "entity": entity_name,
                            "tier": tier, "url": result.canonical_source_url or result.url,
                            "policy": "adaptive_linucb", "action": "skip",
                            "skip_reason": "unscorable_missing_title_and_snippet",
                        })
                        decision_key = f"adaptive_candidate_decisions:{run_id}"
                        state.set_run_value(connection, decision_key,
                            int(state.run_value(connection, decision_key, 0)) + 1)
                        action_key = f"adaptive_action_counts:{run_id}"
                        counts = state.run_value(connection, action_key,
                            {"skip": 0, "snippet": 0, "full_text": 0, "both": 0})
                        counts["skip"] += 1
                        state.set_run_value(connection, action_key, counts)
                        _settle_adaptive_skips(connection, run_id, 1, selection_cfg)
                        prompt1_drops["candidate_unusable"] += 1
                        continue
                if not discovery_candidate_is_meaningful(candidate_view, entity_name,
                        aliases=entity_aliases, policy=relation_policy):
                    if benchmark is not None:
                        benchmark.event(entity_key, tier, result, "ineligible")
                    prompt1_drops["candidate_unusable"] += 1
                    continue
                direction = (
                    classify_supply_direction(entity_name, candidate_view.document_text(),
                                               aliases=entity_aliases, policy=relation_policy)
                    if adaptive else
                    (getattr(result, "discovery_direction", None)
                     or getattr(result, "_discovery_direction", None)
                     or classify_supply_direction(entity_name, candidate_view.document_text(),
                                                  aliases=entity_aliases, policy=relation_policy))
                )
                if direction == DOWNSTREAM_EXPLICIT:
                    if benchmark is not None:
                        benchmark.event(entity_key, tier, result, "ineligible")
                    prompt1_drops["downstream_only"] += 1
                    continue
                if adaptive:
                    try:
                        document = make_document(candidate_view.document_text(),
                                                 **document_kwargs_from_result(candidate_view))
                    except ValueError:
                        prompt1_drops["candidate_unusable"] += 1
                        continue
                    known = state.find_document(connection, document["content_hash"], document.get("source_url"))
                    doc_id = known["doc_id"] if known else document["doc_id"]
                    usage = state.document_usage(connection, doc_id, entity_key)
                    unfinished = usage is not None and not usage["completed"] and state.document_attempt_count(connection, doc_id) < max_attempts
                    prepared.append((not unfinished, result, direction, document, known, usage, doc_id))
                    continue
                try:
                    document = make_document(result.document_text(), **document_kwargs_from_result(result))
                except ValueError:
                    prompt1_drops["candidate_unusable"] += 1
                    continue
                known = state.find_document(connection, document["content_hash"], document.get("source_url"))
                doc_id = known["doc_id"] if known else document["doc_id"]
                usage = state.document_usage(connection, doc_id, entity_key)
                unfinished = usage is not None and not usage["completed"] and state.document_attempt_count(connection, doc_id) < max_attempts
                prepared.append((not unfinished, result, direction, document, known, usage, doc_id))
            prepared.sort(key=lambda item: item[0])
            candidate_count = len(prepared)
            if adaptive:
                seen_key = f"adaptive_seen:{run_id}:{entity_key}"
                seen_urls = set(state.run_value(connection, seen_key, []))
                plan_key = f"online_adaptive_plan:{run_id}:{entity_key}"
                action_plan = ((state.run_value(connection, plan_key) if online else None) or {"items": []})
                if not action_plan["items"]:
                    action_plan = {"items": []}
                selected_urls = {record["candidate_url"] for record in action_plan["items"]}
                candidates = []
                for item in prepared:
                    _, candidate, _, _, known, usage, _ = item
                    url = candidate.canonical_source_url or candidate.url
                    if selected_urls:
                        if candidate.url in selected_urls:
                            candidates.append(item)
                        continue
                    if url in seen_urls:
                        continue
                    if known and known["status"] in (state.COMMITTED, state.RESOLVED) and (
                            driver is None or known["status"] == state.COMMITTED):
                        continue
                    if usage and usage["completed"]:
                        continue
                    if state.document_attempt_count(connection, item[-1]) >= max_attempts:
                        continue
                    candidates.append(item)
                candidate_count = len(candidates)
                prepared = []
                if candidates and not selected_urls:
                    known_companies = {
                        str(item[0]) for item in connection.execute(
                            "SELECT entity_name FROM frontier"
                        ).fetchall()
                    }
                    facts_path = storage_path(config, "extracted_facts")
                    if facts_path.exists():
                        known_facts = pd.read_parquet(facts_path)
                        for name_col, type_col in (("subject_name", "subject_type"),
                                                   ("object_name", "object_type")):
                            if name_col in known_facts and type_col in known_facts:
                                known_companies.update(
                                    known_facts.loc[known_facts[type_col].eq("Company"), name_col]
                                    .dropna().astype(str).tolist()
                                )
                    resolution_path = storage_path(config, "entity_resolution")
                    if resolution_path.exists():
                        resolutions = pd.read_parquet(resolution_path)
                        if "aliases" in resolutions:
                            for aliases in resolutions["aliases"].dropna():
                                if isinstance(aliases, (list, tuple, set)):
                                    known_companies.update(map(str, aliases))
                    history_key = f"adaptive_history:{run_id}:{entity_key}"
                    history = state.run_value(connection, history_key, [])
                    contexts, embeddings = build_document_contexts(
                        [item[1] for item in candidates], entity_name, aliases=entity_aliases,
                        known_companies=known_companies, history=history,
                        official_domains=list(selection_cfg.get("official_domains") or []), config=config,
                    )
                    decision_count_key = f"adaptive_candidate_decisions:{run_id}"
                    decision_count = int(state.run_value(connection, decision_count_key, 0))
                    budget_key = input_budget_key
                    budget_state = state.run_value(connection, budget_key)
                    remaining_tokens = max(
                        0, int(budget_state["limit"]) - int(budget_state["spent_estimate"])
                        - int(budget_state["reserved_estimate"]),
                    )
                    queue_key = f"adaptive_virtual_price:{run_id}"
                    virtual_price = float(state.run_value(
                        connection, queue_key, float(selection_cfg.get("initial_virtual_queue", 0.0)),
                    ))
                    warmup_limit = int(selection_cfg.get("warmup_candidates", 200))
                    warmup = decision_count < warmup_limit
                    snippet_batch_size = max(1, min(10, int(selection_cfg.get("snippet_batch_size", 10))))
                    if warmup:
                        candidate_indices = list(range(min(
                            len(candidates), snippet_batch_size, warmup_limit - decision_count,
                        )))
                    else:
                        candidate_indices = list(range(len(candidates)))
                    choices = {}
                    choice_details = {}
                    for index in candidate_indices:
                        item = candidates[index]
                        candidate = item[1]
                        snippet = "\n".join(part for part in (candidate.title, candidate.snippet) if part)
                        overhead = int(selection_cfg.get("prompt_overhead_tokens_estimate", 2000))
                        snippet_tokens = llm.count_text_tokens(snippet)
                        batch_size = max(1, int(selection_cfg.get("snippet_batch_size", 10)))
                        if warmup:
                            batch_size = min(batch_size, len(candidate_indices))
                        snippet_prior = float((selection_cfg.get("initial_action_prior") or {}).get(
                            "snippet", 0.60,
                        ))
                        if warmup and snippet_prior < 1:
                            expected_batch_size = min(
                                batch_size, 1 / max(1 - snippet_prior, 1e-9),
                            )
                        else:
                            expected_batch_size = batch_size
                        snippet_cost = snippet_tokens + math.ceil(overhead / expected_batch_size)
                        full_cost = int(selection_cfg.get("full_text_tokens_estimate", 4000)) + overhead
                        costs = {"snippet": snippet_cost, "full_text": full_cost,
                                 "both": full_cost + snippet_tokens}
                        allowed_actions = selection_cfg.get("allowed_actions")
                        if allowed_actions is not None:
                            costs = {name: cost for name, cost in costs.items()
                                     if name in allowed_actions}
                        feasible_costs = {action: cost for action, cost in costs.items()
                                          if cost <= remaining_tokens}
                        action, details = choose_action(
                            adaptive_model, contexts[index], estimated_costs=feasible_costs,
                            virtual_price=virtual_price,
                            cost_reference=float(selection_cfg.get("cost_reference_tokens", 1000)),
                            reward_weight=float(selection_cfg.get("primal_reward_weight_V", 1.0)),
                            priors=selection_cfg.get("initial_action_prior"),
                            warmup=decision_count < int(selection_cfg.get("warmup_candidates", 200)),
                            temperature=float(selection_cfg.get("warmup_temperature", 1.0)),
                            rng=np.random.default_rng(
                                int(selection_cfg.get("random_seed", 42)) + decision_count + index,
                            ),
                        )
                        choices[index] = action
                        choice_details[index] = (details, costs)
                    if warmup:
                        selected_index = 0
                    else:
                        selected_index = max(
                            candidate_indices,
                            key=lambda i: choice_details[i][0]["scores"].get(choices[i], 0.0),
                        )
                    action = choices[selected_index]
                    pool_exhausted = not warmup and choice_details[selected_index][0]["scores"].get(action, 0.0) <= 0
                    selected_indices = [selected_index]
                    if warmup:
                        selected_indices = _affordable_action_indices(
                            candidate_indices, choices, choice_details, remaining_tokens,
                        )
                    elif not pool_exhausted and action == "snippet":
                        highest_other_score = max((
                            choice_details[index][0]["scores"].get(other, float("-inf"))
                            for index in candidate_indices
                            for other in ("full_text", "both")
                        ), default=float("-inf"))
                        snippet_indices = [
                            index for index in candidate_indices
                            if choices[index] == "snippet"
                            and choice_details[index][0]["scores"].get("snippet", 0.0) > 0
                            and choice_details[index][0]["scores"].get("snippet", 0.0) >= highest_other_score
                        ]
                        snippet_indices.sort(key=lambda index: (
                            -choice_details[index][0]["scores"]["snippet"], index,
                        ))
                        selected_indices = _affordable_action_indices(
                            snippet_indices, choices, choice_details, remaining_tokens,
                            max_count=snippet_batch_size,
                        )
                    if pool_exhausted:
                        for skipped_index in candidate_indices:
                            skipped = candidates[skipped_index][1]
                            if benchmark is not None:
                                benchmark.event(entity_key, tier, skipped, "skipped", phase="greedy")
                            _record_adaptive_decision(config, run_id, {
                                "run_id": run_id, "entity_id": entity_key, "entity": entity_name,
                                "tier": tier, "url": skipped.canonical_source_url or skipped.url,
                                "policy": "adaptive_linucb", "feature_version": "schain-adaptive-v1",
                                "context": contexts[skipped_index].tolist(), "action": "skip",
                                "scores": choice_details[skipped_index][0]["scores"],
                                "phase": "greedy", "skip_reason": "no_positive_feasible_score",
                            })
                        seen_urls.update(item[1].canonical_source_url or item[1].url for item in candidates)
                        state.set_run_value(connection, seen_key, sorted(seen_urls))
                        _settle_adaptive_skips(connection, run_id, len(candidates), selection_cfg)
                        reason = "adaptive_pool_exhausted"
                        prepared = []
                        action = "skip"
                    decision_count += len(candidate_indices) if pool_exhausted else len(selected_indices)
                    action_counts_key = f"adaptive_action_counts:{run_id}"
                    action_counts = state.run_value(connection, action_counts_key,
                                                    {"skip": 0, "snippet": 0, "full_text": 0, "both": 0})
                    if pool_exhausted:
                        action_counts["skip"] += len(candidates)
                    else:
                        for selected_index in selected_indices:
                            item = candidates[selected_index]
                            candidate = item[1]
                            action = choices[selected_index]
                            action_counts[action] += 1
                            action_plan["items"].append({
                                "candidate_url": candidate.url,
                                "embedding": embeddings[selected_index].tolist(),
                                "estimated_cost": choice_details[selected_index][1].get(action),
                                "decision": {
                                    "run_id": run_id, "entity_id": entity_key, "entity": entity_name,
                                    "tier": tier, "document_id": item[-1],
                                    "url": candidate.canonical_source_url or candidate.url,
                                    "policy": "adaptive_linucb", "feature_version": "schain-adaptive-v1",
                                    "context": contexts[selected_index].tolist(), "action": action,
                                    "scores": choice_details[selected_index][0]["scores"],
                                    "probabilities": choice_details[selected_index][0]["probabilities"],
                                    "estimated_action_costs": choice_details[selected_index][1],
                                    "estimated_cost_tokens": choice_details[selected_index][1].get(action),
                                    "cost_source": ("tokenizer count with shared snippet overhead"
                                                    if action == "snippet" else "configured conservative estimate"),
                                    "phase": "warmup" if warmup else "greedy",
                                    "queue_before": virtual_price,
                                },
                            })
                    if online:
                        checkpoint_adaptive(connection, plan_key, action_plan,
                                            (decision_count_key, decision_count), (action_counts_key, action_counts))
                    else:
                        state.set_run_value(connection, decision_count_key, decision_count)
                        state.set_run_value(connection, action_counts_key, action_counts)
                if action_plan["items"]:
                    by_url = {item[1].url: item for item in candidates}
                    skipped_count = 0
                    skipped_records = []
                    budget_key = input_budget_key
                    for record in action_plan["items"]:
                        item = by_url[record["candidate_url"]]
                        candidate = item[1]
                        decision = record["decision"]
                        action, url = decision["action"], decision["url"]
                        if not record.get("logged"):
                            _record_adaptive_decision(config, run_id, decision)
                            if online:
                                record["logged"] = True
                                checkpoint_adaptive(connection, plan_key, action_plan)
                        if action == "skip":
                            if benchmark is not None:
                                benchmark.event(entity_key, tier, candidate, "skipped",
                                                phase=decision["phase"], action="skip")
                            seen_urls.add(url)
                            skipped_count += 1
                            skipped_records.append(record)
                            reason = "adaptive_next_candidate"
                            continue
                        if action in ("full_text", "both"):
                            had_full_text = bool(candidate.cached_full_text)
                            if online:
                                fetch_selected_full_text(candidate, config, manifest, online=online)
                            elif benchmark is None:
                                fetch_selected_full_text(candidate, config, manifest)
                            else:
                                benchmark.fetch(entity_key, tier, stages, candidate)
                            if not had_full_text and candidate.full_text_attempted:
                                attempt_key = f"adaptive_full_fetch_attempts:{run_id}"
                                state.set_run_value(connection, attempt_key,
                                    int(state.run_value(connection, attempt_key, 0)) + 1)
                            elif had_full_text:
                                reuse_key = f"adaptive_full_text_reuses:{run_id}"
                                state.set_run_value(connection, reuse_key,
                                    int(state.run_value(connection, reuse_key, 0)) + 1)
                            if not candidate.text:
                                decision["failure_reason"] = candidate.fetch_error or "full_text_unavailable"
                                _record_adaptive_decision(config, run_id, decision)
                                if benchmark is not None:
                                    benchmark.event(entity_key, tier, candidate, "fetch_failed",
                                                    phase=decision["phase"], action=action,
                                                    error=decision["failure_reason"])
                                if online and not candidate.full_text_attempted:
                                    online.emit("download_unavailable", company_id=entity_key, tier=tier,
                                                provider=candidate.provider, url=url, action=action,
                                                error=decision["failure_reason"])
                                seen_urls.add(url)
                                skipped_count += 1
                                skipped_records.append(record)
                                reason = "adaptive_next_candidate"
                                continue
                            download_counts_key = f"adaptive_full_downloads:{run_id}"
                            if not had_full_text and candidate.full_text_attempted:
                                state.set_run_value(connection, download_counts_key,
                                    int(state.run_value(connection, download_counts_key, 0)) + 1)
                            if action == "both":
                                candidate.text = (f"Search title and snippets:\n{candidate.title}\n"
                                                  f"{candidate.snippet}\n\nFull document:\n{candidate.text}")
                        else:
                            candidate.text = None
                        try:
                            document = make_document(
                                candidate.document_text(), **document_kwargs_from_result(candidate),
                            )
                        except ValueError:
                            decision["failure_reason"] = "candidate_unusable"
                            _record_adaptive_decision(config, run_id, decision)
                            seen_urls.add(url)
                            skipped_count += 1
                            skipped_records.append(record)
                            reason = "adaptive_next_candidate"
                            continue
                        document["processing_action"] = action
                        known = state.find_document(connection, document["content_hash"], document.get("source_url"))
                        doc_id = known["doc_id"] if known else document["doc_id"]
                        usage = state.document_usage(connection, doc_id, entity_key)
                        estimated_cost = record["estimated_cost"]
                        adaptive_decisions[doc_id] = {
                            "context": decision["context"],
                            "embedding": record["embedding"],
                            "action": action, "estimated_cost": estimated_cost,
                            "reserved_cost": estimated_cost,
                            "batch_input_tokens": 0, "decision": decision,
                            "plan_item": record,
                        }
                        prepared.append((item[0], candidate, item[2], document, known, usage, doc_id))
                        remaining_budget = state.run_value(connection, budget_key)
                        remaining_budget["reserved_estimate"] += estimated_cost
                        state.set_run_value(connection, budget_key, remaining_budget)
                        pending_adaptive_decisions.append(adaptive_decisions[doc_id])
                        reason = "adaptive_next_candidate"
                    if skipped_count:
                        state.set_run_value(connection, seen_key, sorted(seen_urls))
                        _settle_adaptive_skips(connection, run_id, skipped_count, selection_cfg)
                        if online:
                            action_plan["items"] = [item for item in action_plan["items"] if item not in skipped_records]
                            checkpoint_adaptive(connection, plan_key, action_plan)
                elif not candidates:
                    reason = "adaptive_pool_exhausted"
            pool_sizes_key = f"candidate_pool_sizes:{run_id}"
            pool_sizes = state.run_value(connection, pool_sizes_key, [])
            pool_sizes.append({
                "entity_id": entity_key, "tier": tier,
                "retrieved_result_count": len(results),
                "eligible_candidate_count": candidate_count,
            })
            state.set_run_value(connection, pool_sizes_key, pool_sizes)
            source_domains = len({
                str(getattr(result, "source_domain", "") or "").casefold()
                for _, result, *_ in prepared
                if getattr(result, "source_domain", None)
            })
            query_families = len({
                str(getattr(result, "escalation_stage", "") or "primary")
                for _, result, *_ in prepared
            })
            precomputed_extractions = {}
            snippet_jobs = [
                item for item in prepared
                if item[3].get("processing_action") == "snippet"
                and (not item[4] or item[4]["status"] in (
                    state.PENDING, state.PROCESSING, state.FAILED,
                ))
            ]
            saved_batch = action_plan.get("snippet_batch") if online and adaptive else None
            if saved_batch:
                from neo4j_graphrag.components.types import Neo4jGraph

                precomputed_extractions = {
                    doc_id: {**extraction, "graph": Neo4jGraph.model_validate(extraction["graph"])}
                    for doc_id, extraction in saved_batch["extractions"].items()
                }
                for doc_id, decision_data in adaptive_decisions.items():
                    decision_data["batch_input_tokens"] = saved_batch["shares"].get(doc_id, 0)
            elif len(snippet_jobs) > 1 and isinstance(llm, InputBudgetLLM):
                batch_limit = max(1, min(10, int(selection_cfg.get("snippet_batch_size", 10))))
                batch_jobs = []
                batch_documents = []
                batch_tokens = 0
                context_limit = llm.input_context_limit_tokens()
                for item in snippet_jobs:
                    if len(batch_jobs) >= batch_limit:
                        break
                    if item[-1] in {selected[-1] for selected in batch_jobs}:
                        continue
                    possible = [*batch_jobs, item]
                    possible_documents = [
                        {**selected[3], "snippet": selected[1].snippet} for selected in possible
                    ]
                    prompt = build_snippet_batch_prompt(possible_documents, ontology)
                    request_tokens = llm.count_request_tokens((prompt,), {})
                    budget_state = state.run_value(connection, input_budget_key)
                    reserved_here = sum(
                        int(adaptive_decisions[selected[-1]]["reserved_cost"])
                        for selected in possible
                    )
                    available_tokens = (
                        int(budget_state["limit"]) - int(budget_state["spent_estimate"])
                        - max(0, int(budget_state["reserved_estimate"]) - reserved_here)
                    )
                    if request_tokens > available_tokens or (
                            context_limit is not None and request_tokens > context_limit):
                        continue
                    batch_jobs, batch_documents, batch_tokens = possible, possible_documents, request_tokens
                if len(batch_jobs) > 1:
                    if benchmark is not None:
                        llm.benchmark_phase = adaptive_decisions[batch_jobs[0][-1]]["decision"]["phase"]
                    for item in batch_jobs:
                        _release_adaptive_reservation(
                            connection, run_id, adaptive_decisions[item[-1]],
                        )
                    budget_before_batch = int(state.run_value(
                        connection, input_budget_key)["spent_estimate"])
                    try:
                        precomputed_extractions = extract_snippet_batch(llm, batch_documents, ontology)
                        batch_outcome = "mapped"
                    except Exception as error:
                        if online and getattr(error, "stop_reason", None):
                            raise
                        logger.warning("snippet batch failed; retrying through per-document extraction: %s", error)
                        batch_outcome = f"fallback:{type(error).__name__}"
                    budget_after_batch = int(state.run_value(
                        connection, input_budget_key)["spent_estimate"])
                    batch_input_tokens = max(0, budget_after_batch - budget_before_batch)
                    batch_call_key = f"adaptive_snippet_batch_calls:{run_id}"
                    state.set_run_value(connection, batch_call_key,
                        int(state.run_value(connection, batch_call_key, 0)) + 1)
                    batch_sizes_key = f"adaptive_snippet_batch_sizes:{run_id}"
                    batch_sizes = state.run_value(connection, batch_sizes_key, [])
                    batch_sizes.append(len(batch_jobs))
                    state.set_run_value(connection, batch_sizes_key, batch_sizes)
                    shares = [batch_input_tokens // len(batch_jobs)] * len(batch_jobs)
                    for index in range(batch_input_tokens % len(batch_jobs)):
                        shares[index] += 1
                    for item, share in zip(batch_jobs, shares):
                        decision_data = adaptive_decisions[item[-1]]
                        decision_data["reserved_cost"] = 0
                        decision_data["estimated_cost"] = share
                        decision_data["batch_input_tokens"] = share
                        decision_data["batch_id"] = f"{run_id}:{entity_key}:{len(batch_sizes)}"
                    if online:
                        action_plan["snippet_batch"] = {
                            "shares": {job[-1]: share for job, share in zip(batch_jobs, shares)},
                            "extractions": {doc_id: {**extraction, "graph": extraction["graph"].model_dump(mode="json")}
                                            for doc_id, extraction in precomputed_extractions.items()},
                        }
                        checkpoint_adaptive(connection, plan_key, action_plan)
                    _record_adaptive_decision(config, run_id, {
                        "run_id": run_id, "entity_id": entity_key,
                        "batch_id": f"{run_id}:{entity_key}:{len(batch_sizes)}",
                        "document_ids": [item[3]["doc_id"] for item in batch_jobs],
                        "batch_size": len(batch_jobs), "input_tokens": batch_input_tokens,
                        "tokenizer_count_before_call": batch_tokens,
                        "outcome": batch_outcome,
                    })
            rescue_active = bool(int(row["rescue_mode"] or 0)) if "rescue_mode" in row.keys() else False

            def finish_online_action(record, *updates):
                if online and record:
                    action_plan["items"].remove(record)
                    checkpoint_adaptive(connection, plan_key, action_plan, *updates)

            for _, result, direction, document, known, usage, doc_id in prepared:
                selected_doc_id = doc_id
                if adaptive and selected_doc_id in adaptive_decisions:
                    _release_adaptive_reservation(
                        connection, run_id, adaptive_decisions[selected_doc_id],
                    )
                # Another result in this same batch may just have persisted identical
                # content. Refresh before reserving so duplicates never spend twice.
                known = state.find_document(connection, document["content_hash"], document.get("source_url"))
                doc_id = known["doc_id"] if known else document["doc_id"]
                if adaptive and selected_doc_id in adaptive_decisions and doc_id != selected_doc_id:
                    adaptive_decisions[doc_id] = adaptive_decisions[selected_doc_id]
                decision_data = adaptive_decisions.get(doc_id, {})
                plan_item = decision_data.get("plan_item") if online else None
                usage = state.document_usage(connection, doc_id, entity_key)
                stop = time_reason(estimate=True)
                if stop:
                    summary["stop_reason"], reason = stop, stop
                    prompt1_drops["runtime_reserve" if stop == "runtime_reserve" else "other"] += 1
                    break
                resolved = known and known["status"] in (state.COMMITTED, state.RESOLVED) and (
                    driver is None or known["status"] == state.COMMITTED
                )
                recovered = resolved and plan_item and "attempt_start_spent" in plan_item
                if resolved and not recovered:
                    state.add_document_origin(connection, doc_id, entity_key, tier)
                    state.reconcile_completed_usage(connection, doc_id)
                    manifest.update_by_url(result.url, llm_status=mf.SKIPPED, dedup_status=mf.DUPLICATE_CONTENT)
                    summary["documents_skipped"] += 1
                    prompt1_drops["duplicate_content"] += 1
                    if online:
                        online.event(entity_key, tier, result, "duplicate", doc_id=doc_id, reason="content")
                        online.graph(connection, ontology, doc_id=doc_id)
                        finish_online_action(plan_item)
                    continue
                if not recovered and state.document_attempt_count(connection, doc_id) >= max_attempts:
                    prompt1_drops["already_processed"] += 1
                    finish_online_action(plan_item)
                    continue
                attempts_before = state.document_attempt_count(connection, doc_id) if online else None
                is_new_spend = usage is None
                if is_new_spend:
                    used = state.document_usage_count(connection, entity_key)
                    if hard and used >= hard:
                        reason = "entity_document_cap"
                        prompt1_drops["entity_max_reached"] += 1
                        break
                    globally_known = connection.execute(
                        "SELECT 1 FROM expansion_document_usage WHERE doc_id=? LIMIT 1", (doc_id,),
                    ).fetchone()
                    docs_this_run = state.document_usage_count(connection) - docs_at_run_start
                    run_remaining = (max_documents - docs_this_run) if max_documents else 0
                    if max_documents and not globally_known and docs_this_run >= max_documents:
                        summary["stop_reason"], reason = "document_budget", "document_budget"
                        prompt1_drops["global_cap"] += 1
                        break
                    if adaptive:
                        admit, stop_reason, entered_rescue = True, None, False
                    else:
                        admit, stop_reason, entered_rescue = _admit_above_target(
                            used=used, target=target, hard=hard, direction=direction,
                            existing_keys=existing_keys, zero_gain=zero_gain,
                            patience=patience, min_docs=min_docs,
                            rescue_enabled=rescue_enabled, connection=connection,
                            config=config, max_documents=run_remaining if max_documents else 0,
                            source_domains=source_domains, query_families=query_families,
                            min_source_domains=min_source_domains,
                            min_query_families=min_query_families,
                        )
                    if entered_rescue and not rescue_active:
                        rescue_active = True
                        _set_rescue_mode(connection, entity_key, True)
                        logger.info(
                            "entity=%s zero-yield rescue activated used=%s target=%s max=%s",
                            entity_name, used, target, hard,
                        )
                    if not admit:
                        reason = stop_reason or "target_reached"
                        if stop_reason == "diminishing_returns":
                            prompt1_drops["diminishing_returns"] += 1
                        elif stop_reason == "entity_document_cap":
                            prompt1_drops["entity_max_reached"] += 1
                        else:
                            prompt1_drops["target_reached"] += 1
                        break
                if max_total_documents is not None and known is None:
                    total = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
                    if total >= max_total_documents:
                        summary["stop_reason"], reason = "total_document_budget", "total_document_budget"
                        break
                # Reserve first; a crash/partial extraction cannot reset document spend.
                state.reserve_document(connection, doc_id, entity_key)
                spent_before_document = int(state.run_value(
                    connection, input_budget_key, {"spent_estimate": 0},
                )["spent_estimate"]) if budget_limit is not None else 0
                if plan_item and not recovered:
                    plan_item.update(attempt_start_spent=spent_before_document, edges_before=sorted(existing_keys))
                    checkpoint_adaptive(connection, plan_key, action_plan)
                if max_seconds:
                    config["_runtime_deadline_monotonic"] = time.monotonic() + max(0, max_seconds - elapsed())
                else:
                    config.pop("_runtime_deadline_monotonic", None)
                if benchmark is not None:
                    decision = adaptive_decisions.get(doc_id, {}).get("decision", {})
                    llm.benchmark_phase = decision.get("phase", "overall")
                    benchmark.event(entity_key, tier, result, "selected", doc_id=doc_id,
                                    phase=llm.benchmark_phase,
                                    action=document.get("processing_action", result.content_source
                                                        if result.text else "snippet"))
                manifest.mark_selected(result)
                doc_started = time.monotonic()
                try:
                    document_summary = {} if recovered else process_document(document, config, connection, llm, ontology, driver,
                        origin_entity=entity_key, tier=tier,
                        document_index=state.document_usage_count(connection), document_budget=max_documents or None,
                        checkpoint_sink=document_checkpoint_sink, progress_sink=progress_sink,
                        precomputed_extraction=precomputed_extractions.get(document["doc_id"]))
                    if benchmark is not None and state.run_value(connection, input_budget_key).get("first_rejection"):
                        raise InputTokenBudgetExceeded("a request reached the input-token limit")
                except KeyboardInterrupt:
                    if online:
                        connection.execute("UPDATE documents SET attempts=? WHERE doc_id=?", (attempts_before, doc_id))
                        connection.commit()
                    if plan_item and state.document_status(connection, doc_id) not in (state.RESOLVED, state.COMMITTED):
                        current_spent = state.run_value(connection, input_budget_key)["spent_estimate"]
                        plan_item["prior_input_tokens"] = (plan_item.get("prior_input_tokens", 0)
                                                           + current_spent - spent_before_document)
                        checkpoint_adaptive(connection, plan_key, action_plan)
                    raise
                except Exception as error:
                    doc_elapsed = time.monotonic() - doc_started
                    denied = (benchmark is not None
                              and state.run_value(connection, input_budget_key).get("first_rejection"))
                    paused = denied or time_reason() or getattr(error, "stop_reason", None) in (
                        "runtime_deadline", "token_budget",
                    )
                    if plan_item and paused:
                        current_spent = state.run_value(connection, input_budget_key)["spent_estimate"]
                        plan_item["prior_input_tokens"] = (plan_item.get("prior_input_tokens", 0)
                                                           + current_spent - spent_before_document)
                        checkpoint_adaptive(connection, plan_key, action_plan)
                    elif adaptive and doc_id in adaptive_decisions:
                        current_spent = int(state.run_value(connection, input_budget_key,
                            {"spent_estimate": spent_before_document})["spent_estimate"])
                        decision_data = adaptive_decisions[doc_id]
                        batch_share = int(decision_data.get("batch_input_tokens", 0))
                        _settle_adaptive_cost(
                            connection, run_id, decision_data, selection_cfg,
                            actual_cost=batch_share + max(0, current_spent - spent_before_document),
                        )
                        finish_online_action(plan_item)
                    state.finish_document_usage(connection, doc_id, entity_key, completed=False, elapsed_seconds=doc_elapsed)
                    checkpoint_time()
                    if checkpoint_manager is not None:
                        checkpoint_manager.maybe_snapshot(
                            connection, reason=f"document_failed:{doc_id}",
                        )
                    if benchmark is not None and (online or not denied):
                        outcome = "deferred" if online and paused else "failed"
                        benchmark.event(entity_key, tier, result, outcome, doc_id=doc_id,
                                        phase=llm.benchmark_phase, error=(type(error).__name__ if online else str(error)))
                    if not (online and paused):
                        manifest.record_document(result, doc_id, mf.LLM_FAILED)
                        summary["documents_failed"] += 1
                    if paused:
                        if online:
                            connection.execute("UPDATE documents SET attempts=? WHERE doc_id=?", (attempts_before, doc_id))
                            connection.commit()
                        stop_reason = "token_budget" if denied else getattr(error, "stop_reason", None)
                        summary["stop_reason"], reason = (
                            ("token_budget", "token_budget") if stop_reason == "token_budget"
                            else ("runtime_budget", "runtime_budget")
                        )
                        break
                    consecutive_failures += 1
                    retry_pending = True
                    if consecutive_failures >= max_failures:
                        finalize_entity(entity_name, entity_key, tier)
                        state.set_frontier_status(connection, entity_key, state.PENDING, stop_reason="document_failures")
                        raise RuntimeError(f"{consecutive_failures} documents failed in a row; last error: {error}") from error
                    continue
                consecutive_failures = 0
                # Pipeline refreshed support; reused documents add only context, not LLM spend.
                now_keys = _origin_edge_keys(config, entity_key)
                gained_keys = now_keys - (set(plan_item["edges_before"]) if recovered else existing_keys)
                gained = len(gained_keys)
                summary["accepted_supply_edges"] += gained
                existing_keys |= now_keys
                if existing_keys and rescue_active:
                    rescue_active = False
                    _set_rescue_mode(connection, entity_key, False)
                zero_gain = 0 if gained else zero_gain + 1
                connection.execute("UPDATE frontier SET zero_gain_streak=? WHERE entity_key=?", (zero_gain, entity_key))
                connection.commit()
                state.finish_document_usage(connection, doc_id, entity_key, completed=True,
                    elapsed_seconds=time.monotonic() - doc_started, expansion_edges=gained, metrics=document_summary)
                checkpoint_time()
                if checkpoint_manager is not None:
                    checkpoint_manager.maybe_snapshot(
                        connection, reason=f"document_completed:{doc_id}",
                    )
                if document_summary.get("skipped"):
                    if adaptive and doc_id in adaptive_decisions:
                        decision_data = adaptive_decisions[doc_id]
                        current_spent = int(state.run_value(connection, input_budget_key)["spent_estimate"])
                        batch_share = int(decision_data.get("batch_input_tokens", 0))
                        _settle_adaptive_cost(
                            connection, run_id, decision_data, selection_cfg,
                            actual_cost=batch_share + max(0, current_spent - spent_before_document),
                        )
                    summary["documents_skipped"] += 1
                    manifest.record_document(result, doc_id, mf.SKIPPED)
                    manifest.update_by_url(result.url, dedup_status=mf.DUPLICATE_CONTENT)
                    prompt1_drops["duplicate_content"] += 1
                    finish_online_action(plan_item)
                    continue
                if adaptive and doc_id in adaptive_decisions:
                    decision_data = adaptive_decisions[doc_id]
                    reward_weight = float((selection_cfg.get("reward_weights") or {}).get("new_supply_edge", 1.0))
                    clip_max = float((selection_cfg.get("reward_weights") or {}).get("clip_max", 5.0))
                    raw_reward = gained * reward_weight
                    reward = normalize_reward(raw_reward, clip_max)
                    reward_components = {
                        "new_supply_edge": raw_reward,
                        "independent_corroboration": 0.0,
                        "verified_correction": 0.0,
                        "new_auxiliary_edge": 0.0,
                    }
                    adaptive_model.update(decision_data["action"],
                                          np.asarray(decision_data["context"], dtype=float), reward)
                    if not online:
                        state.set_run_value(connection, adaptive_state_key, adaptive_model.to_dict())
                    reward_key = f"adaptive_reward_summary:{run_id}"
                    reward_summary = state.run_value(connection, reward_key, {})
                    action_reward = reward_summary.setdefault(decision_data["action"], {
                        "documents": 0, "raw_reward": 0.0, "normalized_reward": 0.0,
                        "new_supply_edges": 0,
                    })
                    action_reward["documents"] += 1
                    action_reward["raw_reward"] += raw_reward
                    action_reward["normalized_reward"] += reward
                    action_reward["new_supply_edges"] += gained
                    history_key = f"adaptive_history:{run_id}:{entity_key}"
                    history = state.run_value(connection, history_key, [])
                    history.append(decision_data["embedding"])
                    if online:
                        finish_online_action(plan_item, (adaptive_state_key, adaptive_model.to_dict()),
                                             (reward_key, reward_summary), (history_key, history))
                    else:
                        state.set_run_value(connection, reward_key, reward_summary)
                        state.set_run_value(connection, history_key, history)
                    current_spent = int(state.run_value(connection, input_budget_key)["spent_estimate"])
                    batch_share = int(decision_data.get("batch_input_tokens", 0))
                    prior_input = plan_item.get("prior_input_tokens", 0) if plan_item else 0
                    if recovered:
                        spent_before_document = plan_item["attempt_start_spent"]
                    _settle_adaptive_cost(
                        connection, run_id, decision_data, selection_cfg,
                        actual_cost=prior_input + batch_share + max(0, current_spent - spent_before_document),
                    )
                    _record_adaptive_decision(config, run_id, {
                        **decision_data["decision"], "outcome": "processed",
                        "marginal_new_supply_edges": gained,
                        "reward_components": reward_components,
                        "raw_reward": raw_reward, "reward": reward,
                        "action_model_counts": dict(adaptive_model.counts),
                        "queue_after": state.run_value(connection,
                            f"adaptive_virtual_price:{run_id}", 0.0),
                    })
                    if online:
                        online.emit("learner_updated", document_id=doc_id, action=decision_data["action"],
                                    reward=reward, model=adaptive_model.to_dict())
                if benchmark is not None:
                    benchmark.event(entity_key, tier, result, "processed", doc_id=doc_id,
                                    phase=llm.benchmark_phase,
                                    action=document.get("processing_action", result.content_source
                                                        if result.text else "snippet"))
                if online:
                    online.graph(connection, ontology, doc_id=doc_id)
                manifest.record_document(result, doc_id, mf.PROCESSED, accepted_expansion_edges=gained_keys)
                summary["documents_processed"] += 1
                summary["documents_by_origin"][entity_name] = summary["documents_by_origin"].get(entity_name, 0) + 1
                for key in ("facts", "nodes_merged", "relationships_merged"):
                    summary[key] += document_summary.get(key, 0)
                used = state.document_usage_count(connection, entity_key)
                # Fairness soft-yield removed as an unconditional TARGET stop.
                # Productive entities continue under _admit_above_target / diminishing returns.
                # Zero-yield entities continue via rescue/escalation up to hard max.
            if pending_adaptive_decisions:
                _finish_adaptive_reservations(
                    connection, run_id, pending_adaptive_decisions, selection_cfg, defer_batch=bool(online),
                )
                pending_adaptive_decisions.clear()
            if not existing_keys and reason == "candidate_pool_exhausted" and rescue_enabled:
                advanced = _advance_escalation(
                    connection, entity_key,
                    max_rounds=int(retrieval_cfg.get("recovery_rounds", len(_ESCALATION_LADDER))),
                )
                if advanced and (not hard or used < hard):
                    reason = f"escalation_{advanced}"
                    pending_escalation = True
                else:
                    reason = "zero_yield_rescue_exhausted"
                    pending_escalation = False
            else:
                pending_escalation = False
            if not adaptive and not existing_keys and used >= (target or 0):
                zero_yield_origins += 1
            finalize_entity(entity_name, entity_key, tier)
            unfinished = entity_key in state.incomplete_usage_entities(connection, max_attempts)
            pending = bool(
                summary["stop_reason"]
                or reason == "target_yield"
                or (adaptive and reason == "adaptive_next_candidate")
                or (retry_pending and unfinished)
                or pending_escalation
            )
            # Interrupt during zero-yield rescue: resume with remaining max capacity.
            if (
                summary["stop_reason"] in ("runtime_budget", "runtime_reserve", "max_documents", "document_budget")
                and rescue_enabled
                and not existing_keys
                and hard
                and used < hard
            ):
                pending = True
                _set_rescue_mode(connection, entity_key, True)
                reason = "zero_yield_rescue"
            elif not existing_keys and not pending:
                _set_rescue_mode(connection, entity_key, False)
            state.set_frontier_status(
                connection, entity_key,
                state.PENDING if pending else state.DONE,
                stop_reason=reason,
            )
            entity_stop_reasons[reason] = entity_stop_reasons.get(reason, 0) + 1
            if not pending:
                summary["entities_expanded"] += 1
            support = load_edge_support(config)
            counts = _persisted_graph_counts(config, connection)
            discovered_n = len(summary.get("discovered", {}).get(entity_name) or [])
            graph_growth.append(graph_growth_snapshot(
                total_nodes=counts["total_nodes"],
                tiered_nodes=counts["tiered_nodes"],
                context_nodes=counts["context_nodes"],
                expansion_edges=counts["expansion_relevant_edges"],
                new_supplier_entities=discovered_n,
                frontier_size=state.pending_frontier_count(connection, max_tier),
                documents_processed=summary["documents_processed"],
                accepted_facts=counts["accepted_facts"],
                new_suppliers_by_seed={entity_name: discovered_n} if discovered_n else {},
                total_edges=counts["total_edges"],
                supply_chain_core_edges=counts["supply_chain_core_edges"],
                nodes_merged_neo4j=summary.get("nodes_merged", 0),
            ))
            if summary["stop_reason"]:
                break
    finally:
        if pending_adaptive_decisions:
            _finish_adaptive_reservations(
                connection, run_id, pending_adaptive_decisions, selection_cfg, defer_batch=bool(online),
            )
        checkpoint_time()
        manifest.flush()
    if aligned:
        if aligned.pending is None:
            aligned.sync_nonselection(state.run_value(connection, input_budget_key)["spent_estimate"])
        summary["aligned_selection"] = {key: aligned.data[key] for key in (
            "version", "spec", "budget", "charged", "nonselection", "reward", "decisions", "outcomes", "width",
        )}
    summary["frontier"] = state.frontier_counts(connection)
    summary["frontier_by_tier"] = state.frontier_tier_counts(connection)
    summary["discovered_suppliers_by_tier"] = {
        str(row["tier"]): int(row["count"])
        for row in connection.execute(
            "SELECT tier,COUNT(DISTINCT entity_key) AS count FROM frontier "
            "WHERE tier>0 AND expandable=1 GROUP BY tier ORDER BY tier"
        ).fetchall()
    }
    summary["save"] = {
        "enabled": driver is not None,
        "backend": "neo4j" if driver is not None else None,
        "mode": "incremental" if driver is not None else None,
        "commits": state.neo4j_commit_summary(connection),
    }
    summary["retrieval"] = manifest.summary()
    manifest.log_summary()
    summary["retrieval_manifest"] = str(manifest.path)
    summary["elapsed_seconds"] = round(time.monotonic() - started, 1)
    summary["elapsed_seconds_cumulative"] = round(elapsed(), 1)
    summary["usage"] = _usage_metrics(connection, config)
    summary["candidate_pool_sizes"] = state.run_value(
        connection, f"candidate_pool_sizes:{run_id}", [],
    )
    search_defaults = (expansion.get("search") or {}).get("defaults") or {}
    summary["effective_settings"] = {
        "selection_policy": selection_cfg.get("policy", "legacy"),
        "search_defaults": search_defaults,
        "max_candidates_per_entity": retrieval_cfg.get("max_candidates_per_entity"),
        "max_candidates_per_domain": retrieval_cfg.get("max_candidates_per_domain"),
        "max_documents_per_entity": retrieval_cfg.get("max_documents_per_entity"),
        "max_documents_per_run": max_documents,
        "snippet_batch_size": selection_cfg.get("snippet_batch_size", 10),
        "allowed_actions": selection_cfg.get("allowed_actions"),
        "total_input_tokens": budget_limit,
        "target_tokens_per_candidate": selection_cfg.get("target_tokens_per_candidate"),
        "tokenizer_model": tokenizer_model or None,
    }
    if budget_limit is not None:
        budget_summary = state.run_value(connection, input_budget_key)
        summary["input_token_budget"] = {
            "limit_tokens": int(budget_summary["limit"]),
            "spent_tokens": int(budget_summary["spent_estimate"]),
            "remaining_tokens": max(0, int(budget_summary["limit"]) -
                                     int(budget_summary["spent_estimate"])),
            "llm_requests": int(budget_summary.get("requests", 0)),
            "rejected_requests": int(budget_summary.get("rejected_requests", 0)),
            "accounting_source": "configured model tokenizer chat-template token count",
            "tokenizer_model": tokenizer_model,
            "request_log": str(log_dir / f"input_token_requests_{run_id}.jsonl"),
        }
    if adaptive:
        adaptive_budget = state.run_value(connection, input_budget_key) if budget_limit is not None else None
        summary["adaptive_selection"] = {
            "policy": "adaptive_linucb",
            "candidate_decisions": int(state.run_value(
                connection, f"adaptive_candidate_decisions:{run_id}", 0)),
            "warmup_candidates": int(selection_cfg.get("warmup_candidates", 200)),
            "random_seed": int(selection_cfg.get("random_seed", 42)),
            "action_counts": state.run_value(connection, f"adaptive_action_counts:{run_id}",
                                              {"skip": 0, "snippet": 0, "full_text": 0, "both": 0}),
            "model_action_counts": dict(adaptive_model.counts),
            "reward_by_action": state.run_value(
                connection, f"adaptive_reward_summary:{run_id}", {}),
            "full_text_downloads": int(state.run_value(
                connection, f"adaptive_full_downloads:{run_id}", 0)),
            "full_text_fetch_attempts": int(state.run_value(
                connection, f"adaptive_full_fetch_attempts:{run_id}", 0)),
            "full_text_cache_reuses": int(state.run_value(
                connection, f"adaptive_full_text_reuses:{run_id}", 0)),
            "input_tokens_spent": int(adaptive_budget["spent_estimate"]) if adaptive_budget else None,
            "input_tokens_remaining": max(0, int(adaptive_budget["limit"])
                - int(adaptive_budget["spent_estimate"])),
            "input_token_accounting": "configured model tokenizer chat-template token count",
            "snippet_batch_calls": int(state.run_value(
                connection, f"adaptive_snippet_batch_calls:{run_id}", 0)),
            "snippet_batch_sizes": state.run_value(
                connection, f"adaptive_snippet_batch_sizes:{run_id}", []),
            "candidate_pool_sizes": summary["candidate_pool_sizes"],
            "virtual_queue_history": state.run_value(
                connection, f"adaptive_virtual_queue_history:{run_id}", []),
            "decision_log": str(log_dir / f"adaptive_decisions_{run_id}.jsonl"),
            "stop_reason": summary.get("stop_reason"),
        }
    # Clarify: extraction_retries counts only transient chunk LLM retries, not
    # validation/repair/disambiguation calls (those live in llm_calls meters).
    summary["usage"]["extraction_retries_note"] = (
        "Transient Prompt-1 chunk LLM retries only; not validation/repair/disambiguation."
    )
    summary["documents_selected_cumulative"] = summary["usage"]["documents_selected"]
    summary["documents_processed_cumulative"] = summary["usage"]["documents_completed"]
    summary["lifetime_documents_processed"] = summary["documents_processed_cumulative"]
    summary["documents_processed_this_run"] = summary["documents_processed"]
    summary["max_documents_per_run"] = max_documents
    effective_stop = summary.get("stop_reason") or (
        "frontier_empty" if not state.pending_frontier_count(connection, max_tier) else None
    )
    if not summary.get("stop_reason") and effective_stop:
        summary["stop_reason"] = effective_stop
    summary["completion"] = _frontier_completion(
        connection, max_tier, summary.get("stop_reason"),
        lifetime_documents=summary["lifetime_documents_processed"],
        documents_this_run=summary["documents_processed_this_run"],
    )
    summary["experiment_complete"] = bool(summary["completion"]["complete"])
    summary["quality"] = _quality_summary(config, summary)
    rejected_path = storage_path(config, "rejected_facts")
    rejected = pd.read_parquet(rejected_path) if rejected_path.exists() else pd.DataFrame()
    facts_path = storage_path(config, "extracted_facts")
    accepted = pd.read_parquet(facts_path) if facts_path.exists() else pd.DataFrame()
    # Clarify metric names: parquet lengths are unique persisted rows, not event streams.
    summary["accepted_unique_facts"] = len(accepted)
    summary["rejected_unique_facts"] = len(rejected)
    summary["rejected_facts"] = summary["rejected_unique_facts"]
    summary["rejection_categories"] = rejection_category_counts(rejected)
    summary["prompt1_drop_reasons"] = prompt1_drops
    summary["entity_stop_reasons"] = entity_stop_reasons
    summary["zero_yield_origins"] = zero_yield_origins
    summary["graph_growth"] = graph_growth
    support = load_edge_support(config)
    expansion_n = (
        int(support.expansion_relevant.fillna(False).sum())
        if not support.empty and "expansion_relevant" in support.columns else 0
    )
    tiered = sum(state.frontier_tier_counts(connection).values())
    summary["discovery_yield_warning"] = low_discovery_yield_warning(
        seed_count=len(seed_entities(config)),
        documents_processed=summary["documents_processed_cumulative"],
        tiered_nodes=tiered,
        expansion_edges=expansion_n,
        zero_yield_origins=zero_yield_origins,
    )
    # Premature-exhaustion diagnostic uses THIS RUN's spend vs per-run budget,
    # not lifetime docs against a per-run ceiling (which false-alarms on resume).
    summary["premature_discovery_warning"] = premature_discovery_exhaustion_warning(
        global_cap=max_documents,
        documents_processed=summary["documents_processed_this_run"],
        runtime_max_minutes=float(runtime.get("max_minutes") or 0),
        elapsed_seconds=float(summary.get("elapsed_seconds") or 0),
        stop_reason=summary.get("stop_reason") or (
            "frontier_empty" if not state.pending_frontier_count(connection, max_tier) else None
        ),
    )
    metrics_path = storage_path(config, "state_db").with_name("run_metrics.json")
    temporary = metrics_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    temporary.replace(metrics_path)
    print_quality_summary(summary["quality"])
    return summary
