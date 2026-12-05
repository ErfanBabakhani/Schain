"""Perform one aligned arrival using Expand's native retrieval and document pipeline."""

from dataclasses import replace
import json
import time

import pandas as pd

from .. import state
from ..benchmark_inputs import digest, restore_result, result_row
from ..benchmark_selection import known_companies
from ..config import storage_path
from ..documents import make_document, normalize_url
from ..kg.relation_evidence import DOWNSTREAM_EXPLICIT, classify_supply_direction, load_relation_evidence
from ..kg.support import edge_key, frontier_witness, load_edge_support
from ..pipeline import process_document
from ..run_config import _policy_hash
from ..sources.origin import origin_name_variants
from ..sources.ranking import discovery_candidate_is_meaningful
from ..sources.retrieve import document_kwargs_from_result, fetch_selected_full_text
from .adaptive import build_document_contexts
from .loop import _origin_edge_keys


def open_arrival(journal, config, ontology, entity, tier, name, results):
    """Separate the scorer's metadata from provider bodies held for execution."""
    aliases = origin_name_variants(name, (ontology.get("aliases") or {}).get("Company"))
    policy = load_relation_evidence(((config.get("validation") or {}).get("evidence") or {}).get("policy_file"))
    rows = {}
    for source in results:
        candidate = replace(source, text=None, cached_full_text=None, fetched_text=None)
        snippet = candidate.document_text()
        if (not snippet or not discovery_candidate_is_meaningful(candidate, name, aliases=aliases, policy=policy)
                or classify_supply_direction(name, snippet, aliases=aliases, policy=policy) == DOWNSTREAM_EXPLICIT):
            continue
        doc = make_document(snippet, **document_kwargs_from_result(source))
        key = normalize_url(source.canonical_source_url or source.url) or doc["content_hash"]
        if key in rows or state.find_document(journal.db, doc["content_hash"], doc["source_url"]):
            continue
        body = source.cached_full_text or source.text
        artifact = getattr(source, "_online_search_artifact", None) if body else None
        rows[key] = {"metadata": result_row(candidate), "source_fields": document_kwargs_from_result(source),
                     "provider_body": body if not artifact else None, "provider_body_ref": artifact}
    journal.db.execute("CREATE TABLE IF NOT EXISTS aligned_live_menus (arrival_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    with journal.db:
        journal.db.execute("INSERT OR REPLACE INTO aligned_live_menus VALUES (?,?)", (entity, json.dumps(rows)))
    journal.open(entity, list(rows), metadata={"origin": entity, "tier": tier, "company": name})


def _direct_credit(config, doc_id, origin):
    path = storage_path(config, "extracted_facts")
    if not doc_id or not path.exists():
        return []
    facts = pd.read_parquet(path, filters=[("doc_id", "=", doc_id)])
    return sorted({edge_key(row["subject_id"], row["relation"], row["object_id"])
                   for row in facts.to_dict("records") if row["object_id"] == origin and frontier_witness(row)[2]})


def _finish(journal, ledger, config, status, *, doc_id=None, after=None, error=None):
    pending = journal.pending
    origin = journal.current["metadata"]["origin"]
    tracker = set(pending["eligible_tracker_before"])
    before = set(pending["eligible_keys_before"])
    after = _origin_edge_keys(config, origin) if after is None else after
    credited = after - tracker
    observed = None if status == "censored" else len(credited)
    if status == "completed":
        status = "completed_positive" if observed else "completed_zero"
    detail = {"graph_version_after": digest(sorted(after)), "graph_document_id": doc_id,
              "error": error, "ledger_position_after": ledger["requests"]}
    if journal.spec["structural"]:
        support = load_edge_support(config)
        contested = (support.loc[(support.object_id == origin) & (support.has_supporting_conflict == True), "edge_key"]
                     if not support.empty and "has_supporting_conflict" in support else [])
        resolutions = journal.db.execute("SELECT label,mention,canonical_id FROM entity_resolution ORDER BY label,mention")
        detail.update(eligible_keys_after=sorted(after), eligibility_added=sorted(after - before),
                      eligibility_removed=sorted(before - after), credited_keys=sorted(credited),
                      directly_attributed_keys=_direct_credit(config, doc_id, origin),
                      contested_keys=sorted(contested), validation_revision=_policy_hash(config),
                      alias_revision=digest([list(row) for row in resolutions]))
    journal.current["metadata"]["eligible_tracker"] = sorted(tracker | after)
    journal.settle(ledger["spent_estimate"] - pending["physical_spend_before"], status, new_edges=observed,
                   detail=detail, embedding=pending.get("embedding") if observed is not None and doc_id else None)
    return len(credited) if observed is not None else 0


def run_arrival(journal, config, llm, ontology, manifest, benchmark, ledger_key, *, time_reason, driver=None,
                checkpoint_sink=None, progress_sink=None):
    """Run to batch close or an operational stop, keeping the native scheduler outside."""
    connection = journal.db
    arrival = journal.current
    info = arrival["metadata"]
    entity, tier, name = info["origin"], info["tier"], info["company"]
    rows = json.loads(connection.execute("SELECT payload FROM aligned_live_menus WHERE arrival_id=?",
                                         (arrival["arrival_id"],)).fetchone()[0])
    candidates = {key: restore_result(row["metadata"]) for key, row in rows.items()}
    aliases = origin_name_variants(name, (ontology.get("aliases") or {}).get("Company"))
    selection = config["expansion"]["selection"]
    totals = {"documents_processed": 0, "documents_failed": 0, "accepted_supply_edges": 0,
              "facts": 0, "nodes_merged": 0, "relationships_merged": 0}

    def ledger():
        return state.run_value(connection, ledger_key)

    def emit(source, outcome, **detail):
        if benchmark:
            benchmark.event(entity, tier, source, outcome, phase="greedy", **detail)

    while True:
        stop = time_reason(estimate=True)
        if stop:
            return stop, totals
        pending = journal.pending
        if pending and pending["transaction_status"] == "dispatching":
            doc_id = pending.get("graph_document_id")
            source = candidates[pending["document_id"]]
            if doc_id and state.document_status(connection, doc_id) in (state.RESOLVED, state.COMMITTED):
                gained = _finish(journal, ledger(), config, "completed", doc_id=doc_id)
                state.reconcile_completed_usage(connection, doc_id)
                emit(source, "processed", action=pending["selected_action"], doc_id=doc_id, recovered=True)
                if getattr(benchmark, "online", False):
                    benchmark.graph(connection, ontology, doc_id=doc_id)
                totals["documents_processed"] += 1
                totals["accepted_supply_edges"] += gained
                continue
            if ledger()["spent_estimate"] != pending["physical_spend_before"]:
                if config.get("_aligned_acknowledge_censored") == pending["decision_id"]:
                    config.pop("_aligned_acknowledge_censored")
                    _finish(journal, ledger(), config, "censored", doc_id=doc_id,
                            error="operator_reconciled_without_reward")
                    emit(source, "failed", action=pending["selected_action"], doc_id=doc_id,
                         error="operator_reconciled_without_reward")
                    totals["documents_failed"] += 1
                    continue
                journal.save("transaction_unresolved", **{**pending, "transaction_status": "unresolved",
                             "physical_spend_now": ledger()["spent_estimate"]})
                return "unresolved_transaction", totals
        if pending is None:
            keys = [key for key in arrival["menu"] if key not in arrival["consumed"]]
            if not keys:
                journal.close("empty_arrival" if not arrival["menu"] else "menu_consumed")
                return None, totals
            contexts, embeddings = build_document_contexts(
                [candidates[key] for key in keys], name, aliases=aliases,
                known_companies=known_companies(config, connection),
                history=journal.data["history"].get(entity, []),
                official_domains=selection.get("official_domains") or [], config=config,
            )
            overhead = int(selection.get("prompt_overhead_tokens_estimate", 2000))
            body = int(selection.get("full_text_tokens_estimate", 4000))
            costs = []
            for key in keys:
                snippet = llm.count_text_tokens(candidates[key].document_text())
                costs.append({"snippet": snippet + overhead, "full_text": body + overhead,
                              "both": snippet + body + overhead})
            cap = journal.spec["transaction_token_cap"]
            reserves = [{action: cap for action in journal.spec["actions"]} for _ in keys] if cap else None
            best, trace = journal.choose(keys, contexts, costs, reserves)
            if best is None:
                journal.close("no_positive_affordable_pair", trace=trace)
                return None, totals
            before = sorted(_origin_edge_keys(config, entity))
            journal.select(best, trace=trace, evidence={
                "embedding": embeddings[keys.index(best["document_id"])].tolist(),
                "eligible_keys_before": before, "eligible_tracker_before": info.get("eligible_tracker", before),
                "graph_version_before": digest(before), "ledger_position_before": ledger()["requests"],
                "physical_spend_before": ledger()["spent_estimate"],
            })
            if getattr(benchmark, "online", False):
                benchmark.emit("aligned_decision", company_id=entity, tier=tier, arrival_id=arrival["arrival_id"],
                               action=best["selected_action"], decision_id=journal.pending["decision_id"])
            pending = journal.pending
        key, action = pending["document_id"], pending["selected_action"]
        source = replace(candidates[key])
        llm.benchmark_phase = "greedy"
        journal.dispatch()
        if action in ("full_text", "both"):
            artifact = rows[key]["provider_body_ref"]
            if artifact and getattr(benchmark, "online", False):
                source.cached_full_text = benchmark.recorded_provider_body(artifact, source)
                source._online_search_artifact = artifact
            else:
                source.cached_full_text = rows[key]["provider_body"]
            fetch_selected_full_text(source, config, manifest,
                                     **({"online": benchmark} if getattr(benchmark, "online", False) else {}))
            if not source.text:
                _finish(journal, ledger(), config, "failed_zero", error=source.fetch_error or "full_text_unavailable")
                emit(source, "fetch_failed", action=action, error=source.fetch_error)
                totals["documents_failed"] += 1
                continue
            if action == "both":
                source.text = f"Search title and snippets:\n{source.title}\n{source.snippet}\n\nFull document:\n{source.text}"
        document = make_document(source.document_text(), **(rows[key]["source_fields"] if action == "snippet"
                                                            else document_kwargs_from_result(source)))
        document.update(processing_action=action, origin_entity_name=name)
        known = state.find_document(connection, document["content_hash"], document.get("source_url"))
        doc_id = known["doc_id"] if known else document["doc_id"]
        if known and known["status"] in (state.RESOLVED, state.COMMITTED):
            state.add_document_origin(connection, doc_id, entity, tier)
            _finish(journal, ledger(), config, "completed")
            emit(source, "duplicate", action=action, doc_id=doc_id)
            continue
        journal.dispatch(graph_document_id=doc_id)
        state.reserve_document(connection, doc_id, entity)
        emit(source, "selected", action=action, doc_id=doc_id)
        manifest.mark_selected(source)
        cap = journal.spec["transaction_token_cap"]
        llm.aligned_transaction = {"ceiling": pending["physical_spend_before"] + cap, "rejected": False} if cap else None
        started = time.monotonic()
        try:
            report = process_document(document, config, connection, llm, ontology, driver,
                                      origin_entity=entity, tier=tier, checkpoint_sink=checkpoint_sink,
                                      progress_sink=progress_sink)
            if ledger().get("first_rejection") or (llm.aligned_transaction or {}).get("rejected"):
                raise RuntimeError("a request was rejected during aligned processing")
        except Exception as error:
            budget_stop = ledger().get("first_rejection")
            cap_stop = (llm.aligned_transaction or {}).get("rejected")
            stoppage = getattr(error, "stop_reason", None)
            paused = stoppage in ("pause_requested", "runtime_deadline")
            # A paused action that sent no request can be resumed as the same action.
            if paused and ledger()["spent_estimate"] == pending["physical_spend_before"]:
                return "pause_requested" if stoppage == "pause_requested" else "runtime_budget", totals
            _finish(journal, ledger(), config, "censored", doc_id=doc_id, error=type(error).__name__)
            state.finish_document_usage(connection, doc_id, entity, completed=False, elapsed_seconds=time.monotonic() - started)
            emit(source, "failed", action=action, doc_id=doc_id, error=type(error).__name__)
            totals["documents_failed"] += 1
            if budget_stop:
                return "token_budget", totals
            if paused:
                return "pause_requested" if stoppage == "pause_requested" else "runtime_budget", totals
            if not cap_stop:
                # Preserve the operational error and the censored transaction charge.
                raise
            continue
        finally:
            llm.aligned_transaction = None
        gained = _finish(journal, ledger(), config, "completed", doc_id=doc_id)
        state.finish_document_usage(connection, doc_id, entity, completed=True, expansion_edges=gained,
                                    elapsed_seconds=time.monotonic() - started, metrics=report)
        emit(source, "processed", action=action, doc_id=doc_id)
        manifest.record_document(source, doc_id, "processed")
        if getattr(benchmark, "online", False):
            benchmark.graph(connection, ontology, doc_id=doc_id)
        totals["documents_processed"] += 1
        totals["accepted_supply_edges"] += gained
        for field in ("facts", "nodes_merged", "relationships_merged"):
            totals[field] += report.get(field, 0)
