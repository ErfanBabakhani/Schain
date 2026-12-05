"""Explicit prepare, dry-run, run, and report commands for policy comparison."""

import argparse
from contextlib import ExitStack, closing, contextmanager, nullcontext
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import signal
import subprocess
import time
from uuid import uuid4

from . import state
from .benchmark_inputs import (
    ALIGNED, FROZEN_MODES, MODES, ONLINE, ONLINE_POLICIES, POLICIES, PRIMARY, THEORY, THEORY_POLICIES,
    Replay, digest, initial_bytes, load_dataset,
    record_dataset, result_key, retrieval_fingerprint, targets_for,
)
from .benchmark_online import BenchmarkPaused, OnlineBenchmark, last_activity, limits, reset_prompt_cache, retrieval_identity
from .benchmark_report import collect, export_comparison, read_json, write_csv
from .benchmark_selection import run_selection
from .checkpoint import atomic_write_json
from .config import REPO_ROOT, _deep_merge, load_config, validate_expansion_config
from .documents import normalize_url
from .expansion.input_budget import budgeted_llm
from .expansion.loop import run_expand
from .llm.provider import InputTokenBudgetExceeded, RuntimeDeadlineExceeded, _public_endpoint, build_llm, load_tokenizer
from .names import canonical_id
from .ontology import load_ontology
from .run_config import _policy_hash, _safe, _safe_config

logger = logging.getLogger(__name__)


class SessionTimeLimit(Exception):
    pass


def arm_config(config_path, mode, policy, seed=None, warmup=None, budget=None, batch_size=None):
    config = load_config(config_path)
    expansion = config["expansion"]
    selection = expansion.setdefault("selection", {})
    if policy == ALIGNED:
        preset = (config.get("benchmark") or {}).get("aligned_selection") or {}
        selection = expansion["selection"] = _deep_merge(selection, preset)
        warmup = batch_size = None
    selection["policy"] = policy
    for key, provided, default in (
        ("total_input_tokens", budget, 200000), ("random_seed", seed, 42),
        ("warmup_candidates", warmup, 0 if policy == ALIGNED else 200),
        ("snippet_batch_size", batch_size, 1 if policy == ALIGNED else 10),
    ):
        selection[key] = int(selection.get(key, default) if provided is None else provided)
    selection.setdefault("target_tokens_per_candidate", 1000)
    retrieval = expansion.setdefault("retrieval", {})
    if mode == "selection-only" or policy in ("adaptive_linucb", ALIGNED):
        expansion.update(max_documents=None, max_documents_per_run=None)
        retrieval.update(target_documents_per_entity=0, max_documents_per_entity=None,
                         target_documents_by_tier={}, max_documents_by_tier={})
    if mode == "selection-only":
        allowed = selection.setdefault("allowed_actions", ["snippet"])
        if (not isinstance(allowed, list) or not allowed
                or any(action not in ("snippet", "full_text") for action in allowed)
                or len(set(allowed)) != len(allowed)):
            raise ValueError("selection-only allowed_actions must be a nonempty unique list of "
                             "snippet and full_text. Skip is implicit.")
        selection["candidate_pool_policy"] = "title_snippet"
        retrieval.update(zero_yield_rescue=False, max_candidates_per_domain=None)
        config.setdefault("runtime", {})["max_minutes"] = 0
    if mode == ONLINE:
        allowed = selection.setdefault("allowed_actions", ["snippet", "full_text"])
        expected = ["full_text", "snippet"]
        if (config.get("benchmark") or {}).get("policies") == ["adaptive_linucb", ALIGNED]:
            expected = ["both", *expected]
        if not isinstance(allowed, list) or sorted(map(str, allowed)) != expected:
            raise ValueError(f"online configuration requires allowed_actions {expected}. Skip is implicit.")
        if policy == "legacy":
            selection.pop("candidate_pool_policy", None)
        window = config["llm"].get("context_window")
        if window is not None:
            if int(window) <= int(config["llm"].get("max_tokens") or 0):
                raise ValueError("llm.context_window must exceed llm.max_tokens")
            config["llm"]["context_window"] = int(window)
        config["_benchmark_online"] = True
    config["runtime"].update(resume=True, restart_from_scratch=False)
    config["llm"].update(client_max_retries=0, rate_limit_max_attempts=1)
    config["save"] = {"enabled": False}
    config["verification"] = {"enabled": False}
    config["distributed"] = {"enabled": False}
    config["state"] = {"backend": "sqlite"}
    config["checkpoint_store"] = {"enabled": False}
    config["_benchmark_offline"] = True
    if (selection["random_seed"] < 0 or selection["warmup_candidates"] < 0
            or not 1 <= selection["snippet_batch_size"] <= 10):
        raise ValueError("seed and warmup must be nonnegative, batch size must be 1–10")
    validate_expansion_config(config)
    return config


def isolate(config, directory):
    # Snapshot, Parquet files, logs, trace and all derived caches live inside one arm.
    artifacts = {
        "raw_documents": "documents.jsonl", "normalized_documents": "documents.parquet",
        "extracted_facts": "facts.parquet", "extractions": "extractions",
        "search_results": "search_results.parquet", "entity_resolution": "resolution.parquet",
        "rejected_facts": "rejected.parquet", "edge_support": "support.parquet",
        "verification_evidence": "verification.parquet", "extraction_integrity": "integrity.json",
        "state_db": "state.db", "graph_export": "graph.json", "logs": "logs",
        "run_config": "run_config.json", "audit_trace": "audit",
    }
    config["storage"] = {key: str(directory / name) for key, name in artifacts.items()}
    config["audit"] = {"enabled": False}


def configs_for(args):
    policies = POLICIES
    if args.mode == ONLINE:
        opts = load_config(args.config).get("benchmark") or {}
        policies = tuple(opts.get("policies") or (ONLINE_POLICIES if opts.get("aligned_selection") else POLICIES))
        if policies not in (POLICIES, ONLINE_POLICIES, ("adaptive_linucb", ALIGNED)):
            raise ValueError("unsupported online benchmark policy roster")
    return {policy: arm_config(args.config, args.mode, policy, getattr(args, "seed", None),
                               getattr(args, "warmup", None), getattr(args, "budget", None),
                               getattr(args, "batch_size", None)) for policy in policies}


def inventory_for(targets, entries, ontology, max_tier):
    aliases = {canonical_id("Company", alias): name
               for alias, name in (ontology.get("aliases", {}).get("Company") or {}).items()}
    inventory = {(key, tier): (name, key, tier) for name, key, tier in targets}
    for entry in entries:
        tier_text, sep, name = entry.partition(":")
        if not sep or not name.strip() or not tier_text.isdecimal():
            raise ValueError("--company must use TIER:NAME")
        name, tier = name.strip(), int(tier_text)
        if not 0 <= tier < max_tier:
            raise ValueError(f"recorded inventory must use tiers below {max_tier}")
        key = canonical_id("Company", aliases.get(canonical_id("Company", name), name))
        inventory.setdefault((key, tier), (name, key, tier))
    return list(inventory.values())


def git_provenance():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=REPO_ROOT, stderr=subprocess.DEVNULL)

    commit = git("rev-parse", "HEAD").decode().strip()
    names = set(git("ls-files", "-z", "--cached", "--others", "--exclude-standard",
                    "--", "schain", "config", "pyproject.toml").decode().split("\0"))
    hashes = {
        name: hashlib.sha256((REPO_ROOT / name).read_bytes()).hexdigest()
        for name in sorted(names) if name and (REPO_ROOT / name).is_file()
    }
    return {"git_commit": commit, "working_source_sha256": digest(hashes)}


def validate_inputs(archive, mode, configs, targets):
    if archive["mode"] != mode:
        raise ValueError("dataset was prepared for a different experimental mode")
    if archive["targets"] != [list(target) for target in targets] and archive["targets"] != targets:
        raise ValueError("configured targets differ from the frozen dataset")
    if retrieval_fingerprint(configs, mode) != archive["retrieval_config_sha256"]:
        raise ValueError("retrieval settings differ from the frozen dataset")
    profiles = ("shared",) if mode == "selection-only" else POLICIES
    for profile in profiles:
        replay = Replay(archive, profile)
        for _, key, tier in targets:
            replay.entry(key, tier, PRIMARY)


@contextmanager
def run_lock(directory):
    with (directory / ".lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            if not handle.read(1):
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def event_sink(connection):
    connection.execute("""
        CREATE TABLE IF NOT EXISTS benchmark_events (
            candidate_id TEXT, outcome TEXT, phase TEXT, doc_id TEXT, detail TEXT,
            PRIMARY KEY(candidate_id, outcome)
        )
    """)
    connection.commit()

    def log(entity, tier, result, outcome, *, phase=None, doc_id=None, **detail):
        source = normalize_url(result.canonical_source_url or result.url) or result_key(result)
        candidate_id = digest([entity, tier, source])
        with connection:
            connection.execute(
                "INSERT OR IGNORE INTO benchmark_events VALUES(?,?,?,?,?)",
                (candidate_id, outcome, phase, doc_id, json.dumps(detail)),
            )
    return log


def run_arm(args, *, llm_factory=None, tokenizer_factory=None, interrupted=lambda: False):
    if args.mode == THEORY:
        from .benchmark_theory import run_theory

        return run_theory(args, interrupted=interrupted)
    if getattr(args, "parameter_norm_bound", None) is not None or getattr(args, "replay_order", "chronological") != "chronological":
        raise ValueError("--parameter-norm-bound and --replay-order are for theory-replay")
    configs = configs_for(args)
    if args.policy not in configs:
        raise ValueError(f"{args.policy} is not enabled for this benchmark configuration")
    config = configs[args.policy]
    online_mode = args.mode == ONLINE
    if online_mode and getattr(args, "dataset", None) is not None:
        raise ValueError("online-full-pipeline starts from seeds and does not take --dataset")
    if not online_mode and getattr(args, "dataset", None) is None:
        raise ValueError("this frozen benchmark mode requires --dataset")
    archive = None if online_mode else load_dataset(args.dataset)
    ontology = load_ontology(config)
    targets = targets_for(config, ontology)
    if archive is not None:
        validate_inputs(archive, args.mode, configs, targets)
    elif not targets:
        raise ValueError("configure at least one target seed")
    settings = config["expansion"]["selection"]
    seed, budget = settings["random_seed"], settings["total_input_tokens"]
    model = config["llm"].get("model")
    tokenizer_model = config["llm"].get("tokenizer_model") or model
    if not tokenizer_model or not model:
        raise ValueError("configure the model and its matching tokenizer")
    run_dir = (args.workspace / args.mode / f"seed-{seed}-{args.policy}").resolve()
    isolate(config, run_dir)
    if online_mode:
        config["audit"] = {"enabled": True, "capture_content": True, "path": config["storage"]["audit_trace"]}
    provenance = git_provenance()
    comparison_settings = {
        policy: {**_safe_config(arm), "relation_policy_sha256": _policy_hash(arm)}
        for policy, arm in configs.items()
    }
    for arm in comparison_settings.values():
        arm["expansion"]["selection"].pop("random_seed")
        if online_mode:
            arm["llm"]["effective_endpoint"] = _public_endpoint(
                arm["llm"].get("base_url") or os.environ.get("LLM_API_BASE_URL")
            )
    manifest = {
        **provenance, "mode": args.mode, "policy": args.policy, "random_seed": seed,
        "warmup_candidates": settings["warmup_candidates"], "input_token_budget": budget,
        "dataset_version": archive["dataset_version"] if archive else None,
        "dataset_sha256": archive["dataset_sha256"] if archive else None,
        "initial_graph_sha256": (archive["initial_facts"] or {}).get("sha256") if archive else None,
        "comparison_sha256": digest([provenance, archive["dataset_sha256"] if archive else seed, comparison_settings]),
        "targets": targets, "model": model, "tokenizer_model": tokenizer_model,
        "effective_config": {**_safe_config(config), **_safe({
            key: config[key] for key in ("storage", "save", "verification", "distributed", "state",
                                        "checkpoint_store", "audit")
        })},
        "relation_policy_sha256": _policy_hash(config),
        "shared_preparation": archive["preparation"] if archive else None,
    }
    extend_budget = getattr(args, "extend_budget", None)
    extend_minutes = getattr(args, "extend_minutes", None)
    reset_cache = getattr(args, "reset_prompt_cache", False)
    acknowledge = getattr(args, "acknowledge_censored", None)
    if acknowledge is not None and not (online_mode and args.policy == ALIGNED and args.resume):
        raise ValueError("--acknowledge-censored requires online aligned_linucb --resume")
    if acknowledge is not None:
        config["_aligned_acknowledge_censored"] = acknowledge
    if (extend_budget is not None or extend_minutes is not None) and not (online_mode and args.resume):
        raise ValueError("--extend-budget and --extend-minutes require online-full-pipeline --resume")
    if reset_cache and (not online_mode or args.resume or args.policy == next(iter(configs))):
        raise ValueError("--reset-prompt-cache is for the initial session of a later online arm")
    if online_mode:
        active_minutes = float(config["runtime"].get("max_minutes") or 0)
        if not math.isfinite(active_minutes) or active_minutes <= 0:
            raise ValueError("online runtime.max_minutes must be finite and positive")
        retrieval_sha = retrieval_identity(next(iter(configs.values())), provenance)
        cache_path = run_dir.parent / f"seed-{seed}-retrieval.sqlite3"
        manifest.update(active_minutes=active_minutes, retrieval_config_sha256=retrieval_sha,
                        shared_retrieval_cache=cache_path.name, execution_order=list(configs),
                        comparison_settings=comparison_settings,
                        timing_note="Arms run in recorded order. Shared retrieval and model cache hits can affect timing.")
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        if online_mode:
            locks.enter_context(run_lock(run_dir.parent))
            earlier = tuple(configs)[:tuple(configs).index(args.policy)]
            earlier_dirs = [run_dir.with_name(f"seed-{seed}-{policy}") for policy in earlier]
            for policy, arm_dir in zip(earlier, earlier_dirs):
                if not (arm_dir / "session.json").is_file() or not (arm_dir / "experiment.json").is_file():
                    raise ValueError(f"run {policy} first in this online workspace")
                other_run = read_json(arm_dir / "experiment.json")
                if other_run["comparison_sha256"] != manifest["comparison_sha256"]:
                    raise ValueError("online arms must use the same comparison configuration and code")
                if not read_json(arm_dir / "session.json").get("stop_reason"):
                    raise ValueError(f"resume the interrupted {policy} session before starting another arm")
            if not cache_path.is_file() and (earlier or (run_dir / "online_events.sqlite3").exists()):
                raise ValueError("shared online retrieval cache is missing. Restore the workspace cache to continue.")
        if not args.resume:
            run_dir.mkdir()
        elif not (run_dir / "experiment.json").is_file():
            raise ValueError(f"no benchmark repetition to resume in {run_dir}")
        locks.enter_context(run_lock(run_dir))
        path = run_dir / "experiment.json"
        session_path = run_dir / "session.json"
        previous = read_json(session_path) if session_path.exists() else {}
        if path.exists():
            saved = read_json(path)
            if digest(manifest) != saved["identity_sha256"]:
                raise ValueError("benchmark inputs, configuration, or code changed since this repetition started")
            if not online_mode and previous.get("stop_reason") in {"candidate_exhaustion", "frontier_exhaustion",
                                               "token_budget", "document_budget"}:
                return collect(run_dir)
            run_id = saved["run_id"]
        else:
            run_id = uuid4().hex
            data = initial_bytes(archive) if archive else None
            if data is not None:
                (run_dir / "initial_facts.parquet").write_bytes(data)
                (run_dir / "facts.parquet").write_bytes(data)
            atomic_write_json(path, {**manifest, "run_id": run_id, "identity_sha256": digest(manifest)})
        if online_mode:
            with closing(state.connect(run_dir / "state.db", journal_mode="DELETE")) as db:
                budget, active_minutes = limits(db, {**manifest, "run_id": run_id},
                                               extend_budget=extend_budget, extend_minutes=extend_minutes)
            if (previous.get("stop_reason") in ("frontier_exhaustion", "provider_failure")
                    or (previous.get("stop_reason") == "token_budget"
                        and budget == previous.get("input_token_budget"))):
                return collect(run_dir)
            settings["total_input_tokens"] = budget
            config["runtime"]["max_minutes"] = active_minutes
            config["audit"]["run_id"] = run_id
        started = time.monotonic()
        elapsed_before = previous.get("elapsed_seconds", 0.0)
        if online_mode:
            elapsed_before = max(elapsed_before, last_activity(run_dir))
        elif previous.get("started_at") and not previous.get("stop_reason"):
            stamps = [(run_dir / name).stat().st_mtime for name in ("state.db", "state.db-wal")
                      if (run_dir / name).exists()]
            elapsed_before += max(0.0, max(stamps, default=0) - previous["started_at"])
        atomic_write_json(session_path, {"elapsed_seconds": elapsed_before, "started_at": time.time()})
        stop, error_message, pipeline_summary = "error", None, None

        def active_elapsed():
            return elapsed_before + time.monotonic() - started

        def time_limit_reached():
            return ((online_mode and active_elapsed() >= active_minutes * 60)
                    or bool(args.session_minutes and time.monotonic() - started >= args.session_minutes * 60))

        def check_time():
            if interrupted():
                if online_mode:
                    raise BenchmarkPaused("online benchmark pause requested")
                raise KeyboardInterrupt
            if time_limit_reached():
                if online_mode:
                    raise RuntimeDeadlineExceeded("online benchmark active-runtime limit reached")
                raise SessionTimeLimit("benchmark session limit reached")

        try:
            tokenizer = (tokenizer_factory(tokenizer_model) if tokenizer_factory else
                         load_tokenizer(tokenizer_model, local_files_only=True))
            if not getattr(tokenizer, "chat_template", None):
                raise ValueError("benchmark requires a tokenizer with a chat template")
            template_path = run_dir / "tokenizer.json"
            template = {"chat_template_sha256": digest(tokenizer.chat_template),
                        "model_max_length": getattr(tokenizer, "model_max_length", None)}
            backend_tokenizer = getattr(tokenizer, "backend_tokenizer", None)
            if backend_tokenizer is not None:
                template["tokenizer_sha256"] = digest(backend_tokenizer.to_str())
            elif hasattr(tokenizer, "get_vocab"):
                template["tokenizer_sha256"] = digest([tokenizer.get_vocab(), tokenizer.special_tokens_map])
            if template_path.exists() and read_json(template_path) != template:
                raise ValueError("configured tokenizer chat template or context size changed")
            for arm_dir in earlier_dirs if online_mode else ():
                other_template = arm_dir / "tokenizer.json"
                if other_template.exists() and read_json(other_template) != template:
                    raise ValueError("the online arms must use the same tokenizer snapshot")
            atomic_write_json(template_path, template)
            llm = (llm_factory or build_llm)(config)
            with closing(state.connect(run_dir / "state.db", journal_mode="DELETE" if online_mode else "WAL")) as db:
                state.set_run_value(db, "run_id", run_id)
                profile = "shared" if args.mode == "selection-only" else args.policy
                online = None
                if online_mode:
                    online = OnlineBenchmark(cache_path, retrieval_sha, run_dir, args.policy, run_id,
                                             tokenizer, event_sink(db), active_elapsed, check_time)
                    config["_online_recorder"] = online
                    online.emit("session_started", input_token_budget=budget, active_minutes=active_minutes,
                                resumed=args.resume, prompt_cache_reset_requested=reset_cache)
                    if reset_cache:
                        reset_prompt_cache(config)
                        online.emit("prompt_cache_reset", outcome="success")
                replay = online or Replay(archive, profile, tokenizer=tokenizer, event=event_sink(db))
                if args.mode == "selection-only":
                    llm = budgeted_llm(config, db, run_id, llm, tokenizer, tokenizer_model, strict=True)
                    stop = run_selection(config, db, llm, ontology, replay, targets, run_id,
                                         check_time=check_time)
                else:
                    with online.activity_clock() if online else nullcontext():
                        pipeline_summary = run_expand(
                            config, db, llm, ontology, retrieval_checkpoint=None if online else replay, benchmark=replay,
                            should_pause=lambda: interrupted() or time_limit_reached(),
                        )
                    raw_stop = pipeline_summary["stop_reason"]
                    stop = {
                        "frontier_empty": "frontier_exhaustion", "runtime_budget": "time_limit",
                        "runtime_reserve": "time_limit", "pause_requested": "time_limit",
                    }.get(raw_stop, raw_stop or "error")
                    if stop == "unresolved_transaction":
                        from .expansion.aligned import CHECKPOINT

                        decision = state.run_value(db, CHECKPOINT)["pending"]["decision_id"]
                        error_message = (f"Aligned decision {decision} has an ambiguous debit. Review the ledger and graph "
                                         f"before resuming with --acknowledge-censored {decision}.")
                    if pipeline_summary["completion"].get("failed_frontier") and stop == "frontier_exhaustion":
                        stop = "candidate_errors"
                    if interrupted() and stop == "time_limit":
                        stop = "external_interruption"
                    if online:
                        online.graph(db, ontology)
                        if stop == "frontier_exhaustion" and (failure := online.retrieval_failed()):
                            stop = "provider_failure"
                            error_message = (f"Frozen retrieval failure for {failure.get('provider')}: "
                                             f"{failure.get('error') or failure.get('http_status')}. "
                                             "Check provider access and online_events.sqlite3.")
        except InputTokenBudgetExceeded:
            stop = "token_budget"
        except (SessionTimeLimit, RuntimeDeadlineExceeded):
            stop = "time_limit"
        except (KeyboardInterrupt, BenchmarkPaused):
            stop = "external_interruption"
        except Exception as error:
            error_message = f"{type(error).__name__}: {error}"
            logger.exception("benchmark repetition failed")
        finally:
            session = {"stop_reason": stop, "error": error_message,
                       "elapsed_seconds": active_elapsed(), "pipeline_summary": pipeline_summary}
            if online_mode:
                session.update(input_token_budget=budget, active_minutes=active_minutes)
                if recorder := config.get("_online_recorder"):
                    recorder.emit("session_finished", stop_reason=stop)
            atomic_write_json(session_path, session)
        report = collect(run_dir)
        atomic_write_json(run_dir / "report.json", report)
        write_csv(run_dir / "report.csv", [{key: value for key, value in report.items() if key != "relationships"}])
        if online_mode:
            from .benchmark_report import write_online_candidates, write_online_minutes
            write_online_minutes(run_dir, report)
            write_online_candidates(run_dir)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m schain.benchmark", description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "dry-run", "run"):
        action = actions.add_parser(command)
        action.add_argument("--mode", choices=FROZEN_MODES if command == "prepare" else MODES, required=True)
        action.add_argument("--config", type=Path, default=REPO_ROOT / "config/selection_benchmark.yaml")
        action.add_argument("--dataset", type=Path, required=command == "prepare")
        if command == "prepare":
            action.add_argument("--version", required=True)
            action.add_argument("--company", action="append", default=[], metavar="TIER:NAME")
            action.add_argument("--initial-facts", type=Path)
            action.add_argument("--allow-search-errors", action="store_true")
        else:
            action.add_argument("--seed", type=int)
            action.add_argument("--warmup", type=int)
            action.add_argument("--budget", type=int)
            action.add_argument("--batch-size", type=int)
        if command == "run":
            action.add_argument("--policy", choices=THEORY_POLICIES, required=True)
            action.add_argument("--workspace", type=Path, required=True)
            action.add_argument("--resume", action="store_true")
            action.add_argument("--session-minutes", type=float, default=0)
            action.add_argument("--extend-budget", type=int, help="increase the cumulative online input-token ceiling")
            action.add_argument("--extend-minutes", type=float, help="increase the cumulative online active-runtime allowance")
            action.add_argument("--reset-prompt-cache", action="store_true", help="reset the configured vLLM cache before Adaptive")
            action.add_argument("--acknowledge-censored", type=int, metavar="DECISION_ID",
                                help="settle a reviewed ambiguous aligned dispatch without a reward label")
        if command in ("dry-run", "run"):
            action.add_argument("--replay-order", choices=("chronological", "shuffled"), default="chronological")
            action.add_argument("--parameter-norm-bound", type=float, help="explicit scalar bound for theory replay")
    report_parser = actions.add_parser("report")
    report_parser.add_argument("--workspace", type=Path, required=True)
    report_parser.add_argument("--labels", type=Path)
    report_parser.add_argument("--token-checkpoint", action="append", type=int, default=[],
                               help="online comparison checkpoint in consumed input tokens (repeatable)")
    fixture_parser = actions.add_parser("theory-fixture")
    fixture_parser.add_argument("--kind", choices=("additive", "overlap", "counterexample", "periodic", "stationary"), required=True)
    fixture_parser.add_argument("--output", type=Path, required=True)
    fixture_parser.add_argument("--batches", type=int, default=4)
    fixture_parser.add_argument("--seed", type=int, default=42)
    diag_parser = actions.add_parser("theory-diagnostics")
    diag_parser.add_argument("--dataset", type=Path, required=True)
    diag_parser.add_argument("--reference", type=Path)
    diag_parser.add_argument("--run-dir", type=Path)
    diag_parser.add_argument("--output", type=Path, required=True)
    diag_parser.add_argument("--exact-oracle", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    try:
        if args.command == "theory-fixture":
            from .benchmark_diagnostics import synthetic_fixture
            from .benchmark_theory import freeze_manifest

            freeze_manifest(args.output, synthetic_fixture(args.kind, args.batches, args.seed))
            print(args.output)
            return 0
        if args.command == "theory-diagnostics":
            from .benchmark_diagnostics import diagnose, exact_causal_oracle, singleton_exact_marginals
            from .benchmark_theory import load_manifest

            archive = load_manifest(args.dataset)
            run = read_json(args.run_dir / "experiment.json") if args.run_dir else {}
            if run and (run["mode"] != THEORY or run["dataset_sha256"] != archive["manifest_sha256"]):
                raise ValueError("the diagnostics run does not match the frozen theory manifest")
            report = diagnose(archive, read_json(args.reference) if args.reference else None,
                              reference_tokens=run.get("controller", {}).get("cost_reference_tokens", 1000),
                              order=run.get("replay_order", "chronological"),
                              database=args.run_dir / "state.db" if args.run_dir else None,
                              structural_enabled=run.get("controller", {}).get("structural", True),
                              allocation_enabled=run.get("controller", {}).get("allocation", True))
            if args.exact_oracle:
                report["exact_oracle"] = exact_causal_oracle(archive, shuffled=run.get("replay_order") == "shuffled")
                if archive.get("generator", {}).get("kind") == "counterexample" and run.get("replay_order") != "shuffled":
                    report["exact_marginal_singleton_control"] = singleton_exact_marginals(archive)
            atomic_write_json(args.output, report)
            print(args.output)
            return 0
        if args.command == "report":
            if any(value < 0 for value in args.token_checkpoint):
                raise ValueError("token checkpoints must be nonnegative")
            print(export_comparison(args.workspace.resolve(), args.labels, args.token_checkpoint))
            return 0
        if args.command == "run":
            if not math.isfinite(args.session_minutes) or args.session_minutes < 0:
                raise ValueError("session minutes must be finite and nonnegative")

            requested = False

            def interrupt(*_):
                nonlocal requested
                if requested:
                    raise KeyboardInterrupt
                requested = True

            original = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
            try:
                report = run_arm(args, interrupted=lambda: requested)
            finally:
                for sig, handler in original.items():
                    signal.signal(sig, handler)
            print(f"{report['policy']} seed {report['random_seed']}: {report['stop_reason']}")
            if args.mode == ONLINE:
                print(f"Input tokens consumed: {report['input_tokens']} / {report['input_token_budget']}")
                if report["error"]:
                    print(report["error"])
                elif report.get("retrieval_issues"):
                    print("Some retrieval requests failed. See retrieval_issues in report.json.")
                return 0 if report["stop_reason"] in {
                    "frontier_exhaustion", "token_budget", "time_limit", "document_budget",
                } else 1
            return 0 if report["complete"] else 1
        if args.mode == THEORY:
            from .benchmark_theory import load_manifest

            archive = load_manifest(args.dataset)
            print(f"{THEORY}: K={len(archive['arrivals'])}, known charged budget={archive['budget']}")
            return 0
        configs = configs_for(args)
        config = next(iter(configs.values()))
        ontology = load_ontology(config)
        targets = targets_for(config, ontology)
        if not targets:
            raise ValueError("configure at least one target seed")
        if args.command == "prepare":
            inventory = inventory_for(targets, args.company, ontology, int(config["expansion"]["max_tier"]))
            if args.mode == "selection-only" and args.company:
                raise ValueError("--company is only for the full-pipeline search inventory")
            record_dataset(args.dataset.resolve(), args.mode, configs, targets, inventory, args.version,
                           initial_facts=args.initial_facts, allow_search_errors=args.allow_search_errors,
                           provenance=git_provenance())
            print(args.dataset.resolve())
        elif args.mode == ONLINE:
            if args.dataset is not None:
                raise ValueError("online-full-pipeline starts from seeds and does not take --dataset")
            print(f"{args.mode}: {len(targets)} seed targets, search tiers 0 through {config['expansion']['max_tier'] - 1}")
            print(f"{config['expansion']['selection']['total_input_tokens']} input tokens per policy")
        else:
            if args.dataset is None:
                raise ValueError("this frozen benchmark mode requires --dataset")
            archive = load_dataset(args.dataset)
            validate_inputs(archive, args.mode, configs, targets)
            print(f"{args.mode}: {archive['dataset_sha256']}")
            print(f"{len(targets)} seed targets, {len(archive['entries'])} frozen retrieval entries")
            print(f"{config['expansion']['selection']['total_input_tokens']} input tokens per repetition")
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
