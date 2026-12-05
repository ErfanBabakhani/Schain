"""Frozen exogenous replay. Model A charges are synthetic or fixed archive charges."""

from contextlib import closing
import json
import math
import time
from random import Random
from statistics import pvariance
from uuid import uuid4

import numpy as np

from . import state
from .benchmark_inputs import THEORY, THEORY_POLICIES, digest
from .checkpoint import atomic_write_json
from .config import load_config
from .expansion.adaptive import ACTIONS, choose_action, normalize_reward
from .expansion.aligned import AlignedJournal, CHECKPOINT, contexts_array, positive, settings
from .expansion.loop import _affordable_action_indices

SCHEMA = 1
DEDUP = "within_arrival_document_id"


def freeze_manifest(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    archive = {**payload, "manifest_sha256": digest(payload)}
    validate_manifest(archive)
    with path.open("x", encoding="utf-8"):
        pass
    atomic_write_json(path, archive)


def load_manifest(path):
    if path is None:
        raise ValueError("theory-replay requires --dataset pointing to a sealed exogenous manifest")
    archive = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(archive, dict) or archive.get("manifest_sha256") != digest({
            key: value for key, value in archive.items() if key != "manifest_sha256"}):
        raise ValueError("theory manifest SHA-256 does not match the frozen payload")
    validate_manifest(archive)
    return archive


def _key_set(values, description):
    if not isinstance(values, list) or any(not isinstance(key, str) or not key for key in values):
        raise ValueError(f"{description} must be a list of nonempty keys")
    return set(values)


def validate_manifest(archive):
    if (archive.get("schema_version") != SCHEMA or archive.get("deduplication") != DEDUP
            or archive.get("charge_kind") not in ("synthetic", "permanently_charged_reservation")):
        raise ValueError("theory manifest requires schema 1, an explicit fixed charge kind and within-arrival deduplication")
    arrivals = archive.get("arrivals")
    if not isinstance(arrivals, list) or not arrivals or archive.get("horizon") != len(arrivals):
        raise ValueError("the manifest horizon must equal the number of ordered arrivals")
    if type(archive.get("budget")) is not int or archive["budget"] <= 0:
        raise ValueError("the manifest budget must be a positive integer")
    allowed = _key_set(archive.get("allowed_actions"), "allowed_actions")
    if not allowed or not allowed <= set(ACTIONS) or len(allowed) != len(archive["allowed_actions"]):
        raise ValueError("the theory manifest must list unique allowed paid modes")
    graph = archive.get("initial_graph")
    if not isinstance(graph, dict):
        raise ValueError("theory manifest requires an initial graph keyed by origin")
    for keys in graph.values():
        _key_set(keys, "initial graph")
    ids = set()
    for arrival in arrivals:
        arrival_id, origin, menu = arrival["arrival_id"], arrival["origin"], arrival["candidates"]
        if not isinstance(arrival_id, str) or not arrival_id or arrival_id in ids or not isinstance(origin, str) or not origin:
            raise ValueError("arrival IDs must be unique nonempty strings with a valid origin")
        ids.add(arrival_id)
        documents = set()
        for doc in menu:
            doc_id = doc["document_id"]
            if not isinstance(doc_id, str) or not doc_id or doc_id in documents:
                raise ValueError(f"duplicate or missing document_id in {arrival_id}")
            documents.add(doc_id)
            if not all(isinstance(doc[field], str) for field in ("title", "snippet", "url", "group")):
                raise ValueError("theory candidates require textual metadata and an evidence group")
            if type(doc.get("rank")) is not int or doc["rank"] <= 0:
                raise ValueError("theory candidates need a positive integer search rank")
            contexts_array([doc["features"]])
            _key_set(doc.get("mentions", []), "candidate mentions")
            if "embedding" in doc:
                vector = np.asarray(doc["embedding"], dtype=float)
                if vector.ndim != 1 or len(vector) != 384 or not np.isfinite(vector).all() or np.linalg.norm(vector) > 1.00001:
                    raise ValueError("candidate embedding must be a finite 384-element unit-ball vector")
            if not doc["charges"] or not set(doc["charges"]) <= allowed or set(doc["charges"]) != set(doc["outcomes"]):
                raise ValueError("every eligible mode requires one positive charge and one hidden resolved outcome")
            for action, cost in doc["charges"].items():
                mark = doc["outcomes"][action]
                if type(cost) is not int or cost <= 0 or mark["status"] not in ("completed", "failed_zero"):
                    raise ValueError("known-charge modes require positive integer charges and resolved outcomes")
                keys = _key_set(mark["keys"], "hidden outcome keys")
                _key_set(mark.get("accepted_companies", []), "accepted companies")
                removed = _key_set(mark.get("remove_keys", []), "hidden removed keys")
                if mark["status"] == "failed_zero" and (keys or removed or mark.get("accepted_companies")):
                    raise ValueError("a defined zero-reward failure cannot change the graph")


def _metadata(menu):
    return [{key: value for key, value in doc.items() if key in (
        "document_id", "title", "snippet", "url", "group", "rank", "features", "charges", "mentions", "embedding",
    )} for doc in menu]


def _features(doc, journal):
    values = list(doc["features"])
    aux = journal.data["auxiliary"]
    if "mentions" in doc:
        mentions = set(doc["mentions"])
        values[7] = len(mentions - set(aux["companies"])) / len(mentions) if mentions else 0
    if "embedding" in doc:
        history = journal.data["history"].get(journal.current["metadata"]["origin"], [])
        values[6] = float(1 - np.clip(np.asarray(history) @ doc["embedding"], 0, 1).max()) if history else 1
    return values


def _baseline_choice(journal, menu, features, rng_seed, historical):
    if journal.policy == "legacy":
        for doc, x in sorted(zip(menu, features), key=lambda row: row[0]["rank"]):
            for action in ("full_text", "snippet", "both"):
                cost = doc["charges"].get(action)
                if cost and cost <= journal.remaining:
                    return {"document_id": doc["document_id"], "selected_action": action,
                            "pre_action_features": x, "reserved_cost": cost, "estimated_cost": cost}
        return None
    aux = journal.data["auxiliary"]
    plan = aux.setdefault("historical_plan", [])
    if plan:
        return plan.pop(0)
    count = aux.get("historical_decisions", 0)
    price = aux.get("historical_queue", 0)
    warm = count < historical["warmup_candidates"]
    limit = historical["snippet_batch_size"]
    if warm:
        size = min(limit, historical["warmup_candidates"] - count)
        menu, features = menu[:size], features[:size]
    scored = []
    choices, choice_details = {}, {}
    for index, (doc, x) in enumerate(zip(menu, features)):
        costs = {action: cost for action, cost in doc["charges"].items() if cost <= journal.remaining}
        action, details = choose_action(journal.model, x, estimated_costs=costs, virtual_price=price,
                                        cost_reference=journal.spec["cost_reference_tokens"], warmup=warm,
                                        priors=historical.get("initial_action_prior"),
                                        rng=np.random.default_rng(rng_seed + count + index))
        cost = costs.get(action, 0)
        choices[index], choice_details[index] = action, (details, costs)
        scored.append({"document_id": doc["document_id"], "selected_action": action,
                       "pre_action_features": x, "reserved_cost": cost, "estimated_cost": cost,
                       "selected_score": details["scores"][action], "historical_virtual_price": price,
                       "scores": details["scores"], "probabilities": details["probabilities"]})
    if warm:
        indices = _affordable_action_indices(range(len(menu)), choices, choice_details, journal.remaining)
    else:
        leader = max(range(len(menu)), key=lambda index: scored[index]["selected_score"])
        if scored[leader]["selected_score"] <= 0:
            indices = list(range(len(menu)))
        elif choices[leader] == "snippet":
            other_max = max((value for row in scored for action, value in row["scores"].items()
                             if action in ("full_text", "both")), default=-math.inf)
            candidates = sorted((i for i in range(len(menu)) if choices[i] == "snippet"
                                 and scored[i]["selected_score"] > 0 and scored[i]["selected_score"] >= other_max),
                                key=lambda i: (-scored[i]["selected_score"], i))
            indices = _affordable_action_indices(candidates, choices, choice_details, journal.remaining, max_count=limit)
        else:
            indices = [leader]
    plan.extend(scored[i] for i in indices)
    return plan.pop(0) if plan else None


def _resolve(journal, hidden):
    pending = journal.pending
    arrival = journal.current
    aux = journal.data["auxiliary"]
    origin = arrival["metadata"]["origin"]
    before = set(aux["graph"].get(origin, []))
    previous = set(arrival["metadata"].get("eligible_tracker", before))
    mark = hidden[pending["document_id"]][pending["selected_action"]]
    after = (before - set(mark.get("remove_keys", []))) | set(mark["keys"])
    gained = after - previous
    aux["graph"][origin] = sorted(after)
    aux["companies"] = sorted(set(aux["companies"]) | set(mark.get("accepted_companies", [])))
    arrival["metadata"]["eligible_tracker"] = sorted(previous | after)
    charge = pending["reserved_cost"]
    if journal.policy == "adaptive_linucb":
        _historical_price(journal, charge)
    status = mark["status"] if mark["status"] == "failed_zero" else ("completed_positive" if gained else "completed_zero")
    detail = {"graph_version_before": digest(sorted(before)), "graph_version_after": digest(sorted(after))}
    if journal.spec["structural"]:
        detail.update(eligible_tracker_before=sorted(previous), eligible_keys_before=sorted(before),
                      eligible_keys_after=sorted(after), eligibility_added=sorted(after - before),
                      eligibility_removed=sorted(before - after), credited_keys=sorted(gained),
                      directly_attributed_keys=mark["keys"], origin=origin,
                      alias_revision=mark.get("alias_revision"), validation_revision=mark.get("validation_revision"))
    journal.settle(charge, status, new_edges=len(gained), detail=detail, embedding=pending.get("embedding"))


def _historical_price(journal, charge):
    aux = journal.data["auxiliary"]
    aux["historical_decisions"] = aux.get("historical_decisions", 0) + 1
    aux["historical_queue"] = max(0, aux.get("historical_queue", 0) +
                                  (charge - aux["historical_target"]) / journal.spec["cost_reference_tokens"])


def run_theory(args, *, interrupted=lambda: False):
    from .benchmark import git_provenance, run_lock
    from .benchmark_report import read_json, write_csv

    if any(getattr(args, field, None) is not None for field in ("budget", "extend_budget", "extend_minutes", "warmup", "batch_size", "acknowledge_censored")) or getattr(args, "reset_prompt_cache", False):
        raise ValueError("theory-replay keeps manifest budgets and fixed algorithm settings. Use its YAML for policy settings.")
    archive = load_manifest(args.dataset)
    config = load_config(args.config)
    selection = config.get("expansion", {}).get("selection", {}).copy()
    if "allowed_actions" in selection and set(selection["allowed_actions"]) != set(archive["allowed_actions"]):
        raise ValueError("theory config and manifest must have identical allowed_actions")
    selection["allowed_actions"] = archive["allowed_actions"]
    if (bound := getattr(args, "parameter_norm_bound", None)) is not None:
        selection["confidence"] = {**selection.get("confidence", {}), "parameter_norm_bound": bound}
    spec = settings(selection, horizon=archive["horizon"], deterministic=True)
    seed = args.seed if args.seed is not None else 42
    if seed < 0 or args.policy not in THEORY_POLICIES:
        raise ValueError("theory-replay requires a nonnegative seed and a supported policy")
    order = getattr(args, "replay_order", "chronological")
    arrivals = list(archive["arrivals"])
    if order == "shuffled":
        Random(seed).shuffle(arrivals)
    elif order != "chronological":
        raise ValueError("replay_order must be chronological or shuffled")
    historical = (config.get("benchmark") or {}).get("replay_adaptive") or {}
    historical = {"warmup_candidates": 200, "target_tokens_per_candidate": 1000,
                  "snippet_batch_size": 10, "linucb_alpha": .5, **historical}
    if (type(historical["warmup_candidates"]) is not int or historical["warmup_candidates"] < 0
            or type(historical["snippet_batch_size"]) is not int or not 1 <= historical["snippet_batch_size"] <= 10):
        raise ValueError("invalid fixed-charge Adaptive warm-up or snippet batch limit")
    historical["linucb_alpha"] = positive(historical["linucb_alpha"], "replay_adaptive.linucb_alpha", zero=True)
    historical["target_tokens_per_candidate"] = positive(historical["target_tokens_per_candidate"], "replay_adaptive.target_tokens_per_candidate")
    fingerprint = digest([archive["manifest_sha256"], order, seed, spec, historical, git_provenance()])
    run_dir = args.workspace / THEORY / f"seed-{seed}-{order}-{args.policy}"
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        run_dir.mkdir()
    elif not (run_dir / "experiment.json").is_file():
        raise ValueError("no matching theory replay to resume")
    manifest = {"mode": THEORY, "policy": args.policy, "random_seed": seed, "replay_order": order,
                "dataset_sha256": archive["manifest_sha256"], "comparison_sha256": fingerprint,
                "charge_kind": archive["charge_kind"], "known_charge_budget": archive["budget"],
                "controller": spec, "historical_adapter": historical if args.policy == "adaptive_linucb" else None}
    with run_lock(run_dir):
        path = run_dir / "experiment.json"
        if path.exists():
            saved = read_json(path)
            if {k: v for k, v in saved.items() if k != "run_id"} != manifest:
                raise ValueError("theory replay configuration, data, or code changed on resume")
            manifest = saved
        else:
            manifest["run_id"] = uuid4().hex
            atomic_write_json(path, manifest)
        session_path = run_dir / "session.json"
        previous = read_json(session_path) if session_path.exists() else {}
        started = time.monotonic()
        session_minutes = getattr(args, "session_minutes", 0)
        stop = None

        def should_stop():
            nonlocal stop
            if interrupted():
                stop = "paused"
            elif session_minutes and time.monotonic() - started >= session_minutes * 60:
                stop = "time_limit"
            return bool(stop)

        with closing(state.connect(run_dir / "state.db")) as db:
            journal = AlignedJournal(db, spec, archive["budget"], policy=args.policy)
            if not journal.data["auxiliary"]:
                journal.data["auxiliary"] = {"graph": archive["initial_graph"],
                                             "companies": archive.get("initial_companies", []),
                                             "historical_target": historical["target_tokens_per_candidate"]}
                if args.policy == "adaptive_linucb":
                    journal.model.alpha = historical["linucb_alpha"]
                journal.save("initial_graph", graph_sha256=digest(archive["initial_graph"]))
            upper_batch_charge = max(sum(max(doc["charges"].values()) for doc in arrival["candidates"])
                                     for arrival in arrivals)
            for arrival in arrivals:
                if should_stop():
                    break
                arrival_id = arrival["arrival_id"]
                if not journal.open(arrival_id, _metadata(arrival["candidates"]), metadata={"origin": arrival["origin"]},
                                    safe_prefix=journal.remaining >= upper_batch_charge):
                    continue
                hidden = {doc["document_id"]: doc["outcomes"] for doc in arrival["candidates"]}
                while journal.current:
                    if should_stop():
                        break
                    if journal.pending:
                        _resolve(journal, hidden)
                        continue
                    menu = [doc for doc in journal.current["menu"] if doc["document_id"] not in journal.current["consumed"]]
                    if not menu:
                        journal.close("empty_arrival" if not arrival["candidates"] else "menu_consumed")
                        continue
                    if args.policy == "sequential_aligned_linucb":
                        menu = menu[:1]
                    features = [_features(doc, journal) for doc in menu]
                    trace = None
                    if args.policy in ("legacy", "adaptive_linucb"):
                        best = _baseline_choice(journal, menu, features, seed, historical)
                    else:
                        best, trace = journal.choose([doc["document_id"] for doc in menu], features,
                                                     [doc["charges"] for doc in menu])
                    if best and best["selected_action"] == "skip":
                        _historical_price(journal, 0)
                        journal.skip(best["document_id"], "historical_skip")
                    elif best is None and args.policy == "sequential_aligned_linucb":
                        journal.skip(menu[0]["document_id"], "no_positive_affordable_pair")
                    elif best is None:
                        journal.close("no_positive_affordable_pair", trace=trace)
                    else:
                        chosen = next(doc for doc in menu if doc["document_id"] == best["document_id"])
                        journal.select(best, trace=trace, evidence={"embedding": chosen.get("embedding")})
                if journal.current:
                    break
        if not previous or previous.get("stop_reason") != "horizon_complete":
            atomic_write_json(session_path, {"stop_reason": stop or "horizon_complete",
                                            "elapsed_seconds": previous.get("elapsed_seconds", 0) + time.monotonic() - started})
        report = collect_theory(run_dir, manifest)
        atomic_write_json(run_dir / "report.json", report)
        write_csv(run_dir / "report.csv", [report])
        return report


def collect_theory(run_dir, manifest):
    session_path = run_dir / "session.json"
    session = json.loads(session_path.read_text(encoding="utf-8")) if session_path.exists() else {}
    data = {}
    database = run_dir / "state.db"
    if database.exists():
        with closing(state.connect(database)) as db:
            data = state.run_value(db, CHECKPOINT, {})
    closed = list(data.get("closed", {}).values())
    budget = manifest["known_charge_budget"]
    charge = data.get("charged", 0)
    gain = data.get("reward", 0.0)
    complete = len(closed) == manifest["controller"]["horizon"]
    return {**manifest, "stop_reason": "horizon_complete" if complete else session.get("stop_reason") or "paused",
            "complete": complete, "elapsed_seconds": session.get("elapsed_seconds", 0),
            "closed_arrivals": len(closed), "actual_input_tokens": None, "known_charged_cost": charge,
            "remaining_known_charge": budget - charge, "cumulative_operational_reward": gain,
            "reward_per_known_charge": gain / charge if charge else None,
            "paid_observations": data.get("model", {}).get("counts", {}), "confidence_width_sum": data.get("width", 0),
            "transaction_outcomes": data.get("outcomes", {}), "candidate_decisions": data.get("decisions", 0),
            "batch_spend_variance": pvariance([row["cumulative_batch_charge"] for row in closed]) if closed else None,
            "eligible_keys": sum(map(len, data.get("auxiliary", {}).get("graph", {}).values())), "error": None,
            "interpretation": "fixed known charges and policy-invariant menus. Feedback uses sealed outcome marks."}
