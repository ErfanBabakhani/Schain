"""Offline certificates and selected-path diagnostics for sealed reference menus."""

from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
import json
import math
from random import Random
import sqlite3
from statistics import mean, pvariance

from .benchmark_theory import DEDUP, SCHEMA
from .expansion.adaptive import ACTIONS, normalize_reward


def reference_keys(archive, reference=None):
    if reference is None and not archive.get("outcomes_as_reference"):
        return None
    signatures = {}
    if reference is not None and reference.get("dataset_sha256") != archive["manifest_sha256"]:
        raise ValueError("reference marks do not identify this frozen manifest")
    provided = reference.get("signatures", {}) if reference else None
    for batch in archive["arrivals"]:
        arrival, origin = batch["arrival_id"], batch["origin"]
        for doc in batch["candidates"]:
            key = arrival, doc["document_id"]
            for action in doc["charges"]:
                marks = (provided.get(arrival, {}).get(doc["document_id"], {}).get(action) if provided is not None
                         else doc["outcomes"][action]["keys"])
                if marks is None:
                    return None
                if not isinstance(marks, list) or not all(isinstance(mark, str) for mark in marks):
                    raise ValueError("reference signatures must list evidence-key strings")
                signatures[(*key, action)] = {(origin, mark) for mark in marks}
    return signatures


def structural(archive, signatures):
    initial = {(origin, key) for origin, keys in archive["initial_graph"].items() for key in keys}
    groups = defaultdict(list)
    for arrival in archive["arrivals"]:
        aid = arrival["arrival_id"]
        for doc in arrival["candidates"]:
            group = aid, doc["group"]
            for action in doc["charges"]:
                pair = aid, doc["document_id"], action
                groups[group].append((pair, signatures[pair] - initial))
    memberships = Counter(key for pairs in groups.values() for key in set().union(*(s for _, s in pairs)))
    degree_bound = sum(degree - 1 for degree in memberships.values()) / 5
    private_bound = repeat_group_bound = 0
    repeat_only, by_pair = set(), []
    for pairs in groups.values():
        deficits, repeat_lengths = [], []
        for pair, keys in pairs:
            private = sum(memberships[key] == 1 for key in keys)
            deficits.append(normalize_reward(len(keys)) - normalize_reward(private))
            remaining = set().union(*(s for other, s in pairs if other[1] != pair[1])) - keys
            repeat_only.update(remaining)
            repeat_lengths.append(len(remaining) / 5)
            by_pair.append({"pair": pair, "possible_repeat_keys": sorted(remaining)})
        private_bound += max(deficits)
        repeat_group_bound += min(len({pair[1] for pair, _ in pairs}) - 1, max(repeat_lengths))
    charges = [cost for batch in archive["arrivals"] for doc in batch["candidates"] for cost in doc["charges"].values()]
    max_purchases = archive["budget"] // min(charges) if charges else 0
    return {"overlap_degree_bound": degree_bound, "overlap_private_bound": private_bound,
            "theorem_1_overlap_bound": min(degree_bound, private_bound),
            "distinct_potential_repeat_keys": len(repeat_only), "repeat_only_by_first_purchase": by_pair,
            "theorem_1_repeat_bound": min(max_purchases, len(repeat_only) / 5, repeat_group_bound),
            "semantics": "complete fixed reference signatures. Graph envelope across feasible histories is not certified."}


def selected_graph_discrepancies(archive, signatures, events):
    reference = {(origin, key) for origin, keys in archive["initial_graph"].items() for key in keys}
    details = []
    for kind, row in events:
        if kind != "transaction_settled":
            continue
        pair = row["arrival_id"], row["document_id"], row["selected_action"]
        mark = signatures.get(pair)
        required = {"origin", "credited_keys", "directly_attributed_keys", "eligible_tracker_before"}
        if mark is None or not required <= row.keys():
            details.append({"pair": pair, "discrepancy": None})
            if mark is not None:
                reference |= mark
            continue
        origin = row["origin"]
        actual = {(origin, key) for key in row["credited_keys"]}
        direct = {(origin, key) for key in row["directly_attributed_keys"]}
        tracker = {(origin, key) for key in row["eligible_tracker_before"]}
        components = [len(actual ^ (direct - tracker)), len(direct ^ mark), len(mark & (tracker ^ reference))]
        details.append({"pair": pair, "components": components, "discrepancy": sum(components),
                        "alias_revision": row.get("alias_revision"), "validation_revision": row.get("validation_revision")})
        reference |= mark
    return details


def revision_exposure(archive, signatures, events):
    """Potential later slots touched by observed eligible-key changes. Not a coupling certificate."""
    order = {row["arrival_id"]: index for index, row in enumerate(archive["arrivals"])}
    opened = [row["arrival_id"] for kind, row in events if kind == "arrival_opened"]
    if opened:
        order = {aid: index for index, aid in enumerate(opened)}
    result = []
    for kind, row in events:
        if kind != "transaction_settled" or not row.get("eligibility_removed") or row["arrival_id"] not in order:
            continue
        removed = {(row["origin"], key) for key in row["eligibility_removed"]}
        time = order[row["arrival_id"]]
        affected = sorted({(aid, doc) for (aid, doc, _), keys in signatures.items()
                           if aid in order and order[aid] > time and keys & removed})
        lifetime = max((order[aid] - time for aid, _ in affected), default=0)
        result.append({"arrival_id": row["arrival_id"], "decision_id": row["decision_id"],
                       "removed_keys": sorted(removed), "potential_later_slots": affected,
                       "observed_horizon_exposure": lifetime})
    return result


def _surplus(groups, price):
    winners = [max(group + [(0, 0)], key=lambda line: (line[0] - price * line[1], -line[1])) for group in groups]
    return sum(max(0, reward - price * cost) for reward, cost in winners), sum(cost for _, cost in winners)


def menu_curves(archive, signatures, reference_tokens):
    initial = {(origin, key) for origin, keys in archive["initial_graph"].items() for key in keys}
    menus, min_cost = {}, math.inf
    for batch in archive["arrivals"]:
        aid = batch["arrival_id"]
        groups = defaultdict(list)
        for doc in batch["candidates"]:
            for action, cost in doc["charges"].items():
                reward = normalize_reward(len(signatures[aid, doc["document_id"], action] - initial))
                cost /= reference_tokens
                min_cost = min(min_cost, cost)
                groups[doc["group"]].append((reward, cost))
        menus[aid] = list(groups.values())
    price_cap = 1 / min_cost
    breaks = {0, price_cap}
    for groups in menus.values():
        for group in groups:
            lines = [(0, 0), *group]
            for i, (reward, cost) in enumerate(lines):
                for other_reward, other_cost in lines[:i]:
                    if cost != other_cost:
                        p = (reward - other_reward) / (cost - other_cost)
                        if 0 < p < price_cap:
                            breaks.add(p)
    return menus, sorted(breaks), price_cap


def allocation(archive, signatures, *, reference_tokens, order, events=(), law=None):
    menus, breaks, price_cap = menu_curves(archive, signatures, reference_tokens)
    count = len(menus)
    segments, integral = [], 0.0
    for lo, hi in zip(breaks, breaks[1:]):
        slopes = {name: _surplus(groups, (lo + hi) / 2)[1] for name, groups in menus.items()}
        variance = pvariance(slopes.values())
        integral += math.sqrt(variance) * (hi - lo)
        segments.append({"price_from": lo, "price_to": hi, "slope_variance": variance, "slopes": slopes})
    coefficient = (sum(math.sqrt((count - r) / (r * (count - 1))) for r in range(1, count + 1)) / 2
                   if count > 1 else 0)
    rows, seen = [], set()

    def expectation(weights, values):
        if not isinstance(weights, dict) or set(weights) - menus.keys() or any(v < 0 for v in weights.values()) or not math.isclose(sum(weights.values()), 1):
            raise ValueError("menu law probabilities must be nonnegative and sum to one on the marked archive")
        return sum(weight * values[key] for key, weight in weights.items())

    marginal = law.get("stage_marginals", []) if law and order == "chronological" else []
    if marginal and len(marginal) != count:
        raise ValueError("a supplied stage-marginal law must cover the whole horizon")

    def pooled_surplus(values):
        return mean(expectation(weights, values) for weights in marginal) if marginal else mean(values.values())

    for kind, row in events:
        if kind != "arrival_closed":
            continue
        price = min(row["opening_price"], price_cap)
        values = {key: _surplus(groups, price)[0] for key, groups in menus.items()}
        pooled = pooled_surplus(values)
        stage = str(len(seen) + 1)
        cond = None
        if order == "shuffled":
            cond = mean(values[key] for key in menus if key not in seen)
        elif law and stage in law.get("conditional_on_observed_history", {}):
            cond = expectation(law["conditional_on_observed_history"][stage], values)
        discrepancy = pooled - cond if cond is not None else None
        seen.add(row["arrival_id"])
        rows.append({"arrival_id": row["arrival_id"], "opening_price": row["opening_price"],
                     "actual_batch_spend": row["cumulative_batch_charge"], "nominal_batch_spend": row["nominal_batch_target"],
                     "safe_prefix": row["safe_prefix"], "pooled_surplus": pooled, "conditional_surplus": cond,
                     "signed_discrepancy": discrepancy,
                     "positive_deficit": max(0, discrepancy) if discrepancy is not None else None})
    imbalance = None
    if order == "shuffled":
        imbalance = [0.0] * count
    elif marginal:
        imbalance = []
        for t in range(1, count + 1):
            bounds = []
            for segment in segments:
                slopes = segment["slopes"]
                expected = [expectation(weights, slopes) for weights in marginal]
                bounds.append(abs(t * mean(expected) - sum(expected[:t])))
            imbalance.append(max(bounds, default=0))
    predictability = None
    if marginal and law.get("conditional_forecasts") is not None:
        predictability = []
        for earlier, forecasts in law["conditional_forecasts"].items():
            for later, weights in forecasts.items():
                t, j = int(earlier), int(later)
                if not 1 <= t <= j <= count:
                    raise ValueError("conditional forecasts require 1 <= history stage <= menu stage <= K")
                distances = [abs(expectation(marginal[j - 1], segment["slopes"])
                                 - expectation(weights, segment["slopes"])) for segment in segments]
                predictability.append({"history_stage": t, "menu_stage": j, "rho_estimate": max(distances, default=0)})
    safe = [row for row in rows if row["safe_prefix"]]
    identifiable = bool(rows) and all(row["signed_discrepancy"] is not None for row in safe)
    return {"price_cap": price_cap, "breakpoints": breaks, "slope_segments": segments,
            "pooled_surplus_curve": [{"price": p, "surplus": pooled_surplus({
                key: _surplus(groups, p)[0] for key, groups in menus.items()})}
                                     for p in breaks],
            "integrated_slope_stddev": integral,
            "theorem_2_finite_population_bound": coefficient * integral if order == "shuffled" else None,
            "opening_price_diagnostics": rows, "temporal_slope_imbalance": imbalance,
            "observed_safe_positive_deficit": sum(row["positive_deficit"] for row in safe) if identifiable else None,
            "observed_safe_signed_discrepancy": sum(row["signed_discrepancy"] for row in safe) if identifiable else None,
            "conditional_predictability_estimates": predictability,
            "assumption": "uniform hidden permutation conditional on the exposed prefix" if order == "shuffled"
            else "supplied conditional estimates are model-based. A chronological path does not identify its conditional law."}


def read_events(database):
    if not database:
        return []
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as db:
        return [(kind, json.loads(payload)) for kind, payload in db.execute("SELECT kind,payload FROM aligned_events ORDER BY seq")]


def diagnose(archive, reference=None, *, reference_tokens=1000, order="chronological", database=None,
             structural_enabled=True, allocation_enabled=True):
    signatures = reference_keys(archive, reference)
    if signatures is None:
        return {"structural": None, "allocation": None, "reason": "complete offline reference signatures are unavailable"}
    events = read_events(database)
    return {"dataset_sha256": archive["manifest_sha256"],
            "structural": structural(archive, signatures) if structural_enabled else None,
            "selected_graph_discrepancies": selected_graph_discrepancies(archive, signatures, events) if structural_enabled else None,
            "selected_revision_exposure": revision_exposure(archive, signatures, events) if structural_enabled else None,
            "allocation": allocation(archive, signatures, reference_tokens=reference_tokens, order=order,
                                     events=events, law=reference.get("menu_law") if reference else None)
            if allocation_enabled else None}


def exact_causal_oracle(archive, *, shuffled=False):
    """Tiny deterministic-mark oracle, averaging over future order before its reveal."""
    batches = archive["arrivals"]
    if len(batches) > 8 or sum(len(batch["candidates"]) for batch in batches) > 18:
        raise ValueError("exact oracle is limited to 8 arrivals and 18 opportunities")
    if any(mark.get("remove_keys") for batch in batches for doc in batch["candidates"] for mark in doc["outcomes"].values()):
        raise ValueError("the tiny oracle supports additive graph updates with clipped marginal reward")
    initial = frozenset((origin, key) for origin, keys in archive["initial_graph"].items() for key in keys)

    @lru_cache(maxsize=None)
    def unopened(indices, budget, seen):
        if not indices or not budget:
            return 0
        choices = indices if shuffled else indices[:1]
        return mean(inside(index, tuple(i for i in indices if i != index),
                           tuple(range(len(batches[index]["candidates"]))), budget, seen) for index in choices)

    @lru_cache(maxsize=None)
    def inside(index, unopened_ids, docs, budget, seen):
        best = unopened(unopened_ids, budget, seen)
        for i in docs:
            item = batches[index]["candidates"][i]
            for action, cost in item["charges"].items():
                if cost <= budget:
                    keys = frozenset((batches[index]["origin"], key) for key in item["outcomes"][action]["keys"])
                    best = max(best, min(5, len(keys - seen)) + inside(index, unopened_ids,
                               tuple(j for j in docs if j != i), budget - cost, seen | keys))
        return best

    return unopened(tuple(range(len(batches))), archive["budget"], initial) / 5


def singleton_exact_marginals(archive):
    """Counterexample control granting greedy the true immediate mean, never future credit."""
    budget, total = archive["budget"], 0
    seen = {(origin, key) for origin, keys in archive["initial_graph"].items() for key in keys}
    for batch in archive["arrivals"]:
        menu = list(batch["candidates"])
        while menu:
            options = []
            for i, doc in enumerate(menu):
                for action, cost in doc["charges"].items():
                    if cost <= budget:
                        keys = {(batch["origin"], key) for key in doc["outcomes"][action]["keys"]}
                        options.append((min(5, len(keys - seen)), i, cost, keys))
            if not options:
                break
            reward, i, cost, keys = max(options, key=lambda row: row[0])
            if not reward:
                break
            budget -= cost
            total += reward
            seen |= keys
            menu.pop(i)
    return total / 5


def synthetic_fixture(kind, batches=4, seed=42):
    if batches < 1:
        raise ValueError("synthetic batches must be positive")
    if kind not in ("additive", "overlap", "counterexample", "periodic", "stationary"):
        raise ValueError("unknown synthetic fixture")
    arrivals = []
    rng = Random(seed)
    rich = rng.random() < .5
    for t in range(batches):
        patterns = [(1, 2), (3, 4), (5, 6)]
        if kind == "counterexample":
            patterns = [(1, 2, 4, 5), (1, 2, 3), (4, 5, 6)]
        elif kind == "overlap":
            patterns = [(1, 2), (2, 3), (3, 4)]
        elif (kind == "periodic" and t % 2) or (kind == "stationary" and not rich):
            patterns = []
        menu = []
        for i, keys in enumerate(patterns):
            marks = [f"{t}/{key}" for key in keys]
            menu.append({"document_id": f"item-{i}", "title": f"Synthetic item {i}", "snippet": "supplier evidence",
                         "url": f"https://example.test/{t}/{i}", "group": "repeat-family" if kind == "overlap" and i < 2 else str(i),
                         "rank": i + 1, "features": [1, 0, 0, 0, 0, 0, 0, 0],
                         "charges": dict(zip(ACTIONS, [1000] * 3 if kind == "counterexample" else [1000, 1550, 2100])),
                         "outcomes": {action: {"status": "completed", "keys": marks if kind == "counterexample" else marks[:j + 1]}
                                      for j, action in enumerate(ACTIONS)}})
        arrivals.append({"arrival_id": f"arrival-{t}", "origin": "synthetic-seed", "candidates": menu})
        if rng.random() < .15:
            rich = not rich
    return {"schema_version": SCHEMA, "deduplication": DEDUP, "charge_kind": "synthetic",
            "initial_graph": {"synthetic-seed": []}, "horizon": batches, "budget": 2000 * batches,
            "allowed_actions": list(ACTIONS), "arrivals": arrivals, "outcomes_as_reference": True,
            "generator": {"kind": kind, "seed": seed, "arrival_model": "symmetric Markov, switch .15" if kind == "stationary"
                          else "deterministic synthetic trace"}}
