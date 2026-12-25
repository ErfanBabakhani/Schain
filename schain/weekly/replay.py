"""Experiments on the made-up world: which temporal rule, and which relations to search again.

Truth is asked every four weeks. The main score is a plain "holds today or not", which every
rule can answer; how often SChain is not sure is reported next to it, not hidden in it.
"""
from __future__ import annotations

import json
import random
import statistics
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Optional

from ..kg.temporal import UNDATED_END_DAYS
from ..names import normalization_key
from .research import importance, oldest_first, rank_relations
from .rules import HOLDS, RULES, Claim, schain_state, visible
from .synthetic import Relation, World, make_world

STEP = 4        # weeks between two questions
UNSURE = ("contested", "uncertain")


def _days(world: World, step: int = STEP) -> list[date]:
    return [world.first_day + timedelta(weeks=week) for week in range(step, world.weeks + 1, step)]


def _ratio(part: float, whole: float) -> Optional[float]:
    return part / whole if whole else None


def _macro_f1(tp: float, fp: float, fn: float, tn: float) -> Optional[float]:
    holds, stopped = _ratio(2 * tp, 2 * tp + fp + fn), _ratio(2 * tn, 2 * tn + fp + fn)
    return None if holds is None or stopped is None else (holds + stopped) / 2


def score(relations: list[Relation], days: list[date],
          answers: dict[str, list[bool]], known_from: dict[str, date],
          invented: int = 0, weights: Optional[dict[str, float]] = None) -> dict[str, Any]:
    """``answers[key][i]`` says whether the relation holds on ``days[i]``.

    A relation counts from the first day on which any report about it was out, the same
    day for every rule. ``ending_recall`` asks only whether the relation is no longer shown
    as running after its end. A rule that forgets everything scores well there and badly in
    ``false_ending_rate``, so the two belong together. ``weights`` adds the same score with
    each relation counted by its weight.
    """
    tp = fn = tn = 0
    heavy: dict[tuple[bool, bool], float] = {}
    fp = invented       # weeks in which a relation that does not exist was shown as running
    endings = found = 0
    delays: list[int] = []
    for relation in relations:
        known = known_from.get(relation.key)
        asked = [(day, answers[relation.key][i], relation.holds(day))
                 for i, day in enumerate(days) if known and day >= known]
        for _, says, true in asked:
            tp += says and true
            fp += says and not true
            fn += true and not says
            tn += not says and not true
            if weights:
                heavy[says, true] = heavy.get((says, true), 0.0) + weights[relation.key]
        for start, end in relation.spells:
            if end is None or known is None or end < known:
                continue
            restart = min((s for s, _ in relation.spells if s > end), default=date.max)
            window = [(day, says) for day, says, _ in asked if end <= day < restart]
            if not window:
                continue
            endings += 1
            closed = next((day for day, says in window if not says), None)
            if closed:
                found += 1
                delays.append((closed - end).days)
    return {
        "questions": tp + fp + fn + tn,
        "accuracy": _ratio(tp + tn, tp + fp + fn + tn),
        "macro_f1": _macro_f1(tp, fp, fn, tn),
        **({"macro_f1_by_importance": _macro_f1(*(heavy.get(cell, 0.0) for cell in (
            (True, True), (True, False), (False, True), (False, False))))} if weights else {}),
        "endings": endings,
        "ending_recall": _ratio(found, endings),
        # Running relations that the rule calls not running.
        "false_ending_rate": _ratio(fn, tp + fn),
        "median_delay_days": statistics.median(delays) if delays else None,
    }


def _known_from(relations: list[Relation]) -> dict[str, date]:
    return {r.key: date.fromisoformat(min(c["published_at"] for c in r.claims))
            for r in relations if r.claims}


# Our own rule read in other ways: name -> (days for an undated planned end, states that hold).
VARIANTS = {
    "SChain": (UNDATED_END_DAYS, {state for state, holds in HOLDS.items() if holds}),
    "SChain, 30 days": (30, {state for state, holds in HOLDS.items() if holds}),
    "SChain, 180 days": (180, {state for state, holds in HOLDS.items() if holds}),
    "SChain, undated plans stay": (None, {state for state, holds in HOLDS.items() if holds}),
    "SChain, contested left out": (UNDATED_END_DAYS, {"active", "ending"}),
}


def compare_rules(world: World = World(), seeds: range = range(5), *, step: int = STEP) -> dict[str, Any]:
    """Experiment 1: every rule reads the same claims."""
    others = {name: rule for name, rule in RULES.items() if name != "SChain"}
    runs: dict[str, list[dict[str, Any]]] = {name: [] for name in (*others, *VARIANTS)}
    for seed in seeds:
        relations, days = make_world(world, seed), _days(world, step)
        known = _known_from(relations)
        for name, rule in others.items():
            runs[name].append(score(relations, days, {
                r.key: [rule(r.claims, day) for day in days] for r in relations}, known))
        by_limit = {limit: {r.key: [schain_state(r.claims, day, limit) for day in days] for r in relations}
                    for limit in {limit for limit, _ in VARIANTS.values()}}
        for name, (limit, holds) in VARIANTS.items():
            states = by_limit[limit]
            runs[name].append({
                **score(relations, days, {key: [s["supply_state"] in holds for s in row]
                                          for key, row in states.items()}, known),
                **_unsure(relations, days, states, known), **_end_dates(relations, days, states)})
    return {"world": vars(world), "seeds": len(seeds), "rules": _summary(runs), "runs": runs}


def _unsure(relations, days, states, known) -> dict[str, Any]:
    asked = [(states[r.key][i]["supply_state"], r.holds(day)) for r in relations
             for i, day in enumerate(days) if r.key in known and day >= known[r.key]]
    sure = [(state, true) for state, true in asked if state not in UNSURE]
    return {"unsure_share": _ratio(len(asked) - len(sure), len(asked)),
            "accuracy_when_sure": _ratio(sum(HOLDS[state] == true for state, true in sure), len(sure)),
            "ending_named": _named(relations, days, states, known)}


def _named(relations, days, states, known) -> Optional[float]:
    """Share of the endings after which the rule says "ended", not merely "not sure"."""
    endings = named = 0
    for relation in relations:
        for _, end in relation.spells:
            if end is None or relation.key not in known or end < known[relation.key]:
                continue
            restart = min((s for s, _ in relation.spells if s > end), default=date.max)
            after = [states[relation.key][i]["supply_state"] for i, day in enumerate(days)
                     if end <= day < restart]
            endings += bool(after)
            named += "ended" in after
    return _ratio(named, endings)


def _end_dates(relations, days, states) -> dict[str, Any]:
    errors = []
    for relation in relations:
        last = states[relation.key][-1]
        true = relation.last_end(days[-1])
        if last["supply_state"] == "ended" and last["end_date"] and true and not relation.holds(days[-1]):
            if len(str(last["end_date"])) == 10:
                errors.append(abs((date.fromisoformat(last["end_date"]) - true).days))
    return {"median_end_date_error_days": statistics.median(errors) if errors else None}


def _summary(runs: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Mean over the worlds, with the lowest and highest value."""
    result = {}
    for name, rows in runs.items():
        result[name] = {}
        for field in rows[0]:
            values = [row[field] for row in rows if row[field] is not None]
            result[name][field] = {
                "mean": statistics.fmean(values), "low": min(values), "high": max(values),
            } if values else None
    return result


def differences(runs: dict[str, list[dict[str, Any]]], ours: str, field: str) -> dict[str, Any]:
    """Ours minus each other method, world by world, with a 95% interval of the mean."""
    result = {}
    for name, rows in runs.items():
        gaps = [mine[field] - row[field] for mine, row in zip(runs[ours], rows)
                if None not in (mine[field], row[field])]
        if name == ours or len(gaps) < 2:
            continue
        half = 1.96 * statistics.stdev(gaps) / len(gaps) ** 0.5
        mean = statistics.fmean(gaps)
        result[name] = {"mean": mean, "low": mean - half, "high": mean + half}
    return result


def compare_search(
    world: World = World(), seeds: range = range(5), *, budget: int = 5,
    seen: float = 0.35, search_recall: float = 0.8,
) -> dict[str, Any]:
    """Experiment 2: the same rule with an oldest-first, priority, random or no search.

    Without a search a report reaches the system in its week with probability ``seen``. A
    search of a relation finds each earlier report about it with ``search_recall``. The
    three ways to choose have the same number of relations per week.
    """
    policies = {"oldest first": _oldest, "priority search": _by_priority, "random search": _random,
                "no search": None}
    runs: dict[str, list[dict[str, Any]]] = {name: [] for name in policies}
    for seed in seeds:
        relations, days = make_world(world, seed), _days(world)
        known = _known_from(relations)
        for name, choose in policies.items():
            answers = _search_weekly(world, relations, days, seed, choose, budget, seen, search_recall)
            runs[name].append(score(relations, days, answers, known, weights=importance([
                {"edge_key": r.key, "subject_id": r.supplier, "object_id": r.customer}
                for r in relations], ["company 0"])))
    return {"world": vars(world), "seeds": len(seeds), "relations_searched_per_week": budget,
            "report_seen_without_search": seen, "search_recall": search_recall,
            "policies": _summary(runs), "runs": runs}


def _by_priority(states, checked, day, budget, rng) -> list[str]:
    return [row["edge_key"] for row in rank_relations(states, day, checked=checked)[:budget]]


def _oldest(states, checked, day, budget, rng) -> list[str]:
    return [row["edge_key"] for row in oldest_first(states, day, checked=checked)[:budget]]


def _random(states, checked, day, budget, rng) -> list[str]:
    keys = sorted(row["edge_key"] for row in rank_relations(states, day, checked={}))
    return rng.sample(keys, min(budget, len(keys)))


def _search_weekly(
    world: World, relations: list[Relation], days: list[date], seed: int,
    choose: Optional[Callable], budget: int, seen: float, recall: float,
) -> dict[str, list[bool]]:
    # Whether a report is met without a search is the same for all three policies.
    luck = random.Random(f"seen:{seed}")
    met = {claim["doc_id"]: luck.random() < seen for r in relations for claim in r.claims}
    rng = random.Random(f"search:{seed}")
    by_key = {r.key: r for r in relations}
    inbox: dict[str, dict[str, Claim]] = {r.key: {} for r in relations}
    checked: dict[str, date] = {}
    answers: dict[str, list[bool]] = {r.key: [] for r in relations}
    current: dict[str, dict[str, Any]] = {}
    for week in range(1, world.weeks + 1):
        day = world.first_day + timedelta(weeks=week)
        for relation in relations:
            for claim in visible(relation.claims, day):
                if met[claim["doc_id"]]:
                    inbox[relation.key][claim["doc_id"]] = claim
        if choose is None and day not in days:
            continue
        for key, claims in inbox.items():
            if claims:
                current[key] = _row(by_key[key], schain_state(list(claims.values()), day), claims)
        if choose:
            for key in choose(list(current.values()), checked, day, budget, rng):
                checked[key] = day
                for claim in visible(by_key[key].claims, day):
                    if rng.random() < recall:
                        inbox[key][claim["doc_id"]] = claim
                current[key] = _row(by_key[key], schain_state(list(inbox[key].values()), day), inbox[key])
        if day in days:
            for key in answers:
                answers[key].append(key in current and HOLDS[current[key]["supply_state"]])
    return answers


def _row(relation: Relation, state: dict[str, Any], claims: dict[str, Claim]) -> dict[str, Any]:
    return {**state, "edge_key": relation.key, "subject_id": relation.supplier,
            "object_id": relation.customer, "document_count": len(claims)}


def score_weeks(truth_file: Path, weeks: Path) -> dict[str, Any]:
    """Score the week folders of ``update`` on the texts of ``synthetic.write_texts``.

    A relation counts from the week in which its first report was handed in, whether the
    graph shows it or not, and a relation that is not in the truth counts as wrong in every
    week that shows it running. ``when_found`` leaves both out: it judges the time rules
    alone, and is better for a run that finds less.
    """
    folders = sorted(path for path in weeks.iterdir() if (path / "relations.json").exists())
    days = [date.fromisoformat(folder.name) for folder in folders]
    graphs = []
    for folder in folders:
        rows = json.loads((folder / "relations.json").read_text(encoding="utf-8")).values()
        graphs.append({(normalization_key(row["supplier"]), normalization_key(row["customer"])):
                       row["supply_state"] for row in rows})
    relations, known, reported, answers, states = [], {}, {}, {}, []
    real: set[tuple[str, str]] = set()
    for number, item in enumerate(json.loads(truth_file.read_text(encoding="utf-8"))["relations"]):
        relation = Relation(str(number), item["supplier_names"][0], item["customer"], [
            (date.fromisoformat(start), date.fromisoformat(end) if end else None)
            for start, end in item["periods"]])
        keys = [(normalization_key(name), normalization_key(item["customer"]))
                for name in item["supplier_names"]]
        real.update(keys)
        # After a change of name the relation may stand under either one.
        seen = [next((graph[key] for key in reversed(keys) if key in graph), None) for graph in graphs]
        relations.append(relation)
        answers[relation.key] = [HOLDS.get(state, False) for state in seen]
        first = next((day for day, state in zip(days, seen) if state), None)
        if first:
            known[relation.key] = first
        out = item.get("first_reported") or min(item["periods"], default=[None])[0]
        if out and (week := next((day for day in days if day.isoformat() >= out), None)):
            reported[relation.key] = week
        if first:
            states += [state for state in seen if state]
    shown = [{pair for pair, state in graph.items() if HOLDS.get(state, False)} - real for graph in graphs]
    return {**score(relations, days, answers, reported, invented=sum(map(len, shown))),
            "when_found": score(relations, days, answers, known), "relations": len(relations),
            "relations_invented": len(set().union(*shown)),
            "relations_never_found": len(relations) - len(known),
            "unsure_share": _ratio(sum(state in UNSURE for state in states), len(states))}
