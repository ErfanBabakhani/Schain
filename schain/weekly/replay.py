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

from ..names import normalization_key
from .research import rank_relations
from .rules import HOLDS, RULES, Claim, schain_state, visible
from .synthetic import Relation, World, make_world

STEP = 4        # weeks between two questions
UNSURE = ("contested", "uncertain")


def _days(world: World) -> list[date]:
    return [world.first_day + timedelta(weeks=week) for week in range(STEP, world.weeks + 1, STEP)]


def _ratio(part: float, whole: float) -> Optional[float]:
    return part / whole if whole else None


def score(relations: list[Relation], days: list[date],
          answers: dict[str, list[bool]], known_from: dict[str, date]) -> dict[str, Any]:
    """``answers[key][i]`` says whether the relation holds on ``days[i]``.

    A relation counts from the first day on which any report about it was out, the same
    day for every rule.
    """
    tp = fp = fn = tn = 0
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
    f_holds, f_not = _ratio(2 * tp, 2 * tp + fp + fn), _ratio(2 * tn, 2 * tn + fp + fn)
    return {
        "questions": tp + fp + fn + tn,
        "accuracy": _ratio(tp + tn, tp + fp + fn + tn),
        "macro_f1": None if f_holds is None or f_not is None else (f_holds + f_not) / 2,
        "endings": endings,
        "ending_recall": _ratio(found, endings),
        # Running relations that the rule calls not running.
        "false_ending_rate": _ratio(fn, tp + fn),
        "median_delay_days": statistics.median(delays) if delays else None,
    }


def _known_from(relations: list[Relation]) -> dict[str, date]:
    return {r.key: date.fromisoformat(min(c["published_at"] for c in r.claims))
            for r in relations if r.claims}


def compare_rules(world: World = World(), seeds: range = range(5)) -> dict[str, Any]:
    """Experiment 1: every rule reads the same claims."""
    runs: dict[str, list[dict[str, Any]]] = {name: [] for name in RULES}
    for seed in seeds:
        relations, days = make_world(world, seed), _days(world)
        known = _known_from(relations)
        for name, rule in RULES.items():
            if name == "SChain":
                continue
            runs[name].append(score(relations, days, {
                r.key: [rule(r.claims, day) for day in days] for r in relations}, known))
        states = {r.key: [schain_state(r.claims, day) for day in days] for r in relations}
        runs["SChain"].append({
            **score(relations, days, {key: [HOLDS[s["supply_state"]] for s in row]
                                      for key, row in states.items()}, known),
            **_unsure(relations, days, states, known), **_end_dates(relations, days, states)})
    return {"world": vars(world), "seeds": len(seeds), "rules": _summary(runs), "runs": runs}


def _unsure(relations, days, states, known) -> dict[str, Any]:
    asked = [(states[r.key][i]["supply_state"], r.holds(day)) for r in relations
             for i, day in enumerate(days) if r.key in known and day >= known[r.key]]
    sure = [(state, true) for state, true in asked if state not in UNSURE]
    return {"unsure_share": _ratio(len(asked) - len(sure), len(asked)),
            "accuracy_when_sure": _ratio(sum(HOLDS[state] == true for state, true in sure), len(sure))}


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
    """Experiment 2: the same rule, with targeted, random or no search for known relations.

    Without a search a report reaches the system in its week with probability ``seen``. A
    search of a relation finds each earlier report about it with ``search_recall``. The
    targeted and the random search have the same number of relations per week.
    """
    policies = {"targeted search": _targeted, "random search": _random, "no search": None}
    runs: dict[str, list[dict[str, Any]]] = {name: [] for name in policies}
    for seed in seeds:
        relations, days = make_world(world, seed), _days(world)
        known = _known_from(relations)
        for name, choose in policies.items():
            answers = _search_weekly(world, relations, days, seed, choose, budget, seen, search_recall)
            runs[name].append(score(relations, days, answers, known))
    return {"world": vars(world), "seeds": len(seeds), "relations_searched_per_week": budget,
            "report_seen_without_search": seen, "search_recall": search_recall,
            "policies": _summary(runs), "runs": runs}


def _targeted(states, checked, day, budget, rng) -> list[str]:
    return [row["edge_key"] for row in rank_relations(states, day, checked=checked)[:budget]]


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

    A relation counts from the first week in which the graph shows it; how many never appear
    is reported as well, because those are lost in reading and not in time.
    """
    folders = sorted(path for path in weeks.iterdir() if (path / "relations.json").exists())
    days = [date.fromisoformat(folder.name) for folder in folders]
    graphs = []
    for folder in folders:
        rows = json.loads((folder / "relations.json").read_text(encoding="utf-8")).values()
        graphs.append({(normalization_key(row["supplier"]), normalization_key(row["customer"])):
                       row["supply_state"] for row in rows})
    relations, known, answers, states = [], {}, {}, []
    for number, item in enumerate(json.loads(truth_file.read_text(encoding="utf-8"))["relations"]):
        relation = Relation(str(number), item["supplier_names"][0], item["customer"], [
            (date.fromisoformat(start), date.fromisoformat(end) if end else None)
            for start, end in item["periods"]])
        keys = [(normalization_key(name), normalization_key(item["customer"]))
                for name in item["supplier_names"]]
        # After a change of name the relation may stand under either one.
        seen = [next((graph[key] for key in reversed(keys) if key in graph), None) for graph in graphs]
        relations.append(relation)
        answers[relation.key] = [HOLDS.get(state, False) for state in seen]
        first = next((day for day, state in zip(days, seen) if state), None)
        if first:
            known[relation.key] = first
            states += [state for state in seen if state]
    return {**score(relations, days, answers, known), "relations": len(relations),
            "relations_never_found": len(relations) - len(known),
            "unsure_share": _ratio(sum(state in UNSURE for state in states), len(states))}
