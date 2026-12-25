"""Which known relations to search for again this week.

Four ranks are averaged with equal weight: how long nobody confirmed the relation, its place
in the network, open doubt, and how few sources it has. The weights are our choice and can be
set from data later. The number of relations per week is fixed, so the cost is known.
"""
from __future__ import annotations

from collections import Counter
from datetime import date
from typing import Any, Iterable, Mapping, Optional

# Ended relations are ranked on their own: a small part of the searches asks for a restart.
SEARCHED_STATES = ("active", "ending", "planned", "contested", "uncertain")
PARTS = ("staleness", "importance", "conflict", "few_sources")


def _date(value: Any) -> Optional[date]:
    return date.fromisoformat(str(value)[:10]) if isinstance(value, (str, date)) and value else None


def _ranks(values: list[float]) -> list[float]:
    """Share of the other relations with a lower value; equal values share a rank."""
    ordered = sorted(values)
    counts = Counter(values)
    below = {value: ordered.index(value) for value in counts}
    others = max(1, len(values) - 1)
    return [(below[value] + (counts[value] - 1) / 2) / others for value in values]


def importance(relations: list[dict[str, Any]], seeds: Iterable[str]) -> dict[str, float]:
    """Chance that a walk from the seeds towards the raw materials uses a relation.

    Each customer passes the walk to its suppliers in equal parts, so the only supplier of
    a direct supplier matters more than one of forty suppliers far away.
    """
    suppliers: dict[str, list[dict[str, Any]]] = {}
    for row in relations:
        suppliers.setdefault(row["object_id"], []).append(row)
    weight = {seed: 1.0 for seed in seeds if seed in suppliers}
    if not weight:      # without a seed: companies that supply nobody
        weight = dict.fromkeys(set(suppliers) - {row["subject_id"] for row in relations}, 1.0)
    result = dict.fromkeys((row["edge_key"] for row in relations), 0.0)
    reached = set(weight)
    while weight:
        following: dict[str, float] = {}
        for customer in sorted(weight):
            rows = suppliers.get(customer, [])
            for row in rows:
                share = weight[customer] / len(rows)
                result[row["edge_key"]] += share
                if row["subject_id"] not in reached:
                    following[row["subject_id"]] = following.get(row["subject_id"], 0.0) + share
        reached.update(following)
        weight = following
    return result


def rank_relations(
    relations: Iterable[dict[str, Any]], day: date, *, seeds: Iterable[str] = (),
    checked: Mapping[str, date] = {}, states: Iterable[str] = SEARCHED_STATES,
) -> list[dict[str, Any]]:
    """The relations worth a search, most urgent first, each with its four ranks.

    ``checked`` holds the day of the last search of a relation. A search that found nothing
    is no confirmation, but it sends the relation back in the queue.
    """
    rows = sorted((row for row in relations if row["supply_state"] in states),
                  key=lambda row: row["edge_key"])
    if not rows:
        return []
    weights = importance(rows, seeds)

    def waiting(row: dict[str, Any]) -> int:
        days = [d for d in (_date(row.get("last_confirmed")), checked.get(row["edge_key"])) if d]
        return (day - max(days)).days if days else 10**6

    parts = {
        "staleness": _ranks([waiting(row) for row in rows]),
        "importance": _ranks([weights[row["edge_key"]] for row in rows]),
        "conflict": _ranks([
            float(row["supply_state"] in ("contested", "uncertain") or bool(row.get("needs_review")))
            for row in rows]),
        "few_sources": _ranks([-float(row.get("document_count") or 0) for row in rows]),
    }
    scored = [{**row, "priority": sum(parts[part][i] for part in PARTS) / len(PARTS),
               "priority_parts": {part: round(parts[part][i], 3) for part in PARTS}}
              for i, row in enumerate(rows)]
    return sorted(scored, key=lambda row: (-row["priority"], row["edge_key"]))


def oldest_first(relations: Iterable[dict[str, Any]], day: date, **options: Any) -> list[dict[str, Any]]:
    """One of the four ranks alone: what nobody has confirmed or looked at for longest."""
    return sorted(rank_relations(relations, day, **options),
                  key=lambda row: -row["priority_parts"]["staleness"])


ORDERS = {"priority": rank_relations, "oldest": oldest_first}


def gaps_first(
    relations: Iterable[dict[str, Any]], day: date, *, seeds: Iterable[str] = (),
    checked: Mapping[str, date] = {}, stale_days: int = 365,
) -> list[dict[str, Any]]:
    """The order for filling the gaps of documents: stale relations, then those with one source."""
    def gap(row: dict[str, Any]) -> int:
        last = _date(row.get("last_confirmed"))
        if last is None or (day - last).days > stale_days:
            return 0
        return 1 if int(row.get("document_count") or 0) <= 1 else 2

    return sorted((row for row in rank_relations(relations, day, seeds=seeds, checked=checked)
                   if gap(row) < 2), key=gap)
