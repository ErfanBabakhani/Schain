"""Ways to decide from dated claims whether a supply relation holds on a day.

All rules get the same claims: the same sentences, dates, readings and scope. What counts as
a contradiction is also the same for all, an ending of the whole relation. They differ only
in what they make of the dates. The results say nothing about Graphiti or ATOM as systems.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Callable, Optional

from ..kg.products import relation_state
from ..kg.temporal import CLOSED, OPEN, UNCERTAIN, UNDATED_END_DAYS
from .graphiti_rule import Edge, apply_temporal_invalidation

Claim = dict[str, Any]


def _day(value: Any) -> Optional[date]:
    return date.fromisoformat(str(value)[:10]) if value else None


def visible(claims: list[Claim], day: date) -> list[Claim]:
    known = [claim for claim in claims if _day(claim["published_at"]) <= day]
    return sorted(known, key=lambda claim: (claim["published_at"], claim["doc_id"]))


def _usable(claims: list[Claim], day: date) -> list[Claim]:
    """For rules without a notion of doubt or of a part: only clear claims on the whole relation."""
    return [claim for claim in visible(claims, day) if claim["supply_status"] != UNCERTAIN
            and not (claim["supply_status"] in CLOSED | {"planned_end"}
                     and claim.get("judged_scope", "relation") != "relation")]


def static(claims: list[Claim], day: date) -> bool:
    """Nothing is ever removed."""
    return any(claim["supply_status"] in OPEN | {"planned_end"} for claim in _usable(claims, day))


def snapshot(weeks: int) -> Callable[[list[Claim], date], bool]:
    """A new graph from the reports of the last weeks, without memory."""
    def rule(claims: list[Claim], day: date) -> bool:
        recent = [c for c in _usable(claims, day) if _day(c["published_at"]) > day - timedelta(weeks=weeks)]
        return latest_wins(recent, day)
    return rule


def latest_wins(claims: list[Claim], day: date) -> bool:
    """The newest report decides."""
    known = _usable(claims, day)
    if not known:
        return False
    last = known[-1]
    if last["supply_status"] == "planned_end":
        return not last.get("event_end") or day <= _day(last["event_end"])
    return last["supply_status"] in OPEN


def _stops(claims: list[Claim]) -> list[Claim]:
    """The claims for a rule that knows only "supplies" and "stopped supplying".

    A planned end without a date is not yet a stop, and a plan is replaced by a report that
    supply really stopped before the planned day. A renewal reported before the planned day
    withdraws the plan. These rules have no word for that, so they are told by leaving it out.
    """
    real = [(claim["published_at"], _day(claim.get("event_end")) or _day(claim["published_at"]))
            for claim in claims if claim["supply_status"] in CLOSED]
    return [claim for claim in claims if claim["supply_status"] != "planned_end" or (
        (end := _day(claim.get("event_end"))) is not None
        and not any(claim["published_at"] <= said and stopped < end for said, stopped in real)
        and not any(other["supply_status"] == "renewed"
                    and claim["published_at"] < other["published_at"] <= end.isoformat()
                    and (_day(other.get("event_start")) or end) <= end for other in claims))]


def _expire_plans(claims: list[Claim], day: date) -> list[Claim]:
    """Our 90 days for an undated planned end, handed to the other rules as well."""
    result = []
    for claim in claims:
        if claim["supply_status"] == "planned_end" and not claim.get("event_end"):
            end = (_day(claim["published_at"]) + timedelta(days=UNDATED_END_DAYS)).isoformat()
            claim = {**claim, "event_start": end, "event_end": end}
        result.append(claim)
    return result


def graphiti_inspired(claims: list[Claim], day: date) -> bool:
    """Graphiti's own date comparison on edges "supplies" and "stopped supplying".

    Dates follow its extraction prompt: a present fact is valid from the day of the report.
    Where the prompt leaves a choice the reading that helps this rule is taken: an ending is
    dated by its event, also a future one, and a repeated fact joins only an edge that is
    still open, so that supply can start again.
    """
    edges: list[Edge] = []
    for claim in _stops(_usable(claims, day)):
        status = claim["supply_status"]
        if status == "planned_start":
            continue        # "will supply" is not yet the fact "supplies"
        fact = "supplies" if status in OPEN else "stopped"
        event = _day(claim.get("event_start" if fact == "supplies" else "event_end"))
        valid = event if event and status != "active" else _day(claim["published_at"])
        if any(edge.fact == fact and not edge.expired for edge in edges):
            continue
        edge = Edge(fact, valid)
        apply_temporal_invalidation(edge, [other for other in edges if other.fact != fact])
        edges.append(edge)
    return any(edge.fact == "supplies" and edge.valid_at <= day
               and (edge.invalid_at is None or edge.invalid_at > day) for edge in edges)


def atom_inspired(claims: list[Claim], day: date) -> bool:
    """ATOM's merge: lists of start and end times for one relation.

    ATOM (AuvaLab/itext2kg, commit 840aba2c) also lists observation times and does not say
    which list counts. The rule on top is ours: the relation holds unless an end is the last
    time.
    """
    starts: list[date] = []
    ends: list[date] = []
    for claim in _stops(_usable(claims, day)):
        published, status = _day(claim["published_at"]), claim["supply_status"]
        start, end = _day(claim.get("event_start")), _day(claim.get("event_end"))
        if status in CLOSED | {"planned_end"}:
            ends.append(end or published)
        elif status != "active":
            starts.append(start or published)
    starts, ends = [d for d in starts if d <= day], [d for d in ends if d <= day]
    if not starts and not any(
            c["supply_status"] in OPEN | {"planned_end"} for c in _usable(claims, day)):
        return False
    return not ends or bool(starts and max(starts) > max(ends))


def schain_state(
    claims: list[Claim], day: date, undated_end_days: Optional[int] = UNDATED_END_DAYS,
) -> dict[str, Any]:
    return relation_state(claims, day, undated_end_days)


# What the pipeline itself does with a state: a contested relation stays in use.
HOLDS = {"active": True, "ending": True, "contested": True,
         "ended": False, "planned": False, "uncertain": False}


def schain(claims: list[Claim], day: date) -> bool:
    return HOLDS[schain_state(claims, day)["supply_state"]]


RULES: dict[str, Callable[[list[Claim], date], bool]] = {
    "static": static,
    "snapshot 4 weeks": snapshot(4),
    "snapshot 26 weeks": snapshot(26),
    "latest report wins": latest_wins,
    "Graphiti-inspired": graphiti_inspired,
    "ATOM-inspired": atom_inspired,
    "Graphiti-inspired, 90 days": lambda claims, day: graphiti_inspired(_expire_plans(claims, day), day),
    "ATOM-inspired, 90 days": lambda claims, day: atom_inspired(_expire_plans(claims, day), day),
    "SChain": schain,
}
