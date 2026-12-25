"""When a company makes a product: "will build the battery in 2028" is a plan, not a fact of today.

The models are asked for a status of supply relations only. For ``produces`` the evidence
sentence is read by fixed rules, and the state then follows from the same rules as for supply
(:func:`schain.kg.temporal.supply_state`). Own rules for English sentences. A sentence
without one of these phrases means that the product is made, as before.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Iterable, Optional

from .temporal import UNDATED_END_DAYS, dates_in, day_of, observed_on, supply_state, text_of

_MAKING = r"(?:produc\w+|manufactur\w+|mak(?:e|ing)|build(?:ing)?|assembl\w+)"
_INTENDS = r"(?:will|would|(?:plans?|planned|expects?|expected|intends?|aims?|set|scheduled|due) to)"
_STOP, _STOPPED = r"(?:stop|cease|end|halt)", r"(?:stopped|ceased|ended|halted)"
_BEGIN, _BEGAN = r"(?:begin|start|commence)", r"(?:began|begun|started|commenced)"
_DROP, _DROPPED = r"(?:discontinue|phase out)", r"(?:discontinued|phased out)"
_IT = rf"(?:\s+(?:all|its|their|the|local|domestic|series|serial|mass|commercial|full))*\s+{_MAKING}"

# A plan comes before the thing that is planned. First the words before the product
# ("stopped making A"), then the words after it ("production of A stopped").
_PHRASES = [(status, re.compile(rf"\b{before}\b", re.I), re.compile(rf"\b{after}\b", re.I))
            for status, before, after in (
    ("planned_end", rf"{_INTENDS}\s+(?:{_STOP}{_IT}|{_DROP})",
     rf"{_INTENDS}\s+(?:be\s+)?(?:{_STOP}|{_STOPPED}|{_DROPPED})"),
    ("planned_start", rf"{_INTENDS}\s+(?:{_BEGIN}{_IT}|{_MAKING}|open\b.{{0,60}}?\b(?:plant|factory|line))",
     rf"{_INTENDS}\s+(?:{_BEGIN}|be\s+(?:{_MAKING}|built|made))"),
    ("ended", rf"(?:no longer\s+(?:makes|builds|{_MAKING})|{_STOPPED}{_IT}|{_DROPPED})",
     rf"(?:{_STOPPED}|{_DROPPED})"),
    ("started", rf"{_BEGAN}{_IT}", _BEGAN))]
_NOT_YET = re.compile(r"\b(?:not|never)(?: yet)?\s+$", re.I)
_PRODUCTION_OF = re.compile(r"\b(?:production|manufacture|manufacturing|assembly) of\s+(?:\w+\s+){0,2}$", re.I)
# Another statement stands between the phrase and the product: "stopped making A and now makes B".
_OTHER = re.compile(r"\b(?:but|while|now|currently|makes|produces|builds|manufactures|assembles)\b|;", re.I)


def production_status(evidence: str, names: Iterable[Any]) -> str:
    """active, started, planned_start, planned_end or ended, for the product with these names."""
    text = " ".join(str(evidence or "").split())
    places = [match.span() for name in filter(None, map(text_of, names)) if (
        match := re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.I))]
    if not places:
        return "active"
    start, end = min(places)
    for status, before, after in _PHRASES:
        for match in before.finditer(text):
            if match.end() <= start and not _OTHER.search(text[match.end():start]):
                if not _NOT_YET.search(text[:match.start()]):
                    return status
                if status == "started":
                    return "planned_start"
        for match in after.finditer(text, end):
            if len(between := text[end:match.start()]) <= 40 and not _OTHER.search(between) and (
                    _PRODUCTION_OF.search(text[:start]) or " be " in match[0]):
                return status
    return "active"


def production_state(
    rows: Iterable[dict[str, Any]], as_of: Optional[date] = None,
    undated_end_days: Optional[int] = UNDATED_END_DAYS,
) -> dict[str, Any]:
    """The state of one company -> product relation on ``as_of``."""
    claims = []
    for row in rows:
        evidence = text_of(row.get("evidence"))
        status = production_status(evidence, (row.get("object_mention"), row.get("object_name")))
        dates = dates_in(evidence, day_of(row.get("published_at"))) if status != "active" else []
        # With two dates in one sentence nothing says which one belongs to the product.
        first, last = dates[0] if len(dates) == 1 else (None, None)
        claims.append({
            "doc_id": row.get("doc_id"), "published_at": row.get("published_at"),
            "observed_on": observed_on(row), "evidence": evidence, "supply_status": status,
            "event_start": first, "event_end": last})
    return supply_state(claims, as_of, undated_end_days)
