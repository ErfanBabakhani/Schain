"""When a company makes a product: "will build the battery in 2028" is a plan, not a fact of today.

The models are asked for a status of supply relations only. For ``produces`` the evidence
sentence is read by fixed rules, and the state then follows from the same rules as for supply
(:func:`schain.kg.temporal.supply_state`). Own rules for English sentences. A sentence
without one of these phrases means that the product is made, as before. "Does not make" is no
evidence of production, and the end at one plant or in one country is not the end of the product.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Iterable, Optional

from .temporal import UNDATED_END_DAYS, contains_name, dates_in, day_of, observed_on, supply_state, text_of

_MAKING = r"(?:produc\w+|manufactur\w+|mak(?:e|ing)|build(?:ing)?|assembl\w+)"
_MADE = r"(?:made|built|produced|manufactured|assembled)"
_INTENDS = r"(?:will|would|(?:plans?|planned|expects?|expected|intends?|aims?|set|scheduled|due) to)"
_STOP, _STOPPED = r"(?:stop|cease|end|halt)", r"(?:stopped|ceased|ended|halted)"
_BEGIN, _BEGAN = r"(?:begin|start|commence)", r"(?:began|begun|started|commenced)"
_DROP, _DROPPED = r"(?:discontinue|phase out)", r"(?:discontinued|phased out)"
_IT = rf"(?:\s+(?:all|its|their|the|local|domestic|series|serial|mass|commercial|full))*\s+{_MAKING}"

# A plan comes before the thing that is planned. First the words before the product
# ("stopped making A"), then the words after it ("production of A stopped").
_PHRASES = [(status, re.compile(rf"\b{before}\b", re.I), re.compile(rf"\b{after}\b", re.I))
            for status, before, after in (
    ("planned_end", rf"{_INTENDS}\s+(?:{_STOP}{_IT}|{_DROP}|no longer\s+{_MAKING})",
     rf"{_INTENDS}\s+(?:(?:be\s+)?(?:{_STOP}|{_STOPPED}|{_DROPPED})|no longer\s+be\s+{_MADE})"),
    ("planned_start", rf"{_INTENDS}\s+(?:{_BEGIN}{_IT}|{_MAKING}|open\b.{{0,60}}?\b(?:plant|factory|line))",
     rf"{_INTENDS}\s+(?:{_BEGIN}|be\s+(?:{_MAKING}|built|made))"),
    ("uncertain", rf"(?:(?:do|does|did|will|would|has|have|can)(?:\s+not|n't)|won't|cannot|never)"
                  rf"\s+(?:(?:yet|currently|itself|ever|directly)\s+)?(?:{_MAKING}|{_MADE})",
     rf"(?:is|are|was|were|be|been)\s+(?:not|never)\s+(?:yet\s+)?{_MADE}"),
    ("ended", rf"(?:no longer\s+(?:makes|builds|{_MAKING})|{_STOPPED}{_IT}|{_DROPPED}"
              rf"|used to\s+{_MAKING}|(?:formerly|previously|once)\s+{_MADE})",
     rf"(?:{_STOPPED}|{_DROPPED})"),
    ("started", rf"{_BEGAN}{_IT}", _BEGAN))]
_UNTIL = re.compile(rf"\b(?<!be ){_MADE}\b[^.;]{{0,80}}?\buntil\s+(?:\w+\s+){{0,2}}(?:19|20)\d\d\b", re.I)
# "At the Leipzig plant", "in Australia": the rest of the company may go on.
_ONE_PLACE = re.compile(
    r"\b(?i:at|in|from)\s+(?:(?!(?i:19|20)\d\d)[\w.&'-]+\s+){0,5}?"
    r"(?i:plants?|factory|factories|sites?|facility|facilities|lines?|mills?|works)\b"
    r"|\bin\s+(?:the\s+)?(?!(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Q\d|H\d|Spring|Summer|Autumn|Winter))[A-Z]")
_GOES_ON = re.compile(
    r"\bcontinu(?:es?|ed|ing)(?:\s+(?:to\s+\w+|production|\w+ing))?(?:\s+(?:it|them|this))?\s+(?:at|in|elsewhere)\b", re.I)
# The company itself ("but continues at Y", "it", "its plant in Y") or the work goes on.
_ITSELF = re.compile(
    r"(?:it|they|the (?:company|group|firm|maker|manufacturer)|(?:its|their)\b.*"
    r"|(?:the\s+)?(?:production|manufacture|manufacturing|assembly|output|work)\b.*)?"
    r"\s*(?:(?:still|will|also)\s*)*", re.I)
_NEW_CLAUSE = re.compile(r"[;,]|\b(?:and|but|while|whereas|although|though|because|as)\b", re.I)
_NOT_YET = re.compile(r"\b(?:not|never)(?: yet)?\s+$", re.I)
_PRODUCTION_OF = re.compile(r"\b(?:production|manufacture|manufacturing|assembly) of\s+(?:\w+\s+){0,2}$", re.I)
# Another statement stands between the phrase and the product: "stopped making A and now makes B".
_OTHER = re.compile(r"\b(?:but|while|now|currently|makes|produces|builds|manufactures|assembles)\b|;", re.I)


def _goes_on(text: str, first: int) -> bool:
    """Whether the same company goes on elsewhere, read after the ending that starts at ``first``."""
    for match in _GOES_ON.finditer(text, first):
        *before, who = _NEW_CLAUSE.split(text[first:match.start()])
        name = re.split(r"['\u2019]s?\b", who)[0].strip()
        if not before or _ITSELF.fullmatch(who.strip()) or (
                name and contains_name(text[:first], name)):
            return True
    return False


def production_status(evidence: str, names: Iterable[Any]) -> str:
    """active, started, planned_start, planned_end, ended, or uncertain when the sentence denies
    that the product is made, for the product with these names."""
    return _read(evidence, names)[0]


def _read(evidence: str, names: Iterable[Any]) -> tuple[str, str]:
    """The status, and "part" for an end at one place, else "relation"."""
    text = " ".join(str(evidence or "").split())
    places = [match.span() for name in filter(None, map(text_of, names)) if (
        match := re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.I))]
    if not places:
        return "active", "relation"
    start, end = min(places)

    def ending(status: str, first: int) -> tuple[str, str]:
        if status not in ("ended", "planned_end"):
            return status, "relation"
        if _goes_on(text, first):
            return "active", "relation"
        # The place stands beside the phrase; a later one belongs to something else.
        near = re.split(r"[;,]|\b(?:and|but|while)\b", text[min(first, start):])
        return status, "part" if _ONE_PLACE.search(near[0]) else "relation"

    for status, before, after in _PHRASES:
        for match in before.finditer(text):
            if match.end() <= start and not _OTHER.search(text[match.end():start]):
                if not _NOT_YET.search(text[:match.start()]):
                    return ending(status, match.start())
                if status == "started":
                    return "planned_start", "relation"
        for match in after.finditer(text, end):
            if len(between := text[end:match.start()]) <= 40 and not _OTHER.search(between) and (
                    _PRODUCTION_OF.search(text[:start]) or " be " in match[0] or status == "uncertain"):
                return ending(status, start)
    if any(match.start() < start < match.end() for match in _UNTIL.finditer(text)):
        return ending("ended", start)
    return "active", "relation"


def production_state(
    rows: Iterable[dict[str, Any]], as_of: Optional[date] = None,
    undated_end_days: Optional[int] = UNDATED_END_DAYS,
) -> dict[str, Any]:
    """The state of one company -> product relation on ``as_of``."""
    claims = []
    for row in rows:
        evidence = text_of(row.get("evidence"))
        status, scope = _read(evidence, (row.get("object_mention"), row.get("object_name")))
        dates = dates_in(evidence, day_of(row.get("published_at"))) if status != "active" else []
        # With two dates in one sentence nothing says which one belongs to the product.
        first, last = dates[0] if len(dates) == 1 else (None, None)
        claims.append({
            "doc_id": row.get("doc_id"), "published_at": row.get("published_at"),
            "observed_on": observed_on(row), "evidence": evidence, "supply_status": status,
            "judged_scope": scope, "event_start": first, "event_end": last})
    state = supply_state(claims, as_of, undated_end_days)
    if state["state_reason"] == "models_disagree":      # no model was asked here
        state["state_reason"] = "production_denied"
    return state
