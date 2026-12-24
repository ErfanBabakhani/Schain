"""Supply relations over time.

A fact records what one sentence says about a relation (``supply_status``) and when.
Nothing is overwritten: the state of a relation on a given day is computed from all of
its facts by the fixed rules in :func:`supply_state`, so it can be repeated and explained.
The models only read sentences; they never decide whether a relation is still active.
"""

from __future__ import annotations

import calendar
import re
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Iterable, Optional

import pandas as pd

# What one sentence can say about a supply relation in time (Prompt 1, "TIME STATUS").
SUPPLY_STATUSES = (
    "active", "started", "planned_start", "renewed", "planned_end", "ended", "past_only",
)
OPEN = frozenset({"active", "started", "renewed"})
CLOSED = frozenset({"ended", "past_only"})
# The two models disagree about the time, so the fact alone may not change a relation.
UNCERTAIN = "uncertain"

SUPPLY_STATES = ("active", "ending", "ended", "planned", "contested", "uncertain")
# A supplier known only from an ended or uncertain relation is kept but not expanded.
DEFAULT_EXPANDABLE_STATES = ("active", "ending", "planned", "contested")

STATE_COLUMNS = [
    "supply_state", "state_reason", "start_date", "end_date", "last_confirmed", "needs_review",
]

Period = tuple[date, date]

_MONTHS = {
    name.casefold(): number
    for number in range(1, 13)
    for name in (calendar.month_name[number], calendar.month_abbr[number])
}
_MONTHS["sept"] = 9
_MONTH = "(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_YEAR = r"((?:19|20)\d\d)"
_SEASONS = {"spring": 3, "summer": 6, "autumn": 9, "fall": 9, "winter": 12}
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4}

# Most specific first; a match is blanked so that its year is not read a second time.
_EXPLICIT = [
    (re.compile(rf"\b{_YEAR}-(\d\d)-(\d\d)\b"), lambda m: _day(m[1], m[2], m[3])),
    # 30/04/2026 can only be day first; 04/05/2026 could be either, so only its year is read.
    (re.compile(rf"\b(1[3-9]|2\d|3[01])[./](\d\d?)[./]{_YEAR}\b"), lambda m: _day(m[3], m[2], m[1])),
    (re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH},?\s+{_YEAR}\b", re.I),
     lambda m: _day(m[3], _MONTHS[m[2].casefold()], m[1])),
    (re.compile(rf"\b{_MONTH}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+{_YEAR}\b", re.I),
     lambda m: _day(m[3], _MONTHS[m[1].casefold()], m[2])),
    (re.compile(rf"\b{_MONTH},?\s+(?:of\s+)?{_YEAR}\b", re.I),
     lambda m: _months(int(m[2]), _MONTHS[m[1].casefold()], 1)),
    (re.compile(rf"\bQ([1-4])\s*,?\s*(?:of\s+)?{_YEAR}\b", re.I),
     lambda m: _months(int(m[2]), 3 * int(m[1]) - 2, 3)),
    (re.compile(rf"\b(first|second|third|fourth)\s+quarter\s+(?:of\s+)?{_YEAR}\b", re.I),
     lambda m: _months(int(m[2]), 3 * _ORDINALS[m[1].casefold()] - 2, 3)),
    (re.compile(rf"\b(?:(first|second)\s+half\s+(?:of\s+)?|H([12])\s*){_YEAR}\b", re.I),
     lambda m: _months(int(m[3]), 6 * (_ORDINALS[m[1].casefold()] if m[1] else int(m[2])) - 5, 6)),
    (re.compile(rf"\b{_YEAR}\b"), lambda m: _months(int(m[1]), 1, 12)),
]
_RELATIVE_UNIT = re.compile(r"\b(this|last|next)\s+(week|month|year)\b", re.I)
_RELATIVE_NAME = re.compile(
    rf"\b(last|next)\s+(?:{_MONTH}|({'|'.join(_SEASONS)}))(?!\w)", re.I)
_AGO = re.compile(r"\b(\d+|an?)\s+(hour|day|week|month|year)s?\s+ago\b", re.I)


# --- dates ---------------------------------------------------------------------------


def _day(year, month, day) -> Optional[Period]:
    try:
        value = date(int(year), int(month), int(day))
    except ValueError:
        return None
    return value, value


def _months(year: int, month: int, count: int) -> Period:
    last_year, last_month = divmod(year * 12 + month - 1 + count - 1, 12)
    return (
        date(year, month, 1),
        date(last_year, last_month + 1, calendar.monthrange(last_year, last_month + 1)[1]),
    )


def _shift_month(anchor: date, offset: int) -> Period:
    year, month = divmod(anchor.year * 12 + anchor.month - 1 + offset, 12)
    return _months(year, month + 1, 1)


def _relative_period(text: str, published: date) -> Optional[Period]:
    match = _RELATIVE_UNIT.search(text)
    if match:
        offset = {"last": -1, "this": 0, "next": 1}[match[1].casefold()]
        unit = match[2].casefold()
        if unit == "year":
            return _months(published.year + offset, 1, 12)
        if unit == "month":
            return _shift_month(published, offset)
        monday = published - timedelta(days=published.weekday()) + timedelta(weeks=offset)
        return monday, monday + timedelta(days=6)
    match = _RELATIVE_NAME.search(text)
    if match:
        season = match[3]
        first = _SEASONS[season.casefold()] if season else _MONTHS[match[2].casefold()]
        length = 3 if season else 1
        periods = [_months(published.year + shift, first, length) for shift in (-2, -1, 0, 1)]
        if match[1].casefold() == "next":
            return next(period for period in periods if period[0] > published)
        return next(period for period in reversed(periods) if period[1] < published)
    return None


def parse_event_date(text: Any, published: Optional[date] = None) -> Optional[Period]:
    """First and last possible day of a date as written; the later one if it names two.

    Relative dates such as "next month" need the publication date. Returns None rather
    than guess.
    """
    text = text_of(text)
    if not text:
        return None
    found: list[Period] = []
    rest = text
    for pattern, build in _EXPLICIT:
        for match in pattern.finditer(rest):
            period = build(match)
            if period:
                found.append(period)
        rest = pattern.sub(lambda match: " " * len(match[0]), rest)
    if found:
        return max(found, key=lambda period: (period[1], period[0]))
    return _relative_period(text, published) if published else None


def publication_date(value: Any, retrieved_at: Any = None) -> Optional[str]:
    """ISO day of a provider's publication date (ISO, GDELT, RFC 822, "3 days ago")."""
    text = text_of(value)
    if not text:
        return None
    match = re.match(r"(\d{4})-?(\d\d)-?(\d\d)(?:\D|$)", text)
    if match:
        period = _day(*match.groups())
        return period[0].isoformat() if period else None
    match = _AGO.search(text)
    if match:
        anchor = _date(retrieved_at)
        if anchor is None:
            return None
        count = 1 if match[1].casefold().startswith("a") else int(match[1])
        days = {"hour": 0, "day": 1, "week": 7, "month": 30, "year": 365}[match[2].casefold()]
        return (anchor - timedelta(days=count * days)).isoformat()
    try:
        return parsedate_to_datetime(text).date().isoformat()
    except (TypeError, ValueError):
        pass
    period = parse_event_date(text)
    return period[0].isoformat() if period and period[0] == period[1] else None


_FILE_DATE = re.compile(
    r"^\W*(?:published|date|posted)(?:\s+(?:on|the))*\s*:?\s*(?P<label>[^\n]{6,30})"
    r"|^[^\n]{2,60}?,\s*(?:on\s+)?(?P<dateline>[^\n,]{6,20}(?:,\s*\d{4})?)\s+[-–—]\s",
    re.I | re.M,
)


def publication_date_in_text(text: str) -> Optional[str]:
    """Publication date of a local file, from a "Published ..." line or a dateline."""
    for match in _FILE_DATE.finditer((text or "")[:600]):
        period = parse_event_date(match["label"] or match["dateline"])
        if period and period[0] == period[1]:
            return period[0].isoformat()
    return None


def format_period(period: Optional[Period]) -> Optional[str]:
    """"2024", "2024-03" or "2024-03-31"; other spans as "first/last"."""
    if period is None:
        return None
    first, last = period
    if first == last:
        return first.isoformat()
    if first == date(first.year, 1, 1) and last == date(first.year, 12, 31):
        return str(first.year)
    if (first, last) == _months(first.year, first.month, 1):
        return first.isoformat()[:7]
    return f"{first.isoformat()}/{last.isoformat()}"


# --- one fact ------------------------------------------------------------------------


def clean_status(value: Any) -> Optional[str]:
    """A status from the closed list, or None for anything else a model may write."""
    text = text_of(value).casefold()
    return text if text in SUPPLY_STATUSES else None


def settle_status(extracted: Optional[str], judged: Optional[str]) -> str:
    """Combine the extractor's and the judge's independent readings of one sentence.

    An ending counts only when both see it. Facts without any reading (older data,
    supplier lists) keep their earlier meaning, an active relation.
    """
    if extracted is None or judged is None:
        known = extracted or judged or "active"
        return UNCERTAIN if known in CLOSED or known == "planned_end" else known
    if extracted == judged:
        return extracted
    pair = {extracted, judged}
    if pair <= OPEN:
        return "active"
    if pair <= CLOSED:
        return "past_only"
    if pair <= OPEN | {"planned_start"}:
        return "planned_start"
    if pair <= CLOSED | {"planned_end"}:
        return "planned_end"
    return UNCERTAIN


# --- one relation --------------------------------------------------------------------


class _Claim:
    def __init__(self, row: dict[str, Any], as_of: date) -> None:
        self.doc_id = text_of(row.get("doc_id"))
        self.published = _date(row.get("published_at"))
        # When we could first have known this; decides visibility in a past snapshot.
        self.known_on = self.published or _date(row.get("extracted_at"))
        start, end = _date(row.get("event_start")), _date(row.get("event_end"))
        self.event: Optional[Period] = (start, end) if start and end else None
        self.partial = text_of(row.get("judged_scope")) == "part"
        self.status = text_of(row.get("supply_status")) or "active"
        # "Ended next March" is a plan, whatever tense the models read into it.
        if start and start > (self.published or as_of):
            if self.status in CLOSED:
                self.status = "planned_end"
            elif self.status == "started":
                self.status = "planned_start"

    @property
    def ended_by(self) -> Optional[date]:
        """Latest day on which the ending can have happened."""
        days = [day for day in (self.event and self.event[1], self.published) if day]
        return min(days) if days else None

    @property
    def open_on(self) -> Optional[date]:
        """A day on which this open claim shows supply going on."""
        if self.status in ("started", "renewed") and self.event:
            return min(self.event[0], self.published) if self.published else self.event[0]
        return self.published


def supply_state(rows: Iterable[dict[str, Any]], as_of: Optional[date] = None) -> dict[str, Any]:
    """State of one supplier -> customer relation on ``as_of``, from all of its facts."""
    as_of = as_of or datetime.now(timezone.utc).date()
    claims = [_Claim(row, as_of) for row in rows]
    claims = [claim for claim in claims if claim.known_on is None or claim.known_on <= as_of]
    opened = [claim for claim in claims if claim.status in OPEN]
    ended = [claim for claim in claims if claim.status in CLOSED and not claim.partial]
    unsure = [claim for claim in claims if claim.status == UNCERTAIN]

    if ended:
        state, reason, end = _after_ending(claims, opened, ended)
    else:
        state, reason, end = _without_ending(claims, opened, as_of)

    confirmed = max((claim.published for claim in opened if claim.published), default=None)
    # After a restart only the new period counts.
    closed_on = max((c.ended_by for c in ended if c.ended_by), default=None)
    starts = [
        claim.event for claim in opened
        if claim.event and claim.event[0] <= as_of
        # A renewal is not the start, unless it reopened an ended relation.
        and (claim.event[1] > closed_on if closed_on else claim.status != "renewed")
    ] if state in ("active", "ending") else []
    doubtful = any(
        confirmed is None or claim.published is None or claim.published >= confirmed
        for claim in unsure
    )
    return {
        "supply_state": state,
        "state_reason": reason,
        "start_date": format_period(
            end if state == "planned" else min(starts, default=None)),
        "end_date": format_period(end) if state != "planned" else None,
        "last_confirmed": confirmed.isoformat() if confirmed else None,
        "needs_review": (
            state in ("contested", "uncertain")
            or (state != "ended" and doubtful)
            # An end or a start was announced and may have happened by now.
            or (state in ("ending", "planned") and (end is None or end[0] <= as_of))
        ),
    }


def _latest_event(claims) -> Optional[Period]:
    return max((claim.event for claim in claims if claim.event),
               key=lambda period: period[1], default=None)


def _after_ending(claims, opened, ended) -> tuple[str, str, Optional[Period]]:
    """State, reason and the date of the end (or of the planned start)."""
    dated = [claim for claim in ended if claim.ended_by]
    closing = max(dated, key=lambda claim: claim.ended_by) if dated else ended[0]
    closed_on = closing.ended_by
    end = _latest_event(ended)

    def after(day: Optional[date]) -> bool:
        return closed_on is not None and day is not None and day > closed_on

    if any(
        after(claim.open_on) if claim.status in ("started", "renewed")
        else claim.event is not None and after(claim.event[0])
        for claim in opened
    ):
        return "active", "resumed_after_end", None
    # A plain "A supplies B" after an ending may be stale wording: one source makes the
    # relation contested, two separate sources show that supply goes on.
    later = {
        claim.doc_id for claim in opened if claim.status == "active" and after(claim.open_on)
    } - {claim.doc_id for claim in ended}
    if len(later) >= 2:
        return "active", "confirmed_after_end", None
    same_source = any(
        claim.status == "active" and claim.doc_id == closing.doc_id for claim in opened)
    if later or same_source or (closed_on is None and opened):
        return "contested", "sources_disagree_on_ending", end
    planned = [
        claim for claim in claims
        if claim.status == "planned_start"
        and after(claim.published or (claim.event and claim.event[0]))
        and claim.doc_id != closing.doc_id
    ]
    if planned:
        return "planned", "new_agreement_after_end", _latest_event(planned)
    return "ended", "explicit_ending", end


def _without_ending(claims, opened, as_of: date) -> tuple[str, str, Optional[Period]]:
    plans = [claim for claim in claims if claim.status == "planned_end" and not claim.partial]
    if plans:
        plan = max(plans, key=lambda claim: claim.published or date.min)
        renewed = any(
            claim.status == "renewed" and claim.published and plan.published
            and claim.published > plan.published for claim in opened
        )
        overdue = plan.event is not None and as_of > plan.event[1]
        still_open = overdue and any(
            claim.open_on and claim.open_on > plan.event[1] for claim in opened)
        if not renewed and not still_open:
            if overdue:
                return "uncertain", "planned_end_passed", plan.event
            return "ending", "planned_end", plan.event
    if opened:
        return "active", "supply_stated", None
    if any(claim.status == "planned_end" and claim.partial for claim in claims):
        return "active", "only_part_ending", None
    planned = [claim for claim in claims if claim.status == "planned_start"]
    if planned:
        return "planned", "agreed_not_started", _latest_event(planned)
    if any(claim.status in CLOSED for claim in claims):
        return "uncertain", "only_part_ended", None
    return "uncertain", "models_disagree" if claims else "no_visible_evidence", None


def as_of_date(config: Optional[dict[str, Any]]) -> date:
    """``temporal.as_of`` from the configuration, or today."""
    value = ((config or {}).get("temporal") or {}).get("as_of")
    if value is None:
        return datetime.now(timezone.utc).date()
    day = _date(value)
    if day is None:
        raise ValueError(f"temporal.as_of must be a day like 2026-12-31, not {value!r}")
    return day


# --- nullable table values -----------------------------------------------------------


def text_of(value: Any) -> str:
    """Text of a nullable table value; empty for None and NaN."""
    if value is None or value is pd.NA or (isinstance(value, float) and value != value):
        return ""
    return str(value).strip()


def _date(value: Any) -> Optional[date]:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(text_of(value)[:10])
    except ValueError:
        return None
