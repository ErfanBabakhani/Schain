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
# The pair is gone from a list that its owner calls complete. Written by code, never read.
NOT_LISTED = "not_listed"

SUPPLY_STATES = ("active", "ending", "ended", "planned", "contested", "uncertain")
# A supplier known only from an ended or uncertain relation is kept but not expanded.
DEFAULT_EXPANDABLE_STATES = ("active", "ending", "planned", "contested")

STATE_COLUMNS = [
    "supply_state", "state_reason", "start_date", "end_date", "last_confirmed", "needs_review",
    # A pause or reduction that still holds, and the products as JSON (schain/kg/products.py).
    "change", "change_date", "products",
    # True when nothing has confirmed a running relation for ``temporal.stale_after_days``.
    "confirmation_is_old",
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
# A month without a year. "March" and "May" are also verbs, so they need a word before them.
_TITLE_MONTH = "|".join(sorted((name.capitalize() for name in _MONTHS), key=len, reverse=True))
_NO_YEAR = re.compile(
    r"(?:\b(?P<before>\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?"
    r"|\b(?i:in|since|until|till|by|from|on|of|during|before|after|through|early|late|mid"
    r"|this|starting|beginning|effective)[\s-]+|(?!Mar|May))"
    rf"\b(?P<month>{_TITLE_MONTH})\b\.?(?:\s+(?P<after>\d{{1,2}})(?:st|nd|rd|th)?\b)?")
# "Extended until 2028" names the end of the new term, not the day it takes effect.
_TERM_END = r"\b(?:until|till|through|to|expir\w+)\s+(?:(?:at|least|the|end|of|early|late|mid|in|on)\s+){0,5}"
_RESUMES = re.compile(
    r"\b(?:resum\w*|re-?start\w*|again|renew\w*|reinstat\w*|new\s+(?:\w+\s+)?"
    r"(?:agreement|contract|deal))\b", re.I)
# Conclusions that rest on something no source has confirmed.
_REVIEW_REASONS = {"agreement_in_same_report"}
# An announced end without a date is trusted this long; own rule, see temporal.undated_end_days.
UNDATED_END_DAYS = 90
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


def _explicit_dates(text: str) -> tuple[list[Period], str]:
    """The complete dates of a text, and the text without them."""
    found: list[Period] = []
    rest = text
    for pattern, build in _EXPLICIT:
        for match in pattern.finditer(rest):
            period = build(match)
            if period:
                found.append(period)
        rest = pattern.sub(lambda match: " " * len(match[0]), rest)
    return found, rest


def dates_in(text: Any, published: Optional[date] = None) -> list[Period]:
    """Every date the text names, as its first and last possible day.

    Relative dates such as "next month" need the publication date.
    """
    text = text_of(text)
    found, _ = _explicit_dates(text)
    if published:
        relative = _relative_period(text, published)
        found += [relative] if relative else []
    return found


def _dates_without_year(sentence: str, published: date) -> list[Period]:
    """What "in March" or "on 15 March" can mean: the last such date or the next one."""
    found: list[Period] = []
    for match in _NO_YEAR.finditer(_explicit_dates(sentence)[1]):
        month, day = _MONTHS[match["month"].casefold()], match["before"] or match["after"]
        near = [
            period for year in range(published.year - 1, published.year + 2)
            if (period := _day(year, month, day) if day else _months(year, month, 1))
        ]
        found += [period for period in near if period[0] <= published][-1:]
        found += [period for period in near if period[0] > published][:1]
    return found


def parse_event_date(text: Any, published: Optional[date] = None) -> Optional[Period]:
    """The date a text names, the later one if it names two; None rather than a guess."""
    found = dates_in(text)
    if found:
        return max(found, key=lambda period: (period[1], period[0]))
    return next(iter(dates_in(text, published)), None)


def event_date_in_sentence(
    texts: Iterable[Any], sentence: str, published: Optional[date] = None,
) -> tuple[Optional[str], Optional[Period]]:
    """The models' reading of a date, if the sentence about the event really states it.

    Two models that agree can share a mistake, so agreement proves nothing. A date from
    elsewhere in the document may belong to another event. Two different dates that are
    both in the sentence are left open.
    """
    stated = dates_in(sentence, published)
    if published:
        stated += _dates_without_year(sentence, published)
    plain = " ".join(sentence.casefold().split())
    found: list[tuple[str, Optional[Period]]] = []
    for text in map(text_of, texts):
        if not text:
            continue
        period = parse_event_date(text, published)
        if period is None:
            # Words such as "the 1990s" are kept as written, without a period. A month on
            # its own must be one here: "may" is usually a verb.
            words = " ".join(text.casefold().split())
            grounded = contains_name(plain, words) and (
                words not in _MONTHS or any(
                    _MONTHS[match["month"].casefold()] == _MONTHS[words]
                    for match in _NO_YEAR.finditer(sentence)))
        else:
            # The model may be less precise than the sentence, never different from it.
            grounded = any(period[0] <= day[0] and day[1] <= period[1] for day in stated)
        if grounded:
            found.append((text, period))
    if len(found) == 2 and None not in (found[0][1], found[1][1]):
        (_, first), (_, second) = found
        if second[0] >= first[0] and second[1] <= first[1]:
            return found[1]
        if not (first[0] >= second[0] and first[1] <= second[1]):
            return None, None
    return found[0] if found else (None, None)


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
        anchor = day_of(retrieved_at)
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
    # "Supplier file. Date: 15 January 2023." but not "Delivery date: ...".
    r"|[.;|]\s+(?:published|date|posted)(?:\s+on)?\s*:\s*(?P<inline>[^\n]{6,30})"
    r"|^[^\n]{2,60}?,\s*(?:on\s+)?(?P<dateline>[^\n,]{6,20}(?:,\s*\d{4})?)\s+[-–—]\s",
    re.I | re.M,
)


def publication_date_in_text(text: str) -> Optional[str]:
    """Publication date of a local file, from a "Published ..." line or a dateline."""
    for match in _FILE_DATE.finditer((text or "")[:600]):
        period = parse_event_date(match["label"] or match["inline"] or match["dateline"])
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


def stored_period(text: Any) -> Optional[Period]:
    """The period that :func:`format_period` wrote."""
    first, _, last = text_of(text).partition("/")
    parts = first.split("-")
    try:
        if last:
            return date.fromisoformat(first), date.fromisoformat(last)
        if len(parts) == 3:
            return date.fromisoformat(first), date.fromisoformat(first)
        if len(parts) == 2:
            return _months(int(parts[0]), int(parts[1]), 1)
        return date(int(first), 1, 1), date(int(first), 12, 31)
    except ValueError:
        return None


# --- one fact ------------------------------------------------------------------------


def clean_status(value: Any) -> Optional[str]:
    """A status from the closed list, or None for anything else a model may write."""
    text = text_of(value).casefold()
    return text if text in SUPPLY_STATUSES else None


def read_status(value: Any) -> Optional[str]:
    """Like clean_status, but a status we cannot read is uncertain, not missing."""
    return clean_status(value) or (UNCERTAIN if text_of(value) else None)


def settle_status(extracted: Optional[str], judged: Optional[str]) -> str:
    """Combine the extractor's and the judge's independent readings of one sentence.

    An ending counts only when both see it. Facts without any reading (older data,
    supplier lists) keep their earlier meaning, an active relation; a reading that
    cannot be understood never means active.
    """
    if UNCERTAIN in (extracted, judged):
        readable = {extracted, judged} - {UNCERTAIN, None}
        return settle_status(readable.pop(), None) if readable else UNCERTAIN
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
    """One fact, reduced to what it says about time."""

    def __init__(self, row: dict[str, Any], as_of: date) -> None:
        self.doc_id = text_of(row.get("doc_id"))
        self.published = day_of(row.get("published_at"))
        # When we could first have known this; decides visibility in a past snapshot.
        self.known_on = self.published or observed_on(row)
        start, end = day_of(row.get("event_start")), day_of(row.get("event_end"))
        self.event: Optional[Period] = (start, end) if start and end else None
        # "part" (one contract or site), "product", "unknown" or the whole relation.
        # Older facts have no scope.
        self.scope = text_of(row.get("judged_scope")) or "relation"
        self.whole = self.scope not in ("part", "product", "unknown")
        self.status = text_of(row.get("supply_status")) or "active"
        self.change = text_of(row.get("change")) or None
        self.change_date = text_of(row.get("change_date")) or None
        # One model read an ending, the other only a past period.
        self.disputed = {
            text_of(row.get("extracted_status")), text_of(row.get("judged_status"))} == CLOSED
        # "Ended next March" is a plan, whatever tense the models read into it.
        self.in_future = bool(start and start > (self.published or as_of))
        said = f"{text_of(row.get('evidence'))} {text_of(row.get('event_phrase'))}"
        self.says_again = _RESUMES.search(said) is not None
        label = text_of(row.get("event_date"))
        if self.status == "renewed" and self.in_future and label and re.search(
                _TERM_END + re.escape(label), said, re.I):
            self.event, self.in_future = None, False
        if self.in_future:
            if self.status in CLOSED:
                self.status = "planned_end"
            elif self.status == "started":
                self.status = "planned_start"

    @property
    def order(self) -> tuple[str, ...]:
        """Content only, so that the order of the rows can never change a result."""
        return tuple(str(part) for part in (
            self.published, self.event, self.status, self.scope, self.doc_id))

    @property
    def ended_by(self) -> Optional[date]:
        """Latest day on which the ending can have happened."""
        days = [day for day in (self.event and self.event[1], self.published) if day]
        return min(days) if days else None

    @property
    def resumes_later(self) -> bool:
        """"Will resume supplying in 2027": unlike an extension, nothing runs until then."""
        return self.agreed_for_later and self.says_again

    @property
    def agreed_for_later(self) -> bool:
        """A renewal from a later day. As with a planned start, the day alone shows no supply."""
        return self.status == "renewed" and self.in_future

    @property
    def open_on(self) -> Optional[date]:
        """The day from which this open claim shows supply going on."""
        if self.status in ("started", "renewed") and self.event:
            return self.event[0]
        return self.published


def supply_state(
    rows: Iterable[dict[str, Any]], as_of: Optional[date] = None,
    undated_end_days: Optional[int] = UNDATED_END_DAYS,
) -> dict[str, Any]:
    """State of one supplier -> customer relation on ``as_of``, from all of its facts.

    The last ending of the whole relation is found first. Without one, or after a restart,
    the remaining claims are read as one open period. So a second plan, ending or restart
    follows the same rules as the first.

    ``undated_end_days`` after "will stop supplying" without a date, the relation is no
    longer called ending but uncertain; None keeps it ending until other news comes.
    """
    as_of = as_of or datetime.now(timezone.utc).date()
    claims = [_Claim(row, as_of) for row in rows]
    claims = sorted(
        (claim for claim in claims if claim.known_on is None or claim.known_on <= as_of),
        key=lambda claim: claim.order,
    )
    opened = [claim for claim in claims if claim.status in OPEN]
    endings, doubts = _endings(claims)
    if endings:
        state, reason, end = _after_ending(claims, endings, as_of, undated_end_days)
    else:
        state, reason, end = _open_period(claims, as_of, undated_end_days)

    confirmed = max((claim.published for claim in opened if claim.published), default=None)
    # After a restart only the new period counts.
    closed_on = max((c.ended_by for c in endings if c.ended_by), default=None)
    starts = [
        claim.event for claim in opened
        if claim.event and claim.event[0] <= as_of
        # A renewal is not the start, unless it reopened an ended relation.
        and (claim.event[1] > closed_on if closed_on else claim.status != "renewed")
    ] if state in ("active", "ending") else []
    doubtful = any(
        confirmed is None or claim.published is None or claim.published >= confirmed
        for claim in doubts
    )
    return {
        "supply_state": state,
        "state_reason": reason,
        "start_date": format_period(
            end if state == "planned" else min(starts, default=None)),
        "end_date": format_period(end) if state != "planned" else None,
        "last_confirmed": confirmed.isoformat() if confirmed else None,
        "needs_review": (
            state == "contested"
            # When both models read only a past period, a second look tells nothing new.
            or (state == "uncertain" and reason != "only_described_as_past")
            or reason in _REVIEW_REASONS
            or (state != "ended" and doubtful)
            # An end or a start was announced and may have happened by now.
            or (state in ("ending", "planned") and (end is None or end[0] <= as_of))
        ),
    }


def _endings(claims) -> tuple[list[_Claim], list[_Claim]]:
    """The claims that close the whole relation, and those that only cast doubt on it.

    Only an ending that both models read closes a relation. "A supplied B in 2020" does not
    say that supply stopped, and an ending of unknown scope may concern one product.
    """
    past = [claim for claim in claims if claim.status == "past_only" and claim.whole]
    supplying = [claim for claim in claims if claim.status in OPEN | {"planned_end"}]
    confirmed = max((c.published for c in supplying if c.published), default=None)
    doubts = [claim for claim in claims if claim.status == UNCERTAIN]
    doubts += [
        claim for claim in claims
        if claim.scope == "unknown" and claim.status in CLOSED | {"planned_end"}]
    # A past period from before the last confirmation is history, not a doubt.
    doubts += [
        claim for claim in past if (supplying or claim.disputed)
        and not (claim.event and confirmed and claim.event[1] < confirmed)]
    return [claim for claim in claims if claim.status == "ended" and claim.whole], doubts


def _latest_event(claims) -> Optional[Period]:
    return max((claim.event for claim in claims if claim.event),
               key=lambda period: (period[1], period[0]), default=None)


def _after_ending(
    claims, endings, as_of: date, undated_end_days: Optional[int],
) -> tuple[str, str, Optional[Period]]:
    """State, reason and the date of the end (or of the planned start)."""
    closing = max(endings, key=lambda claim: (
        claim.ended_by or date.min, claim.published or date.min))
    closed_on = closing.ended_by
    end = _latest_event(endings)

    def after(day: Optional[date]) -> bool:
        return closed_on is not None and day is not None and day > closed_on

    def follows(claim: _Claim) -> bool:
        """Whether an agreement was made after the ending, and is not the one that ended."""
        start = claim.event and claim.event[0]
        if claim.doc_id == closing.doc_id or (
                claim.published and claim.published == closing.published):
            # "Selected to supply from 2026, but the order was cancelled" has a later date
            # too. Only words such as "resume" show that this comes after the ending.
            return after(start) and claim.says_again
        return after(claim.published or start)

    agreements = [
        claim for claim in claims
        # A renewal that takes effect later is an agreement, not supply.
        if claim.status == "planned_start" or (claim.status == "renewed" and claim.in_future)]
    planned = [claim for claim in agreements if follows(claim)]

    def restarts(claim: _Claim) -> bool:
        if claim.status not in OPEN or claim.in_future:
            return False
        if claim.event and after(claim.event[0]):
            return True
        if claim.status in ("started", "renewed"):
            return claim.event is None and after(claim.published)
        # "A supplies B" alone may be stale wording. It counts when a new agreement had
        # been reported and its stated start date has passed.
        return claim.published is not None and any(
            plan.published is not None and plan.published <= claim.published
            and plan.event is not None and plan.event[0] <= claim.published
            for plan in planned)

    if any(restarts(claim) for claim in claims):
        current = [
            claim for claim in claims
            if (claim.status in OPEN and (restarts(claim) or after(claim.published)))
            or (claim.status == "planned_end"
                and after(claim.published or (claim.event and claim.event[1])))
            or (claim.status == NOT_LISTED and after(claim.published))
        ]
        state, reason, plan = _open_period(current, as_of, undated_end_days)
        return state, "resumed_after_end" if reason == "supply_stated" else reason, plan

    ending_docs = {claim.doc_id for claim in claims if claim.status in CLOSED}

    def contradicts(claim: _Claim) -> bool:
        if claim.status not in OPEN | {"planned_end"}:
            return False
        if claim.doc_id == closing.doc_id:
            return claim.status == "active"
        if claim.status in ("active", "planned_end"):
            # The date of an active claim is not looked at: "has supplied B since 2019" in a
            # newer source disagrees with an ending in 2022.
            if after(claim.published) and claim.doc_id not in ending_docs:
                return True
        elif claim.event and claim.event[0] < (closed_on or date.max):
            return False
        # Two documents of the same day: which one is newer cannot be known.
        return (closed_on is not None and claim.published is not None
                and claim.published == closing.published and claim.published >= closed_on)

    if any(contradicts(claim) for claim in claims) or (
            closed_on is None and any(claim.status in OPEN for claim in claims)):
        return "contested", "sources_disagree_on_ending", end
    if planned:
        return "planned", "new_agreement_after_end", _latest_event(planned)
    if any(
        claim.doc_id == closing.doc_id and not (claim.event and not after(claim.event[0]))
        for claim in agreements + [c for c in claims if c.status in ("started", "renewed")]
    ):
        return "ended", "agreement_in_same_report", end
    return "ended", "explicit_ending", end


def _may_have_ended(
    ending: _Claim, running: list[_Claim], as_of: date, undated_end_days: Optional[int],
) -> bool:
    """Whether an ending that may concern all or a part is due, and no supply was seen since.

    Then neither "active" nor "ended" is known. Before the day of a planned end supply still runs.
    """
    if ending.scope != "unknown" or ending.status not in ("ended", "planned_end"):
        return False
    planned, day = ending.status == "planned_end", ending.ended_by
    if planned:
        day = ending.event[1] if ending.event else (
            ending.published + timedelta(days=undated_end_days)
            if ending.published and undated_end_days is not None else None)
        if day is None or as_of <= day:
            return False

    def seen_since(claim: _Claim) -> bool:
        if claim.agreed_for_later and day and claim.event[0] > day + timedelta(days=1):
            return False        # there is a gap, and nobody reported that supply began after it
        if claim.open_on and day and day < claim.open_on <= as_of:
            return True
        if not claim.published or not ending.published:
            return False
        # A renewal withdraws the plan. Beside an ending, supply reported on the same day is the rest.
        return (claim.status == "renewed" and claim.published > ending.published if planned
                else claim.published >= ending.published)

    return not any(seen_since(claim) for claim in running)


def _open_period(
    claims, as_of: date, undated_end_days: Optional[int],
) -> tuple[str, str, Optional[Period]]:
    """State of a relation, or of its new period, that has not ended as a whole."""
    opened = [claim for claim in claims if claim.status in OPEN]
    plans = [claim for claim in claims if claim.status == "planned_end" and claim.whole]
    if plans:
        plan = max(plans, key=lambda claim: (
            claim.published or date.min, claim.event or (date.min, date.min)))
        last = plan.event[1] if plan.event else None
        cancelled = any(
            claim.status == "renewed" and claim.published and plan.published
            and claim.published > plan.published
            # An agreement for next year does not show supply in between.
            and not (claim.in_future and last and claim.event[0] > last + timedelta(days=1))
            for claim in opened
        )
        overdue = last is not None and as_of > last
        reopened = [
            claim for claim in opened
            if overdue and claim.open_on and last < claim.open_on <= as_of]
        if not cancelled:
            if last is None and undated_end_days is not None and plan.published and (
                    as_of - plan.published).days > undated_end_days:
                return "uncertain", "planned_end_undated", None
            if not reopened:
                return ("uncertain", "planned_end_passed", plan.event) if overdue else (
                    "ending", "planned_end", plan.event)
            if all(claim.agreed_for_later for claim in reopened):
                return "uncertain", "renewal_date_passed", None
    missing = max((claim.published for claim in claims
                   if claim.status == NOT_LISTED and claim.published), default=None)
    if missing and not any(claim.published and claim.published >= missing for claim in opened):
        return "uncertain", "missing_from_complete_list", None
    running = [claim for claim in opened if not claim.resumes_later]
    if any(_may_have_ended(claim, running, as_of, undated_end_days) for claim in claims):
        return "uncertain", "ending_scope_unknown", None
    if running and all(claim.agreed_for_later for claim in running):
        # An agreement can be extended before anything was delivered under it.
        begun = any(claim.event[0] <= as_of for claim in running)
        return "uncertain", "renewal_date_passed" if begun else "renewed_from_a_later_day", None
    if running:
        return "active", "supply_stated", None
    partial = [claim for claim in claims if claim.status == "planned_end" and not claim.whole]
    # "Will stop supplying" says that something is supplied until then, whatever the scope.
    if any(claim.event is None or as_of <= claim.event[1] for claim in partial):
        part = any(claim.scope in ("part", "product") for claim in partial)
        return "active", "only_part_ending" if part else "ending_scope_unknown", None
    planned = [claim for claim in claims if claim.status == "planned_start" or claim.resumes_later]
    if planned:
        return "planned", "agreed_not_started", _latest_event(planned)
    if any(claim.status == "past_only" and claim.whole for claim in claims):
        return "uncertain", "only_described_as_past", None
    closed = [claim for claim in claims if claim.status in CLOSED] + partial
    if closed:
        part = any(claim.scope in ("part", "product") for claim in closed)
        return "uncertain", "only_part_ended" if part else "ending_scope_unknown", None
    return "uncertain", "models_disagree" if claims else "no_visible_evidence", None


def observed_on(row: dict[str, Any]) -> Optional[date]:
    """The day this evidence first reached SChain."""
    return day_of(row.get("observed_on")) or day_of(row.get("extracted_at"))


def as_of_date(config: Optional[dict[str, Any]]) -> date:
    """``temporal.as_of`` from the configuration, or today."""
    value = ((config or {}).get("temporal") or {}).get("as_of")
    if value is None:
        return datetime.now(timezone.utc).date()
    day = day_of(value)
    if day is None:
        raise ValueError(f"temporal.as_of must be a day like 2026-12-31, not {value!r}")
    return day


# --- nullable table values -----------------------------------------------------------


def contains_name(text: str, name: str) -> bool:
    """Whether ``name`` stands in ``text`` as whole words: "SAM" is not in "SAMSUNG"."""
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) is not None


def text_of(value: Any) -> str:
    """Text of a nullable table value; empty for None and NaN."""
    if value is None or value is pd.NA or (isinstance(value, float) and value != value):
        return ""
    return str(value).strip()


def day_of(value: Any) -> Optional[date]:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(text_of(value)[:10])
    except ValueError:
        return None
