"""Events in USDA's weekly grain transportation news, read by the model and checked by code."""
from __future__ import annotations

import calendar
import hashlib
import json
import logging
import re
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd

from ..checkpoint import atomic_write_json
from ..kg.temporal import UNDATED_END_DAYS, contains_name, parse_event_date
from ..llm.adjudication import _parse_object

logger = logging.getLogger(__name__)

TYPES = {"disruption", "recovery", "capacity", "cost", "policy", "demand"}
DIRECTIONS = {"helps", "hurts", "mixed", "not_stated"}

EVENT_PROMPT = """\
You read one short news item about grain transportation. Return JSON only.

Extract the events it reports that affect how grain moves: a port, a river, a
railroad, a canal, a border crossing, a grain, or a destination country.

For each event return:
  "event_type", exactly one of:
    disruption     movement is blocked, restricted, delayed or stopped
    recovery       an earlier restriction ended or was eased
    capacity       a facility, service or fleet opened, closed or changed size
    cost           a freight rate, tariff, fee or fuel price changed
    policy         a rule, law, waiver or trade measure changed
    demand         purchases, sales or export volumes changed
  "affected": names from the list below that the text says are affected, or [].
  "other_affected": affected places or carriers named in the text but not listed.
  "direction", exactly one of: helps, hurts, mixed, not_stated
    (effect on grain movement, only if the text states it).
  "timing", exactly one of:
    in_effect   the text says it has happened or is under way
    announced   decided or scheduled, but not yet in effect when published
  "start_date", "end_date": as written in the text; "" if not given.
  "numbers": figures that the sentence states about the event, as written, or [].
  "evidence": the complete sentence, word for word.

Rules:
- Use only the text. Never add a cause or an effect that the text does not state.
- A forecast, proposal or request is not an event unless the text says it was
  decided. A decision that has not taken effect yet is "announced", even if its
  start date is known.
- If one item announces something and also reports that something else has
  happened, return two events.
- Background about earlier years is not an event.
- If the item reports nothing about grain movement, return {{"events": []}}.

Listed names:
{places}

Published: {published}
Title: {title}
Text:
{text}
"""

# How the news names the places of the tables. Which port belongs to which region follows
# the FGIS export region definitions; the choice of words is our own. A link to a place
# that the item never mentions is dropped.
MENTIONS = {
    "MISSISSIPPI R.": ("Mississippi", "New Orleans", "NOLA", "Louisiana"),
    "COLUMBIA R.": ("Columbia", "Pacific Northwest", "PNW", "Portland", "Kalama", "Vancouver"),
    "PUGET SOUND": ("Puget", "Pacific Northwest", "PNW", "Seattle", "Tacoma"),
    "N. TEXAS": ("North Texas", "Texas Gulf", "Houston", "Beaumont", "Port Arthur", "Lake Charles"),
    "S. TEXAS": ("South Texas", "Texas Gulf", "Galveston", "Freeport", "Corpus Christi", "Brownsville"),
    "EAST GULF": ("East Gulf", "Mobile", "Pascagoula"),
    "S. ATLANTIC": ("Atlantic", "Baltimore", "Norfolk", "Savannah", "Charleston", "Virginia"),
    "N. ATLANTIC": ("Atlantic", "Philadelphia", "New York"),
    "DULUTH-SUP": ("Duluth", "Superior", "Great Lakes"),
    "TOLEDO": ("Toledo", "Great Lakes"),
    "CHICAGO": ("Chicago", "Milwaukee", "Great Lakes"),
    "INTERIOR": ("interior", "container"),
    "SOYBEANS": ("soybean", "soybeans"), "FLAXSEED": ("flax", "flaxseed"),
    "KOREA REP": ("South Korea", "Korea"), "UN KINGDOM": ("United Kingdom", "UK", "Britain"),
    "UN ARAB EM": ("United Arab Emirates", "UAE"), "REP S AFRICA": ("South Africa",),
    "DOMINICN REP": ("Dominican Republic",), "BURMA": ("Burma", "Myanmar"),
    "CHINA": ("China", "Chinese"), "JAPAN": ("Japan", "Japanese"), "MEXICO": ("Mexico", "Mexican"),
}
# A port or coast that the model names instead of the region it belongs to. States are
# left out: a road project in Louisiana says nothing about its export elevators.
PORTS = ("New Orleans", "Pacific Northwest", "PNW", "Portland", "Kalama", "Seattle", "Tacoma",
         "Texas Gulf", "Houston", "Beaumont", "Port Arthur", "Lake Charles", "Galveston",
         "Freeport", "Corpus Christi", "Brownsville", "Pascagoula", "Baltimore", "Norfolk",
         "Savannah", "Philadelphia", "Duluth", "Milwaukee")
_DATE = re.compile(
    r"(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2}(?:, )?)?"
    r"(?:(?:19|20)\d\d)?", re.I)
_YEAR = re.compile(r"\b(?:19|20)\d\d\b")
_REGIONS = {name for name, words in MENTIONS.items() if set(words) & set(PORTS)} | {"INTERIOR"}
# What may happen is not an event yet: an estimate, a proposal, or a possible effect. The
# prompt asks to leave these out, but the model returns some of them.
_FORECAST = re.compile(
    r"\b(?:could|might|may|can|likely|expected to|forecast\w*|project(?:ed|ions?)|estimated|"
    r"propos(?:es|ed|al)|model(?:ed|ing)|[Aa]t (?:these|those|current) rates|"
    r"(?<!announced that )(?<!agreed that )would)\b(?! likewise)")
_WILL = re.compile(r"\bwill (?:be|receive|help|allow|fund|support|add|build|expand|open|replace)\b", re.I)
_SENTENCES = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_PLANNED = re.compile(r"\b(?:will|plans? to|scheduled|set to|to be)\b", re.I)
# Events that change a state which then lasts. A sale, a weekly volume or a market price
# belongs to its own week; a tariff or a fee stays until it is changed.
LASTING = {"disruption", "capacity", "policy"}
_SET_PRICE = re.compile(r"(?<!below )(?<!above )\b(?:tariffs?|fees?|tolls?|tax(?:es)?)\b", re.I)
# Names that contain a country without meaning it.
_NOT_COUNTRIES = re.compile(r"\b(?:panama canal|gulf of mexico|new mexico)\b", re.I)


def _words(text: Any) -> str:
    text = str(text or "").replace("\u2019", "'").replace("\u2018", "'")
    return " ".join(text.replace("\u201c", '"').replace("\u201d", '"').split())


def _regions(name: str) -> set[str]:
    """Regions of the port that ``name`` stands for, e.g. "Port of Houston, TX"."""
    return {region for port in PORTS if contains_name(name.casefold(), port.casefold())
            for region, words in MENTIONS.items() if port in words}


def _day(value: Any) -> str:
    return str(value or "")[:10]


def _names_only(text: str) -> str:
    return _NOT_COUNTRIES.sub(
        lambda match: "gulf" if "gulf" in match[0].casefold() else " ", text).casefold()


def _named(names: Iterable[str], text: str) -> set[str]:
    """The names that ``text`` mentions. "From Canada" makes a country the origin of a flow,
    and in our tables a country is only ever its destination."""
    text = _names_only(text)
    found = set()
    for name in names:
        for word in MENTIONS.get(name, (name,)):
            rest = re.sub(rf"\bfrom {re.escape(word.casefold())}\b", " ", text)
            if contains_name(text if name in _REGIONS else rest, word.casefold()):
                found.add(name)
    return found


def _sentence_before(text: str, evidence: str) -> str:
    start = text.casefold().find(evidence.casefold())
    return _SENTENCES.split(text[:max(start, 0)].strip())[-1]


def check(
    answer: Any, item: dict[str, Any], places: Iterable[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Accepted and rejected events of one item. Nothing is accepted without its sentence."""
    title, places = _words(item["title"]), set(places)
    text = f"{title}. {_words(item['description'])}"
    published = date.fromisoformat(_day(item["gtr_publish_date"]))
    written = date.fromisoformat(_day(item.get("news_date") or item["gtr_publish_date"]))
    accepted, rejected = [], []
    found = answer.get("events") if isinstance(answer, dict) else None
    found = [raw if isinstance(raw, dict) else {} for raw in found] if isinstance(found, list) else []
    sentences = [_words(raw.get("evidence")) for raw in found]
    for number, raw in enumerate(found):
        evidence = _words(raw.get("evidence"))
        reason = (
            "evidence_not_in_text" if len(evidence) < 20 or evidence.casefold() not in text.casefold()
            else "unknown_event_type" if raw.get("event_type") not in TYPES else None)
        if reason:
            rejected.append({"title": item["title"], "reason": reason, "answer": raw})
            continue
        named = [str(name).strip().upper() for name in raw.get("affected") or [] if name]
        others = [str(name) for name in raw.get("other_affected") or []
                  if _words(name).casefold() in text.casefold()]
        regions = {name: _regions(name) & places for name in (*named, *others)}
        # An item often reports several things. A place belongs to this one if its sentence or
        # the title names it; the sentence before counts when those two name none ("it", "this
        # facility"). A name from elsewhere in the item is listed but not linked.
        named_in_item = _named({*named, *set().union(*regions.values())} & places, text)
        own = f"{title}. {evidence}"
        affected = _named(named_in_item, own) or {
            name for name in _named(named_in_item, _sentence_before(text, evidence))
            if not contains_name(own.casefold(), name.casefold())}
        timing = raw.get("timing") if raw.get("timing") in ("in_effect", "announced") else None
        # Sentences about something else; one event is sometimes told in several sentences.
        others_say = " ".join(
            sentence for sentence, other in zip(sentences, found)
            if any(other.get(key) != raw.get(key) for key in ("event_type", "timing", "direction")))
        elsewhere = {sentence.casefold() for sentence in _SENTENCES.split(text)
                     if _named(places, sentence) - affected}
        start, end = _dates(raw, text, own, others_say, elsewhere, written, timing)
        if _FORECAST.search(evidence) and not (start and start[0] <= written):
            timing = "forecast"
        elif start and start[0] > published:
            timing = "announced"        # it cannot be in effect before it starts
        elif start and timing == "announced" and not _PLANNED.search(evidence):
            timing = "in_effect"        # "announced the suspension", and its first day is past
        elif not start and timing == "in_effect" and _WILL.search(evidence):
            timing = "announced"        # "a grant will be used to" is not yet a new facility
        accepted.append({
            "id": f"{published}-{hashlib.sha256(item['title'].encode()).hexdigest()[:6]}-{number + 1}",
            "title": item["title"], "published": published.isoformat(),
            "event_type": raw["event_type"], "affected": sorted(affected),
            "named_elsewhere": sorted(named_in_item - affected),
            "links_dropped": sorted(name for name in set(named) - named_in_item if not regions[name]),
            "other_affected": others,
            "direction": raw.get("direction") if raw.get("direction") in DIRECTIONS else "not_stated",
            "timing": timing,
            "start": start[0].isoformat() if start else None,
            "end": end[1].isoformat() if end else None,
            "numbers": [str(value) for value in raw.get("numbers") or []
                        if _stands_in(_words(value), evidence)
                        and not _DATE.fullmatch(_words(value))],
            "evidence": evidence,
        })
    return accepted, rejected


def _stands_in(value: str, text: str) -> bool:
    """Whether the figure stands there as such: "2,000" is not in "12,000"."""
    return bool(value) and re.search(
        rf"(?<![\w.,]){re.escape(value)}(?!\w|[.,]\d)", text, re.I) is not None


def _dates(
    raw: dict[str, Any], text: str, own: str, others: str, elsewhere: set[str], written: date,
    timing: Optional[str],
) -> tuple[Optional[tuple[date, date]], Optional[tuple[date, date]]]:
    """Start and end of an event. A date stands in its ``own`` sentence or the title; one from
    elsewhere in the item is kept only if no event of another kind has it in its sentence, and if
    its sentence names no other place (``elsewhere``), because not every event is extracted.

    The nearest year is wrong for a long event: "in effect since March" written in November is
    not next March, and "from January through August" does not end before it starts. Own rule;
    an end that still precedes its start is left out."""
    def belongs(value: Any) -> bool:
        value = _words(value).casefold()
        return value in own.casefold() or (value not in others.casefold() and not any(
            value in sentence for sentence in elsewhere))

    start, end = (_period(raw.get(key), text, written) if belongs(raw.get(key)) else None
                  for key in ("start_date", "end_date"))
    if (start and timing == "in_effect" and not _YEAR.search(str(raw.get("start_date")))
            and (start[0] - written).days > 60):
        start = _move(start, -1)
    if start and end and end[1] < start[0]:
        end = None if _YEAR.search(str(raw.get("end_date"))) else _move(end, 1)
        end = end if end and end[1] >= start[0] else None
    return start, end


def _move(period: tuple[date, date], years: int) -> tuple[date, date]:
    first, last = (pd.Timestamp(day) + pd.DateOffset(years=years) for day in period)
    if period[1].day == calendar.monthrange(period[1].year, period[1].month)[1]:
        last += pd.offsets.MonthEnd(0)      # the end of February stays the end of February
    return first.date(), last.date()


def _period(value: Any, text: str, written: date) -> Optional[tuple[date, date]]:
    """A date the model copied from the text; "December 11" gets the year nearest to the item."""
    value = _words(value)
    if not value or value.casefold() not in text.casefold():
        return None
    if _YEAR.search(value):
        return parse_event_date(value, written)
    options = [parse_event_date(f"{value} {year}", written)
               for year in (written.year - 1, written.year, written.year + 1)]
    options = [period for period in options if period and period[1].year - period[0].year == 0
               and (period[1] - period[0]).days < 93]
    return min(options, key=lambda period: abs((period[0] - written).days), default=None)


def read_news(
    llm: Any, news: list[dict[str, Any]], places: Iterable[str], cache: Path,
) -> dict[str, list[dict[str, Any]]]:
    """Events of all items. Answers are stored, so a rerun asks only what is new."""
    places = sorted(places)
    events: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    for item in news:
        prompt = EVENT_PROMPT.format(
            places=", ".join(places), published=_day(item["gtr_publish_date"]),
            title=item["title"], text=item["description"])
        model = getattr(llm, "model_name", "")
        path = cache / f"{hashlib.sha256(f'{model}|{prompt}'.encode()).hexdigest()[:20]}.json"
        try:
            answer = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            if answer is None:
                answer = _parse_object(llm.invoke(prompt).content)
                if not isinstance(answer.get("events"), list):
                    raise ValueError("no list of events in the answer")
                path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_json(path, answer)
        except Exception as error:  # noqa: BLE001 - one bad answer must not stop the others
            logger.warning("no events read from %r: %s", item["title"], error)
            failed.append({"title": item["title"], "error": str(error)})
            continue
        good, bad = check(answer, item, places)
        events += good
        rejected += bad
    return {"events": events, "rejected": rejected, "failed": failed}


def events_of_week(
    events: Iterable[dict[str, Any]], week: str, previous: Optional[str],
) -> list[dict[str, Any]]:
    """What was known in the graph of ``week``, each event with its ``status``:

    new             published since the last graph
    planned         older, and its first day is still to come
    in_effect       older, has started, and its stated end has not passed
    no_end_given    older and lasting (``LASTING``), without a stated end: kept for 90 days, as
                    for supply relations
    perhaps_over    the same, but a later item reports a recovery at the same place. It may be
                    the end of something else there: a reopened terminal does not free a canal

    Later news and forecasts never enter.
    """
    known = [event for event in events
             if event["published"] <= week and event.get("timing") != "forecast"]
    rows = []
    for event in known:
        start, end = event.get("start") or "", event.get("end")
        if previous is None or event["published"] > previous:
            status = "new"
        elif start > week:
            status = "planned"
        elif end:
            status = "in_effect" if week <= end else None
        else:
            status = _open_end(event, week, known)
        if status:
            rows.append({**event, "status": status})
    return rows


def _open_end(event: dict[str, Any], week: str, known: list[dict[str, Any]]) -> Optional[str]:
    start = event.get("start")
    lasting = event.get("event_type") in LASTING or (
        event.get("event_type") == "cost"
        and _SET_PRICE.search(f"{event['title']} {event.get('evidence')}"))
    if not lasting or not (start or event.get("timing") == "in_effect"):
        return None
    since = date.fromisoformat(max(event["published"], start or ""))
    if (date.fromisoformat(week) - since).days > UNDATED_END_DAYS:
        return None
    recovered = event["event_type"] == "disruption" and any(
        other["event_type"] == "recovery" and other.get("timing") == "in_effect"
        and other["published"] > event["published"]
        and set(other["affected"]) & set(event["affected"]) for other in known)
    return "perhaps_over" if recovered else "no_end_given"
