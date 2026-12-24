"""Events in USDA's weekly grain transportation news, read by the model and checked by code."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Optional

from ..checkpoint import atomic_write_json
from ..kg.temporal import contains_name, parse_event_date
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

# How the news names the places of the tables (own list). A link to a place that the
# item never mentions is dropped. "Gulf" and "PNW" stand for several regions.
MENTIONS = {
    "MISSISSIPPI R.": ("Mississippi", "New Orleans", "NOLA", "Louisiana", "Gulf"),
    "COLUMBIA R.": ("Columbia", "Pacific Northwest", "PNW", "Portland", "Kalama", "Vancouver"),
    "PUGET SOUND": ("Puget", "Pacific Northwest", "PNW", "Seattle", "Tacoma"),
    "N. TEXAS": ("Texas", "Houston", "Galveston", "Beaumont", "Gulf"),
    "S. TEXAS": ("Texas", "Corpus Christi", "Brownsville", "Gulf"),
    "EAST GULF": ("Gulf", "Mobile", "Pascagoula"),
    "S. ATLANTIC": ("Atlantic", "Norfolk", "Savannah", "Charleston", "Virginia"),
    "N. ATLANTIC": ("Atlantic", "Baltimore", "Philadelphia", "New York"),
    "DULUTH-SUP": ("Duluth", "Superior", "Great Lakes"),
    "TOLEDO": ("Toledo", "Great Lakes"),
    "CHICAGO": ("Chicago", "Great Lakes"),
    "INTERIOR": ("interior", "container"),
    "SOYBEANS": ("soybean", "soybeans"), "FLAXSEED": ("flax", "flaxseed"),
    "KOREA REP": ("South Korea", "Korea"), "UN KINGDOM": ("United Kingdom", "UK", "Britain"),
    "UN ARAB EM": ("United Arab Emirates", "UAE"), "REP S AFRICA": ("South Africa",),
    "DOMINICN REP": ("Dominican Republic",), "BURMA": ("Burma", "Myanmar"),
    "CHINA": ("China", "Chinese"), "JAPAN": ("Japan", "Japanese"), "MEXICO": ("Mexico", "Mexican"),
}
# Names that contain a country without meaning it.
_NOT_COUNTRIES = re.compile(r"\b(?:panama canal|gulf of mexico|new mexico)\b", re.I)


def _words(text: Any) -> str:
    text = str(text or "").replace("\u2019", "'").replace("\u2018", "'")
    return " ".join(text.replace("\u201c", '"').replace("\u201d", '"').split())


def _day(value: Any) -> str:
    return str(value or "")[:10]


def check(
    answer: Any, item: dict[str, Any], places: Iterable[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Accepted and rejected events of one item. Nothing is accepted without its sentence."""
    text, places = _words(f"{item['title']}. {item['description']}"), set(places)
    mentioned = _NOT_COUNTRIES.sub(
        lambda match: "gulf" if "gulf" in match[0].casefold() else " ", text).casefold()
    published = date.fromisoformat(_day(item["gtr_publish_date"]))
    written = date.fromisoformat(_day(item.get("news_date") or item["gtr_publish_date"]))
    accepted, rejected = [], []
    found = answer.get("events") if isinstance(answer, dict) else None
    for number, raw in enumerate(found if isinstance(found, list) else []):
        raw = raw if isinstance(raw, dict) else {}
        evidence = _words(raw.get("evidence"))
        reason = (
            "evidence_not_in_text" if len(evidence) < 20 or evidence.casefold() not in text.casefold()
            else "unknown_event_type" if raw.get("event_type") not in TYPES else None)
        if reason:
            rejected.append({"title": item["title"], "reason": reason, "answer": raw})
            continue
        named = [str(name).strip().upper() for name in raw.get("affected") or [] if name]
        affected = sorted({name for name in named if name in places and any(
            contains_name(mentioned, word.casefold()) for word in MENTIONS.get(name, (name,)))})
        start, end = (_period(raw.get(key), text, written) for key in ("start_date", "end_date"))
        timing = raw.get("timing") if raw.get("timing") in ("in_effect", "announced") else None
        if start and start[0] > published:
            timing = "announced"        # it cannot be in effect before it starts
        accepted.append({
            "id": f"{published}-{hashlib.sha256(item['title'].encode()).hexdigest()[:6]}-{number + 1}",
            "title": item["title"], "published": published.isoformat(),
            "event_type": raw["event_type"], "affected": affected,
            "links_dropped": sorted(set(named) - set(affected)),
            "other_affected": [str(name) for name in raw.get("other_affected") or []
                               if _words(name).casefold() in text.casefold()],
            "direction": raw.get("direction") if raw.get("direction") in DIRECTIONS else "not_stated",
            "timing": timing,
            "start": start[0].isoformat() if start else None,
            "end": end[1].isoformat() if end else None,
            "numbers": [str(value) for value in raw.get("numbers") or []
                        if _words(value).casefold() in evidence.casefold()],
            "evidence": evidence,
        })
    return accepted, rejected


def _period(value: Any, text: str, written: date) -> Optional[tuple[date, date]]:
    """A date the model copied from the text; "December 11" gets the year nearest to the item."""
    value = _words(value)
    if not value or value.casefold() not in text.casefold():
        return None
    if re.search(r"\b(?:19|20)\d\d\b", value):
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
    """What was known in the graph of ``week``: news published since the last graph, and
    older news whose stated end has not passed. Later news never enters."""
    return [
        event for event in events
        if event["published"] <= week and (
            previous is None or event["published"] > previous or (event["end"] or "") >= week)]
