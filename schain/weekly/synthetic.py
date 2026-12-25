"""A made-up supply world with a known truth, and the reports it would produce.

The truth is made first: when each relation runs. A separate step then writes reports about
it, late, copied, misread or not at all. Neither step uses the state rules of this project,
so that the rules cannot be tested against themselves.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional


@dataclass(frozen=True)
class World:
    """Rates are per week, shares are probabilities. All values are assumptions."""

    relations: int = 200
    weeks: int = 104
    first_day: date = date(2025, 1, 6)
    running_at_start: float = 0.8
    never_starts: float = 0.15          # of the announced relations
    end_rate: float = 0.006
    restart: float = 0.2                # of the ended relations
    announced_early: float = 0.4        # of the endings
    silent: float = 0.25                # endings that nobody reports
    withdrawn: float = 0.15             # announced endings that are taken back
    mention_rate: float = 0.06          # "A supplies B" while it does
    stale_rate: float = 0.015           # "A supplies B" long after it stopped
    copies: float = 0.3
    delay_days: float = 10.0
    dated: float = 0.6                  # reports that give the day of the event
    misread: float = 0.03
    doubtful: float = 0.03              # the two models disagree
    part_end_rate: float = 0.002        # one product or plant ends, the relation runs on
    false_ending_rate: float = 0.0005   # corrected in a later report
    # How often a model turns one status into another, measured on labelled documents:
    # (("ended", "past_only", 0.1), ...). Without it, "misread" uses the simple pattern below.
    confusion: tuple[tuple[str, str, float], ...] = ()
    shared: float = 0.0                 # suppliers that already supply another company


@dataclass
class Relation:
    key: str
    supplier: str
    customer: str
    spells: list[tuple[date, Optional[date]]] = field(default_factory=list)
    silent_ends: set[date] = field(default_factory=set)
    claims: list[dict[str, Any]] = field(default_factory=list)

    def holds(self, day: date) -> bool:
        return any(start <= day and (end is None or day < end) for start, end in self.spells)

    def last_end(self, day: date) -> Optional[date]:
        return max((end for _, end in self.spells if end and end <= day), default=None)


def make_world(world: World, seed: int) -> list[Relation]:
    """Every pair of companies has one relation, because the graph keeps one history per pair."""
    relations: list[Relation] = []
    for number in range(world.relations):
        taken = {int(relation.supplier.split()[1]) for relation in relations[number - number % 4:]}
        relations.append(_relation(world, random.Random(f"{seed}:{number}"), number, taken))
    return relations


def _relation(world: World, rng: random.Random, number: int, taken: set[int]) -> Relation:
    # Company 0 is the seed; every company has up to four suppliers.
    customer, supplier = number // 4, number + 1
    if world.shared and number > customer + 1 and rng.random() < world.shared:
        supplier = rng.randint(customer + 1, number)
        if supplier in taken:
            free = [other for other in range(customer + 1, number + 1) if other not in taken]
            supplier = rng.choice(free) if free else number + 1
    relation = Relation(f"r{number:04d}", f"company {supplier}", f"company {customer}")
    horizon = world.first_day + timedelta(weeks=world.weeks)
    reports: list[tuple[date, str, Optional[date], str]] = []

    def late() -> timedelta:
        return timedelta(days=round(rng.expovariate(1 / world.delay_days)))

    def report(event: Optional[date], status: str, day: date, scope: str = "relation") -> None:
        reports.append((day, status, event if rng.random() < world.dated else None, scope))
        while rng.random() < world.copies:
            day += late()
            reports.append((day, status, event if rng.random() < world.dated else None, scope))

    if rng.random() < world.running_at_start:
        start: Optional[date] = world.first_day - timedelta(days=rng.randint(30, 1500))
        report(None, "active", world.first_day + timedelta(days=rng.randint(0, 60)))
    else:
        planned = world.first_day + timedelta(days=rng.randint(30, world.weeks * 6))
        report(planned, "planned_start", planned - timedelta(days=rng.randint(20, 200)))
        start = None if rng.random() < world.never_starts else planned
        if start:
            report(start, "started", start + late())

    while start and start < horizon:
        # The end of this spell, day by day so that every rate means the same everywhere.
        day, end = max(start, world.first_day), None
        while day < horizon and end is None:
            day += timedelta(days=1)
            if rng.random() < world.end_rate / 7:
                end = day
                if rng.random() < world.silent:
                    relation.silent_ends.add(end)
                elif rng.random() < world.announced_early:
                    said = end - timedelta(days=rng.randint(14, 150))
                    if said <= start:
                        said = start + timedelta(days=1)
                    if rng.random() < world.withdrawn:
                        report(end, "planned_end", said)
                        kept = said + (end - said) * rng.uniform(0.2, 0.9)
                        report(None, "renewed", kept)
                        end = None
                    else:
                        report(end, "planned_end", said)
                        if rng.random() < 0.5:
                            report(end, "ended", end + late())
                else:
                    report(end, "ended", end + late())
            elif rng.random() < world.mention_rate / 7:
                reports.append((day, "active", None, "relation"))
            elif rng.random() < world.part_end_rate / 7:
                report(day, "ended", day + late(), "part")
            elif rng.random() < world.false_ending_rate / 7:
                report(day, "ended", day + timedelta(days=1))
                reports.append((day + timedelta(days=rng.randint(3, 30)), "active", None, "relation"))
        relation.spells.append((start, end))
        if end is None:
            break
        again = end + timedelta(days=rng.randint(30, 300)) if rng.random() < world.restart else None
        day = end
        while day < min(again or horizon, horizon):
            day += timedelta(days=1)
            if rng.random() < world.stale_rate / 7:
                reports.append((day, "active", None, "relation"))
        if again and again < horizon:
            report(again, "started" if rng.random() < 0.6 else "renewed", again + late())
        start = again

    for index, (day, status, event, scope) in enumerate(sorted(reports, key=lambda r: (r[0], r[1]))):
        if day >= horizon:
            continue
        chance, said = rng.random(), status
        if world.confusion:
            for true, read, share in world.confusion:
                if true == said:
                    if chance < share:
                        status = read
                        break
                    chance -= share
        elif chance < world.misread:
            status = "active" if status in ("ended", "planned_end") else rng.choice(["ended", "active"])
        elif chance < world.misread + world.doubtful:
            status = "uncertain"
        relation.claims.append({
            "doc_id": f"{relation.key}-{index}", "published_at": day.isoformat(),
            # What the report says, and what the models read in it.
            "said": said, "supply_status": status, "judged_scope": scope,
            "event_start": event.isoformat() if event else None,
            "event_end": event.isoformat() if event else None,
            "event_date": event.isoformat() if event else None})
    return relation


SENTENCES = {
    "active": "{a} supplies {b} with {item}.",
    "started": "{a} began to supply {b} with {item}{on}.",
    "planned_start": "{a} will supply {b} with {item}{from_}.",
    "renewed": "{b} extended its contract under which {a} supplies {item}.",
    "planned_end": "{a} will stop supplying {b} with {item}{on}.",
    "ended": "{a} stopped supplying {b} with {item}{on}.",
}
_FIRST = "Alder Brant Corvin Dorsal Elmar Fenwick Garlan Hollis Ivarn Jorund Kestrel Lomond".split()
_SECOND = "Forge Castings Polymers Circuits Bearings Alloys Coatings Hydraulics Optics Textiles".split()
_ITEMS = ("brake discs", "wiring harnesses", "steel castings", "seat covers", "control units")


def company_name(number: int) -> str:
    """An invented name; the numbers 0 to 999 give different names."""
    return (f"{_FIRST[number % 12]} {_SECOND[number // 12 % 10]}"
            + (f" {number // 120 + 1}" if number >= 120 else ""))


def write_report(claim: dict[str, Any], supplier: str, customer: str, item: str = "parts") -> str:
    """One claim as a short text, to test the whole pipeline and not only the rules.

    The text tells what was reported, also where the claim was misread: mistakes are for the
    models to make.
    """
    day = claim.get("event_date")
    when = f"{date.fromisoformat(day):%d %B %Y}" if day else ""
    words = {"on": f" on {when}" if day else "", "from_": f" from {when}" if day else ""}
    status = claim.get("said") or claim["supply_status"]
    body = SENTENCES[status].format(a=supplier, b=customer, item=item, **words)
    if claim.get("judged_scope") == "part" and status == "ended":
        body = (f"{supplier} stopped supplying {customer} with spare {item}{words['on']}. "
                f"It continues to supply {customer} with {item} for new vehicles.")
    return f"Published: {claim['published_at']}\n\n{body}\n"


def write_texts(world: World, seed: int, folder: Path, renamed: float = 0.1) -> int:
    """A folder of texts per week, as input for ``python -m schain update``, and the truth.

    Some suppliers change their name halfway; one report says so. The truth file is for the
    scorer only and lies outside the week folders.
    """
    if world.shared:
        raise ValueError("the texts name each pair of companies once, so world.shared must be 0")
    rng = random.Random(f"texts:{seed}")
    truth, count = [], 0
    for number, relation in enumerate(make_world(world, seed)):
        names = [company_name(number + 1)]
        customer, item = company_name(number // 4), rng.choice(_ITEMS)
        changed = world.first_day + timedelta(weeks=world.weeks // 2)
        texts = []
        if rng.random() < renamed and relation.holds(changed):
            names.append(f"{names[0].split()[0]}tec {number}")
            texts.append((changed, "name", f"Published: {changed}\n\n{names[0]} is now called "
                                           f"{names[1]}. The company itself is unchanged.\n"))
        for claim in relation.claims:
            day = date.fromisoformat(claim["published_at"])
            name = names[-1] if day > changed else names[0]
            texts.append((day, claim["doc_id"], write_report(claim, name, customer, item)))
        for day, label, text in texts:
            week = world.first_day + timedelta(weeks=max(0, -(-(day - world.first_day).days // 7)))
            path = folder / "weeks" / week.isoformat() / f"{relation.key}-{label}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            count += 1
        truth.append({"supplier_names": names, "customer": customer, "item": item,
                      "first_reported": min((c["published_at"] for c in relation.claims), default=None),
                      "periods": [
            [start.isoformat(), end.isoformat() if end else None] for start, end in relation.spells]})
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "truth.json").write_text(json.dumps(
        {"synthetic": True, "seed": seed, "relations": truth}, indent=1), encoding="utf-8")
    return count
