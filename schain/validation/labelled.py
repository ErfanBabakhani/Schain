"""Score a run against documents labelled by hand (docs/ANNOTATION_GUIDE.md).

Entities, relations, events and evidence are matched separately, so that a wrong date does
not hide a right relation. Names count as the same company only if the label file lists
them, and that list is fixed before any output is seen.
"""
from __future__ import annotations

import calendar
import json
import random
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from scipy.optimize import linear_sum_assignment

from ..kg.products import CHANGES, _words
from ..kg.temporal import SUPPLY_STATES, SUPPLY_STATUSES, parse_event_date, text_of
from ..names import normalization_key

SCOPES = ("whole", "part", "unknown")
SPLITS = ("tune", "test")


def _plain(text: Any) -> str:
    text = str(text or "").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return " ".join(text.split()).casefold()


def _label_period(text: Any) -> Optional[tuple[date, date]]:
    """A date in a label. Unlike in running text, 2026-03 is always a month here."""
    if month := re.fullmatch(r"(\d{4})-(0[1-9]|1[0-2])", str(text or "")):
        year, number = int(month[1]), int(month[2])
        return date(year, number, 1), date(year, number, calendar.monthrange(year, number)[1])
    return parse_event_date(text)


def products(event: dict[str, Any]) -> list[str]:
    """The labelled product. Sentences about one event may word it differently, then it is a list."""
    named = event.get("product") or []
    return [named] if isinstance(named, str) else list(named)


def load_labels(source: Any) -> dict[str, Any]:
    """Read and check a label file; a mistake in the labels is an error, never skipped."""
    labels = json.loads(Path(source).read_text(encoding="utf-8")) if isinstance(source, (str, Path)) else source
    problems: list[str] = []
    entities = labels.get("entities") or {}
    owner: dict[str, str] = {}
    for key, entity in entities.items():
        for name in [entity.get("name"), *(entity.get("aliases") or [])]:
            if owner.setdefault(normalization_key(str(name or "")), key) != key:
                problems.append(f"the name {name!r} belongs to {owner[normalization_key(name)]} and {key}")
    seen: set[str] = set()
    groups: dict[str, str] = {}
    for document in labels.get("documents") or []:
        doc = document.get("doc_id")
        if not doc or doc in seen:
            problems.append(f"document id {doc!r} is missing or used twice")
        seen.add(doc)
        split, group = document.get("split", "test"), document.get("event_group") or doc
        if split not in SPLITS:
            problems.append(f"{doc}: unknown split {split!r}")
        if groups.setdefault(group, split) != split:
            problems.append(f"{doc}: event group {group!r} is in both splits")
        problems += [f"{doc}: the name {name!r} stands for the unknown entity {key!r}"
                     for name, key in (document.get("names") or {}).items() if key not in entities]
        if not isinstance(document.get("relations"), list):
            problems.append(f"{doc}: 'relations' must be a list, empty when there is none")
            continue
        pairs = set()
        for relation in document["relations"]:
            pair = tuple(relation.get(side) for side in ("supplier", "customer"))
            where = f"{doc}: {pair[0]} -> {pair[1]}"
            if pair in pairs:
                problems.append(f"{where} is listed twice")
            pairs.add(pair)
            problems += [f"{where}: unknown entity {side!r}" for side in pair if side not in entities]
            if relation.get("state") not in SUPPLY_STATES:
                problems.append(f"{where}: unknown state {relation.get('state')!r}")
            if not relation.get("events"):
                problems.append(f"{where}: needs at least one event")
            for event in relation.get("events") or []:
                if event.get("status") not in SUPPLY_STATUSES:
                    problems.append(f"{where}: unknown status {event.get('status')!r}")
                if event.get("scope", "whole") not in SCOPES:
                    problems.append(f"{where}: unknown scope {event.get('scope')!r}")
                if event.get("date") and _label_period(event["date"]) is None:
                    problems.append(f"{where}: unreadable date {event['date']!r}")
                problems += [f"{where}: the product {name!r} is in none of the sentences"
                             for name in products(event) if not any(
                                 _words(name) <= _words(quote) for quote in event.get("evidence") or [])]
                if not event.get("evidence"):
                    problems.append(f"{where}: an event without evidence")
                text = document.get("text")
                problems += [f"{where}: evidence not in the text: {quote[:60]!r}"
                             for quote in event.get("evidence") or []
                             if text and _plain(quote) not in _plain(text)]
    for row in labels.get("timelines") or []:
        if row.get("state") not in SUPPLY_STATES or not {row.get("supplier"), row.get("customer")} <= set(entities):
            problems.append(f"timeline {row.get('supplier')} -> {row.get('customer')}: unknown state or entity")
    if not seen:
        problems.append("no documents")
    if problems:
        raise ValueError("label file has mistakes:\n- " + "\n- ".join(problems[:40]))
    return {**labels, "_owner": owner}


def _rates(right: int, found: int, wanted: int) -> dict[str, Any]:
    precision = right / found if found else None
    recall = right / wanted if wanted else None
    return {"right": right, "found": found, "wanted": wanted, "precision": precision, "recall": recall,
            "f1": 2 * right / (found + wanted) if found + wanted else None}


def _overlap(one: str, two: str) -> bool:
    """Whether one text is a real part of the other; two or three shared words are not."""
    one, two = sorted((_plain(one), _plain(two)), key=len)
    return bool(one) and one in two and (one == two or len(one.split()) >= 4)


def _same_period(gold: dict[str, Any], fact: dict[str, Any]) -> Optional[bool]:
    """Whether the two dates can be the same; None when one of them is missing."""
    period, other = _label_period(gold.get("date")), _fact_period(fact)
    return bool(period[0] <= other[1] and other[0] <= period[1]) if period and other else None


def _pair_events(
    wanted: list[dict[str, Any]], found: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """One found event for each labelled one: as many right statuses as possible, then as many
    shared sentences, then as many dates that agree.

    Two events are compared only if they can be shown to be the same one: they share a
    sentence, or they have one status and dates that agree. A label lists every sentence that
    proves it, so "it ended", read in another sentence, may be the end of another contract.
    """
    found = sorted(found, key=lambda fact: (*_identity(fact), text_of(fact.get("evidence"))))
    # Each count outweighs all counts after it.
    step = min(len(wanted), len(found)) + 1
    weights = []
    for gold in wanted:
        row = []
        for fact in found:
            status = gold["status"] == fact.get("supply_status")
            sentence = any(_overlap(quote, fact.get("evidence")) for quote in gold["evidence"])
            dates = _same_period(gold, fact) is True
            row.append(status * step ** 2 + sentence * step + dates if sentence or (status and dates) else 0)
        weights.append(row)
    if not found:
        return []
    return [(wanted[i], found[j]) for i, j in zip(*linear_sum_assignment(weights, maximize=True))
            if weights[i][j]]


def _identity(fact: dict[str, Any]) -> tuple:
    """Two sentences about one event are one event; what differs here makes it another one."""
    return tuple(text_of(fact.get(field)) for field in (
        "supply_status", "event_start", "event_end", "supplied_item", "judged_scope", "change"))


def _fact_period(fact: dict[str, Any]) -> Optional[tuple[date, date]]:
    start, end = text_of(fact.get("event_start")), text_of(fact.get("event_end"))
    return (date.fromisoformat(start[:10]), date.fromisoformat((end or start)[:10])) if start else None


def _b_cubed(names: dict[str, tuple[str, str]]) -> dict[str, Any]:
    """B-cubed (Bagga and Baldwin 1998) over the names a run used for labelled companies."""
    if not names:
        return {"names": 0, "precision": None, "recall": None}
    by_id, by_gold = defaultdict(set), defaultdict(set)
    for name, (found, gold) in names.items():
        by_id[found].add(name)
        by_gold[gold].add(name)
    precision = recall = 0.0
    for name, (found, gold) in names.items():
        both = len(by_id[found] & by_gold[gold])
        precision += both / len(by_id[found])
        recall += both / len(by_gold[gold])
    return {"names": len(names), "precision": precision / len(names), "recall": recall / len(names)}


def _names_in(document: dict[str, Any], labels: dict[str, Any]) -> Callable[[dict[str, Any], str], Optional[str]]:
    """Which labelled company a side of a fact of this document is.

    A short name can mean another company in one document: "Volvo" is a car maker or a truck maker.
    """
    owner = {**labels["_owner"], **{
        normalization_key(name): key for name, key in (document.get("names") or {}).items()}}
    return lambda fact, side: next((owner[key] for name in (fact.get(f"{side}_mention"), fact.get(f"{side}_name"))
                                    if (key := normalization_key(text_of(name))) in owner), None)


def _count(document: dict[str, Any], facts: list[dict[str, Any]], labels: dict[str, Any]) -> dict[str, Any]:
    """Everything one document adds to the totals."""
    company = _names_in(document, labels)
    counts: Counter = Counter()
    names, open_points = {}, []

    def entity(fact: dict[str, Any], side: str) -> str:
        gold = company(fact, side)
        if gold is None:
            return f"?{text_of(fact.get(f'{side}_name'))}"
        name = text_of(fact.get(f"{side}_mention")) or text_of(fact.get(f"{side}_name"))
        names[f"{name}|{gold}"] = (str(fact.get(f"{side}_id")), gold)
        return gold

    found: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for fact in facts:
        if fact.get("relation") == "suppliesTo":
            found[entity(fact, "subject"), entity(fact, "object")].append(fact)
    wanted = {(row["supplier"], row["customer"]): row for row in document["relations"]}
    # Where the labeller was in doubt, neither answer is counted.
    for pair in [pair for pair, row in wanted.items() if row.get("doubt")]:
        counts["doubtful"] += 1
        counts["doubtful_found"] += bool(found.pop(pair, None))
        del wanted[pair]
    matched = set(found) & set(wanted)
    counts.update(relation_right=len(matched), relation_found=len(found), relation_wanted=len(wanted),
                  relation_reversed=sum((b, a) in wanted and (a, b) not in wanted for a, b in found))
    for pair in set(found) - matched:
        open_points.append({"doc_id": document["doc_id"], "kind": "extra relation", "pair": list(pair),
                            "evidence": found[pair][0].get("evidence")})
    for pair in set(wanted) - matched:
        open_points.append({"doc_id": document["doc_id"], "kind": "missed relation", "pair": list(pair)})
    for row in wanted.values():
        for event in row["events"]:
            _count_one(counts, "wanted", event["status"], " ".join(products(event)), event.get("change"))
            counts["scopes_wanted"] += bool(event["status"] in _ENDINGS and event.get("scope"))
            counts["dates_wanted"] += bool(event.get("date"))
    for pair in set(found) - matched:
        for fact in {_identity(fact): fact for fact in found[pair]}.values():
            _count_one(counts, "found", fact.get("supply_status"), fact.get("supplied_item"), fact.get("change"))
    for pair in matched:
        events = wanted[pair]["events"]
        paired = _pair_events(events, found[pair])
        # What is left over is one more event only if it differs from those already counted.
        matched_facts = [fact for _, fact in paired]
        counted = {_identity(fact) for fact in matched_facts}
        facts_here = matched_facts + list({
            _identity(fact): fact for fact in found[pair] if _identity(fact) not in counted}.values())
        counts["events_of_found"] += len(events)
        for fact in facts_here:
            _count_one(counts, "found", fact.get("supply_status"), fact.get("supplied_item"), fact.get("change"))
        for event, fact in paired:
            # The sentence names no product, so one taken from elsewhere is neither right nor wrong.
            if not event.get("product") and _words(fact.get("supplied_item")):
                counts.update(product_found=-1, product_not_labelled=1)
        left = [fact for fact in found[pair] if not any(fact is other for other in matched_facts)]
        for event in events:
            # Perhaps right, but read in a sentence that the label does not list: a person decides.
            other = next((fact for fact in left if fact.get("supply_status") == event["status"]
                          and _same_period(event, fact) is not False), None)
            if other and not any(event is gold for gold, _ in paired):
                counts["same_status_other_sentence"] += 1
                open_points.append({"doc_id": document["doc_id"], "kind": "right status in another sentence",
                                    "pair": list(pair), "evidence": other.get("evidence")})
        for event, fact in paired:
            same = event["status"] == fact.get("supply_status")
            counts["events_paired"] += 1
            counts["status_right"] += same
            if same:
                counts[f"status:{event['status']}:right"] += 1
                _count_details(event, fact, counts)
            else:
                counts[f"confused:{event['status']}>{fact.get('supply_status')}"] += 1
            listed = any(_overlap(quote, fact.get("evidence")) for quote in event["evidence"])
            counts["evidence_listed"] += listed
            if not listed:
                open_points.append({"doc_id": document["doc_id"], "kind": "evidence to check by hand",
                                    "pair": list(pair), "evidence": fact.get("evidence")})
            period, other = _label_period(event.get("date")), _fact_period(fact)
            if period or other:
                counts["dates"] += 1
                counts["date_same"] += period == other
                counts["date_agrees"] += bool(
                    period and other and period[0] <= other[1] and other[0] <= period[1])
                counts["date_missed"] += bool(period and not other)
                counts["date_invented"] += bool(other and not period)
                # Days off make sense only when both name a day.
                if period and other and period[0] == period[1] and other[0] == other[1]:
                    counts["day_pairs"] += 1
                    counts["days_off"] += abs((period[0] - other[0]).days)
    return {"counts": counts, "names": names, "open": open_points}


_ENDINGS = ("ended", "planned_end")


def _count_one(counts: Counter, side: str, status: Any, product: Any, change: Any) -> None:
    """One labelled ("wanted") or found event, whether it has a partner or not."""
    counts[f"status:{status}:{side}"] += 1
    counts[f"events_{side}"] += 1
    counts[f"product_{side}"] += bool(_words(product))
    counts[f"change_{side}"] += text_of(change) in CHANGES


def _count_details(event: dict[str, Any], fact: dict[str, Any], counts: Counter) -> None:
    """Scope, product and change of an event whose status was read correctly."""
    if event["status"] in _ENDINGS and event.get("scope"):
        scope = {"relation": "whole", "product": "part"}.get(
            text_of(fact.get("judged_scope")), text_of(fact.get("judged_scope")))
        counts["scopes"] += 1
        counts["scope_right"] += scope == event["scope"]
        counts["scope_too_wide"] += scope == "whole" != event["scope"]
    gold, read = [_words(name) for name in products(event)], _words(fact.get("supplied_item"))
    if gold:
        counts["products"] += 1
        # As in the graph, "steel" is not "stainless steel". More words than in the label are fine.
        right = any(name <= read for name in gold)
        counts["product_right"] += right
        counts["product_too_general"] += bool(read) and not right and any(read < name for name in gold)
    change = text_of(event.get("change"))
    counts["change_right"] += change in CHANGES and change == text_of(fact.get("change"))


def _totals(parts: Iterable[dict[str, Any]]) -> dict[str, Any]:
    counts: Counter = Counter()
    names: dict[str, tuple[str, str]] = {}
    for part in parts:
        counts.update(part["counts"])
        names.update(part["names"])
    per_status = {
        status: _rates(counts[f"status:{status}:right"], counts[f"status:{status}:found"],
                       counts[f"status:{status}:wanted"]) for status in SUPPLY_STATUSES}
    # A status that is only found, never labelled, counts too: every one of its events is wrong.
    present = [row["f1"] for row in per_status.values() if row["wanted"] or row["found"]]
    right = sum(row["right"] for row in per_status.values())
    stated = sum(row["found"] for row in per_status.values())

    def share(part: str, whole: str) -> Optional[float]:
        return counts[part] / counts[whole] if counts[whole] else None

    return {
        "relations": {**_rates(counts["relation_right"], counts["relation_found"], counts["relation_wanted"]),
                      "reversed": counts["relation_reversed"],
                      "doubtful_left_out": counts["doubtful"], "doubtful_found": counts["doubtful_found"]},
        "names": _b_cubed(names),
        # Over all labelled and all found events, also those of missed and of invented relations.
        "events": {
            # An event that is found as "uncertain", or without a status, is never right. It counts
            # as found, so that nobody gains by not deciding, and has no class of its own below.
            "status": _rates(right, counts["events_found"], counts["events_wanted"]),
            "found_as_uncertain": counts["events_found"] - stated,
            "macro_f1": sum(present) / len(present) if present else None, "per_status": per_status,
            "same_status_in_another_sentence": counts["same_status_other_sentence"],
            "confusions": {key.split(":", 1)[1]: value for key, value in sorted(counts.items())
                           if key.startswith("confused:")}},
        "product": {**_rates(counts["product_right"], counts["product_found"], counts["product_wanted"]),
                    "too_general": counts["product_too_general"],
                    "found_but_not_labelled": counts["product_not_labelled"]},
        "change": _rates(counts["change_right"], counts["change_found"], counts["change_wanted"]),
        "scope": {"labelled": counts["scopes_wanted"], "recall": share("scope_right", "scopes_wanted"),
                  "called_whole_by_mistake": counts["scope_too_wide"]},
        "dates": {"labelled": counts["dates_wanted"], "recall": share("date_agrees", "dates_wanted"),
                  "missed": counts["date_missed"], "invented": counts["date_invented"]},
        # Where the mistakes come from. Each share leaves out what an earlier step missed, so a run
        # that finds less can look better here: never choose a model by these.
        "conditional": {
            "status_f1_without_uncertain": _rates(right, stated, counts["events_wanted"])["f1"],
            "events_of_found_relations": counts["events_of_found"],
            "status_accuracy_if_relation_found": share("status_right", "events_of_found"),
            "events_paired": counts["events_paired"],
            "listed_sentence_if_paired": share("evidence_listed", "events_paired"),
            "product_accuracy_if_status_right": share("product_right", "products"),
            "scope_accuracy_if_status_right": share("scope_right", "scopes"),
            "dates_compared": counts["dates"], "date_same_if_compared": share("date_same", "dates"),
            "date_agrees_if_compared": share("date_agrees", "dates"),
            "exact_days_compared": counts["day_pairs"], "mean_days_off": share("days_off", "day_pairs")},
    }


def _edges_by_pair(
    labels: dict[str, Any], documents: list[dict[str, Any]], facts: dict[str, list[dict[str, Any]]],
    edges: list[dict[str, Any]],
) -> dict[tuple[str, str], str]:
    """The state that the graph gives to each pair of companies, labelled or not.

    A name alone does not say which company an edge means, because "Volvo" is one company in
    one document and another in the next. So an edge is what its facts say in their documents.
    An edge that wrongly joins two companies answers for both.
    """
    def ids(row: dict[str, Any]) -> tuple[str, str]:
        return text_of(row.get("subject_id")), text_of(row.get("object_id"))

    behind: dict[tuple[str, str], Counter] = defaultdict(Counter)
    local: dict[str, set[str]] = defaultdict(set)
    here = {document["doc_id"] for document in documents}
    for document in documents:
        company = _names_in(document, labels)
        for name, key in (document.get("names") or {}).items():
            local[normalization_key(name)].add(key)
        for fact in facts.get(document["doc_id"], []):
            if fact.get("relation") == "suppliesTo":
                behind[ids(fact)][tuple(
                    company(fact, side) or f"?{ids(fact)[number]}"
                    for number, side in enumerate(("subject", "object")))] += 1
    elsewhere = {ids(fact) for doc, rows in facts.items() if doc not in here for fact in rows}

    def by_name(edge: dict[str, Any], side: str) -> str:
        name = normalization_key(text_of(edge.get(f"{side}_name")))
        meant = labels["_owner"].get(name) or (next(iter(local[name])) if len(local[name]) == 1 else None)
        return meant or f"?{text_of(edge.get(f'{side}_name'))}"

    answers: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
    for edge in edges:
        if edge.get("relation") != "suppliesTo" or (ids(edge) not in behind and ids(edge) in elsewhere):
            continue
        pairs = behind.get(ids(edge)) or {(by_name(edge, "subject"), by_name(edge, "object")): 1}
        for pair, count in pairs.items():
            answers[pair].append((count, text_of(edge.get("supply_state"))))
    # A company that was split into two has several edges; the one with the most facts answers.
    return {pair: max(found)[1] for pair, found in answers.items()}


def _states(
    labels: dict[str, Any], documents: list[dict[str, Any]], facts: dict[str, list[dict[str, Any]]],
    edges: list[dict[str, Any]],
) -> dict[str, Any]:
    """The final state of each relation. An answer of "uncertain" is counted on its own.

    A relation that the run did not find counts as a wrong answer; the ``if_found`` numbers
    leave it out. An invented relation that the graph calls ended lowers the ending precision. The state after several documents is taken from ``timelines`` in the label
    file. Without one it is used only if all documents give the same state, because "the
    newest document is right" would be a rule of its own.
    """
    found = _edges_by_pair(labels, documents, facts, edges)
    counts: Counter = Counter()
    stated: dict[tuple[str, str], set[Optional[str]]] = defaultdict(set)
    for document in documents:
        for row in document["relations"]:
            stated[row["supplier"], row["customer"]].add(None if row.get("doubt") else row["state"])
    timelines = {(row["supplier"], row["customer"]): row["state"] for row in labels.get("timelines") or []}
    for pair, states in stated.items():
        state = timelines.get(pair) or (next(iter(states)) if len(states) == 1 else None)
        if state is None:
            counts["unclear"] += 1
            continue
        answer = found.get(pair)
        decided = answer not in (None, "uncertain", "contested")
        counts.update(wanted=1, found=answer is not None, right=answer == state, decided=decided,
                      decided_right=decided and answer == state)
        if state in ("active", "ending") and answer is not None:
            counts.update(running=1, wrongly_ended=answer == "ended")
        if state == "ended":
            counts.update(ended=1, ended_in_graph=answer is not None, ended_found=answer == "ended")
        counts["called_ended"] += answer == "ended"
    for pair in set(found) - set(stated):
        counts.update(invented=1, called_ended=found[pair] == "ended")

    def share(part: str, whole: str) -> Optional[float]:
        return counts[part] / counts[whole] if counts[whole] else None

    return {"relations_wanted": counts["wanted"], "relations_found": counts["found"],
            "relations_invented": counts["invented"],
            "left_out_doubtful_or_documents_disagree": counts["unclear"],
            "accuracy": share("right", "wanted"), "accuracy_if_found": share("right", "found"),
            "coverage": share("decided", "wanted"), "accuracy_when_decided": share("decided_right", "decided"),
            "ending_precision": share("ended_found", "called_ended"),
            "ending_recall": share("ended_found", "ended"),
            "ending_recall_if_found": share("ended_found", "ended_in_graph"),
            "false_ending_rate": share("wrongly_ended", "running")}


_HEADLINES: dict[str, Callable[[dict[str, Any]], Optional[float]]] = {
    "relation_precision": lambda result: result["relations"]["precision"],
    "relation_recall": lambda result: result["relations"]["recall"],
    "relation_f1": lambda result: result["relations"]["f1"],
    "status_f1": lambda result: result["events"]["status"]["f1"],
    "status_macro_f1": lambda result: result["events"]["macro_f1"],
    "ended_precision": lambda result: result["events"]["per_status"]["ended"]["precision"],
    "ended_recall": lambda result: result["events"]["per_status"]["ended"]["recall"],
}


def _intervals(parts: dict[str, list[dict[str, Any]]], repeats: int, seed: int) -> dict[str, Any]:
    """95% bootstrap intervals. Documents about one event are drawn together."""
    rng, groups = random.Random(seed), list(parts.values())
    samples = [_totals(part for group in rng.choices(groups, k=len(groups)) for part in group)
               for _ in range(repeats)]
    intervals = {}
    for name, value in _HEADLINES.items():
        values = sorted(number for sample in samples if (number := value(sample)) is not None)
        if len(values) >= 0.9 * repeats:
            intervals[name] = [values[int(0.025 * (len(values) - 1))], values[round(0.975 * (len(values) - 1))]]
        else:
            intervals[name] = None      # too few cases for an interval
    return intervals


def evaluate_labels(
    source: Any, facts: Any, edges: Any = None, *, split: Optional[str] = None,
    repeats: int = 1000, seed: int = 0,
) -> dict[str, Any]:
    labels = load_labels(source)
    documents = [row for row in labels["documents"] if split in (None, row.get("split", "test"))]
    if not documents:
        raise ValueError(f"no labelled document in split {split!r}")
    rows = facts.to_dict("records") if hasattr(facts, "to_dict") else list(facts)
    by_document = defaultdict(list)
    for row in rows:
        by_document[str(row.get("doc_id"))].append(row)
    parts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    categories: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for document in documents:
        part = _count(document, by_document[document["doc_id"]], labels)
        parts[document.get("event_group") or document["doc_id"]].append(part)
        categories[document.get("category") or "none"].append(part)
    everything = [part for group in parts.values() for part in group]
    result = {
        "evaluation": "labelled_documents", "label_status": labels.get("status", "provisional"),
        "documents": len(documents), "event_groups": len(parts), "split": split or "all",
        **_totals(everything),
        "intervals_95": _intervals(parts, repeats, seed) if repeats else {},
        "per_category": {name: _totals(group)["relations"] for name, group in sorted(categories.items())},
        "to_check": [point for part in everything for point in part["open"]],
    }
    if edges is not None:
        rows = edges.to_dict("records") if hasattr(edges, "to_dict") else list(edges)
        result["states"] = _states(labels, documents, by_document, rows)
    if result["label_status"] != "checked":
        result["warning"] = "The labels are provisional. Do not report these numbers."
    return result


def evaluate_labels_file(path: Path, facts_path: Path, edges_path: Path, **options: Any) -> dict[str, Any]:
    import pandas as pd

    if not facts_path.exists():
        raise FileNotFoundError(f"Prediction facts not found: {facts_path}")
    edges = pd.read_parquet(edges_path) if edges_path.exists() else None
    return evaluate_labels(path, pd.read_parquet(facts_path), edges, **options)
