"""What is supplied, and whether supply is paused or reduced.

The state of a relation and the state of each product are kept apart. The end of one
product closes that product only. When every known product has ended but nobody said that
the whole relation has, the relation is uncertain.
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timezone
from typing import Any, Iterable, Optional

from .temporal import CLOSED, OPEN, _Claim, contains_name, supply_state, text_of

CHANGES = ("paused", "reduced")
_FILLER = frozenset("a an the its their new of for and or to in with other various".split())


def _words(item: Any) -> frozenset[str]:
    """Words that identify a product: "the battery cells" and "battery cell" are the same."""
    words = re.findall(r"[^\W_]+", text_of(item).casefold())
    return frozenset(
        word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word
        for word in words if word not in _FILLER)


def settle_item(extracted: Any, judged: Any, sentence: str) -> Optional[str]:
    """The product both models read in the sentence, in the more exact of the two wordings."""
    sentence = " ".join(sentence.split()).casefold()
    items = [" ".join(text_of(item).split()) for item in (extracted, judged)]
    if not all(_words(item) and contains_name(sentence, item.casefold()) for item in items):
        return None
    one, two = map(_words, items)
    if not (one <= two or two <= one):
        return None
    return items[0] if len(one) >= len(two) else items[1]


def read_change(value: Any) -> Optional[str]:
    text = text_of(value).casefold()
    return text if text in CHANGES else None


def _group_items(items: Iterable[str]) -> dict[str, str]:
    """Item -> name of its product. "Cells" joins "battery cells" only if nothing else fits."""
    by_words: dict[frozenset[str], str] = {}
    for item in sorted(set(items), key=lambda text: (len(text), text)):
        by_words.setdefault(_words(item), item)
    names = {}
    for item in items:
        words = _words(item)
        wider = [other for other in by_words if words < other]
        # Of "cells", "battery cells" and "lithium battery cells" the last one says it all.
        longest = [other for other in wider if not any(other < more for more in wider)]
        names[item] = by_words[longest[0] if len(longest) == 1 else words]
    return names


def _change(claims: list[_Claim]) -> tuple[Optional[str], Optional[str]]:
    """The last reported pause or reduction, unless normal supply was reported after it."""
    changed = [claim for claim in claims if claim.change]
    if not changed:
        return None, None
    last = max(changed, key=lambda claim: (claim.published or date.min, claim.change))
    for claim in claims:
        if claim.change or claim.status not in OPEN or not claim.published:
            continue
        since = last.published or date.min
        # "Stopped in May and has now resumed" stands in one report.
        if claim.published > since or (claim.published == since and claim.status == "renewed"):
            return None, None
    return last.change, last.change_date


def relation_state(rows: Iterable[dict[str, Any]], as_of: Optional[date] = None) -> dict[str, Any]:
    """:func:`supply_state` of the relation, with its products and its last change."""
    as_of = as_of or datetime.now(timezone.utc).date()
    rows = list(rows)
    state = supply_state(rows, as_of)
    pairs = [(row, claim) for row in rows
             if (claim := _Claim(row, as_of)).known_on is None or claim.known_on <= as_of]
    products = _product_states(pairs, as_of)

    ended = [product for product in products if product["state"] == "ended"]
    if state["supply_state"] == "active" and products and len(ended) == len(products):
        closed_on = max((claim.published for _, claim in pairs
                         if claim.status == "ended" and claim.published), default=None)
        # Newer news of supply keeps the relation active, even without naming a product.
        if closed_on is None or not any(
                claim.status in OPEN and claim.published and claim.published > closed_on
                for _, claim in pairs):
            state.update(supply_state="uncertain", state_reason="all_known_products_ended",
                         start_date=None, needs_review=True)

    change = change_date = None
    if state["supply_state"] in ("active", "ending"):
        change, change_date = _change([
            claim for _, claim in pairs if not (claim.change and claim.scope in ("part", "product"))])
        # Every known product is paused: so is the relation.
        if change is None and products and all(p["change"] == "paused" for p in products):
            change, change_date = "paused", max(
                (p["change_date"] for p in products if p["change_date"]), default=None)
    return {
        **state, "change": change, "change_date": change_date,
        "products": json.dumps(products, ensure_ascii=False) if products else None,
    }


def _product_states(pairs: list[tuple[dict[str, Any], _Claim]], as_of: date) -> list[dict[str, Any]]:
    items = [item for row, _ in pairs if (item := text_of(row.get("supplied_item"))) and _words(item)]
    names = _group_items(items)
    result = []
    for name in sorted(set(names.values())):
        chosen = []
        for row, claim in pairs:
            if names.get(text_of(row.get("supplied_item"))) == name:
                # What is said about the whole product is whole here.
                chosen.append({**row, "judged_scope": "relation"} if claim.scope == "product" else row)
            elif claim.whole and claim.status in CLOSED | {"planned_end"}:
                chosen.append(row)      # the end of the relation is the end of each product
        state = supply_state(chosen, as_of)
        change, change_date = _change([_Claim(row, as_of) for row in chosen])
        running = state["supply_state"] in ("active", "ending")
        result.append({
            "product": name, "state": state["supply_state"], "start_date": state["start_date"],
            "end_date": state["end_date"], "last_confirmed": state["last_confirmed"],
            "change": change if running else None, "change_date": change_date if running else None,
        })
    return result
