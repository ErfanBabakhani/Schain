"""The labelled texts with invented company names: does a model read the text, or remember?

    PYTHONPATH=. python scripts/rename_texts.py --texts TEXTS --output outputs/renamed

"CATL supplies BMW" may be answered from memory. If the scores fall when every labelled
company has an invented name, the model used what it knew. The idea follows CovEReD (see
docs/SOURCES.md); the names and the rules are our own. Texts and labels are changed by the same
replacements, so the labels stay valid. What can still give a company away are its products,
its places and the names of companies that are not labelled.

The result contains the texts of the articles: keep it in the ignored ``outputs/`` folder.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from schain.documents import load_document
from schain.validation.labelled import load_labels, products

ROOT = Path(__file__).resolve().parents[1]
_LEGAL = re.compile(r"(?:,?\s+(?:Co|Corp|Inc|Ltd|Limited|Company|Corporation|GmbH|ASA)\.?)+$")
_START = "Bal Cor Del Fen Gar Hol Jor Kel Lun Mar Nor Pel Quen Rul Sar Tol Ur Vel Wex Yor Zan".split()
_MIDDLE = "a e i o u ami ela ino oru uda".split()
_END = "bex dra fant gorn kind lith mond nex phor quist rith stad tern vix wick zor".split()


def invented_names(taken: str, seed: int = 0) -> Iterator[str]:
    """Words that stand nowhere in the texts, always in the same order."""
    words = [start + middle + end for start in _START for middle in _MIDDLE for end in _END]
    random.Random(seed).shuffle(words)
    taken = taken.casefold()
    return (word for word in words if word.casefold() not in taken)


def _short(word: str, used: set[str]) -> str:
    """A made-up abbreviation, for "GM" or "CATL"."""
    letters = [letter for letter in word.upper() if letter not in "AEIOU"]
    letters += [letter for letter in "XQZKWJ" if letter not in letters]
    for end in range(3, len(letters) + 1):
        if (short := "".join(letters[:2] + [letters[end - 1]])) not in used:
            used.add(short)
            return short
    raise ValueError(f"no abbreviation left for {word}")


def _holds(name: str, part: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(part)}(?!\w)", name) is not None


def replacements(
    entities: dict[str, dict[str, Any]], taken: str, local: Optional[dict[str, set[str]]] = None,
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Old name -> invented name. The forms of one name keep their relation: "Talon Metals" and
    "Talon" become "Velamond Metals" and "Velamond".

    ``local`` are short names that mean this company in some documents only. "Volvo" is the car
    maker in one text and the truck maker in another, so "Volvo Cars" and "Volvo Group" get
    different words, and the second table says for each company what its short name becomes."""
    fresh, used, table = invented_names(taken), set(), {}
    short_names: dict[str, dict[str, str]] = {}

    def invent(stem: str, word: str) -> str:
        return _short(word, used) if len(stem) <= 5 and stem.upper() == stem else word

    for key, entity in entities.items():
        names, short = [entity["name"], *(entity.get("aliases") or [])], (local or {}).get(key, set())
        stems = sorted({_LEGAL.sub("", name) for name in [*names, *short]}, key=lambda name: (len(name), name))
        word, mine, spelled = next(fresh), {}, False
        for stem in stems:
            if inner := next((old for old in mine if _holds(stem, old)), None):
                # A longer form. It is replaced through its short form, unless that is a local one.
                if inner in short:
                    table[stem] = re.sub(rf"(?<!\w){re.escape(inner)}(?!\w)", mine[inner], stem)
                continue
            if any(_holds(stem, old) for old in table):
                continue        # it contains the name of another company
            mine[stem] = invent(stem, word)
            if mine[stem] == word:
                # A second, unlike name of the same company ("Sunwoda" and "Xinwangda").
                mine[stem], spelled = (next(fresh) if spelled else word), True
            if stem not in short:
                table[stem] = mine[stem]
        short_names[key] = {stem: mine[stem] for stem in short}
    # A short name may also stand where the labels say nothing about it.
    for name in sorted({name for names in short_names.values() for name in names}):
        short_names.setdefault("", {})[name] = invent(name, next(fresh))
    return table, short_names


def replacer(table: dict[str, str]) -> Callable[[Any], str]:
    forms = {**{old.upper(): new.upper() for old, new in table.items() if len(old) > 3}, **table}
    pattern = re.compile(r"(?<![\w&])(?:" + "|".join(
        re.escape(old) for old in sorted(forms, key=lambda name: (-len(name), name))) + r")(?![\w&])", re.I)
    # "Ssangyong" for "SsangYong"; a short or a lower-case word may be an ordinary one.
    loose = {old.casefold(): new for old, new in table.items() if len(old) > 4}

    def new_name(match: re.Match[str]) -> str:
        found = match[0]
        return forms.get(found) or (loose.get(found.casefold()) if found[0].isupper() else None) or found
    return lambda text: pattern.sub(new_name, str(text or ""))


def rename(
    labels: dict[str, Any], texts: dict[str, str],
) -> tuple[dict[str, Any], dict[str, str], dict[str, dict[str, str]]]:
    """New labels, new texts by label, and the table of names of each text."""
    everything = "\n".join(texts.values()) + json.dumps(labels, ensure_ascii=False)
    known = {name for entity in labels["entities"].values()
             for name in [entity["name"], *(entity.get("aliases") or [])]}
    local: dict[str, set[str]] = {}
    for document in labels["documents"]:
        for name, key in (document.get("names") or {}).items():
            if name not in known:
                local.setdefault(key, set()).add(name)
    table, short_names = replacements(labels["entities"], everything, local)
    change, tables = replacer(table), {}
    for document in labels["documents"]:
        meant = {name: short_names[key][name] for name, key in (document.get("names") or {}).items()
                 if name in short_names[key]}
        tables[document["label"]] = {**table, **short_names.get("", {}), **meant}

    entities = {}
    for key, entity in labels["entities"].items():
        names = list(dict.fromkeys(change(name) for name in [entity["name"], *(entity.get("aliases") or [])]))
        entities[key] = {"name": names[0], "aliases": names[1:]}
    documents, renamed = [], {}
    for document in labels["documents"]:
        here = replacer(tables[document["label"]])
        renamed[document["label"]] = here(texts[document["label"]])
        new = {key: value for key, value in document.items() if key not in ("url", "text_sha256")}
        new["title"] = here(document.get("title"))
        new["relations"] = [{**relation, "events": [
            {**event, "evidence": [here(sentence) for sentence in event.get("evidence") or []],
             **({"product": [here(name) for name in products(event)]} if event.get("product") else {})}
            for event in relation.get("events") or []]} for relation in document.get("relations") or []]
        if document.get("names"):
            new["names"] = {here(name): key for name, key in document["names"].items()}
        documents.append(new)
    return ({**labels, "entities": entities, "documents": documents,
             "note": "Invented company names, made by scripts/rename_texts.py."}, renamed, tables)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--texts", type=Path, required=True, help="the labelled texts, w01.txt and so on")
    parser.add_argument("--labels", type=Path, default=ROOT / "examples/labels/labels.json")
    parser.add_argument("--output", type=Path, default=Path("outputs/renamed"))
    args = parser.parse_args(argv)

    labels = load_labels(args.labels)
    texts = {document["label"]: (args.texts / f"{document['label']}.txt").read_text(encoding="utf-8")
             for document in labels["documents"]}
    labels, texts, tables = rename(labels, texts)
    folder = args.output / "texts"
    folder.mkdir(parents=True, exist_ok=True)
    lost = 0
    for document in labels["documents"]:
        path = folder / f"{document['label']}.txt"
        path.write_text(texts[document["label"]], encoding="utf-8", newline="\n")
        loaded = load_document(path)
        document["doc_id"] = loaded["doc_id"]
        text = " ".join(loaded["text"].split())
        lost += sum(" ".join(sentence.split()) not in text for relation in document["relations"]
                    for event in relation.get("events") or [] for sentence in event["evidence"])
    if lost:
        raise SystemExit(f"{lost} evidence sentence(s) are not in the new texts; nothing was written for them")
    (args.output / "labels.json").write_text(
        json.dumps(labels, indent=1, ensure_ascii=False), encoding="utf-8")
    (args.output / "names.json").write_text(json.dumps(tables, indent=1, ensure_ascii=False), encoding="utf-8")
    left = [f"{label}: {old}" for label, table in tables.items() for old in table
            if re.search(rf"(?<![\w&]){re.escape(old)}(?![\w&])", texts[label], re.I if len(old) > 3 else 0)]
    print(f"names replaced in {len(texts)} texts; {len(left)} place(s) where an old name is left")
    for place in left:
        print(f"  {place}")
    load_labels(args.output / "labels.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
