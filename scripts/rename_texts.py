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
from schain.validation.labelled import load_labels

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


def replacements(entities: dict[str, dict[str, Any]], taken: str) -> dict[str, str]:
    """Old name -> invented name. The forms of one name keep their relation: "Talon Metals" and
    "Talon" become "Velamond Metals" and "Velamond"."""
    fresh, used, table = invented_names(taken), set(), {}
    for entity in entities.values():
        names = [entity["name"], *(entity.get("aliases") or [])]
        stems = sorted({_LEGAL.sub("", name) for name in names}, key=lambda name: (len(name), name))
        word = next(fresh)
        spelled = False
        for stem in stems:
            if any(re.search(rf"(?<!\w){re.escape(old)}(?!\w)", stem) for old in table):
                continue        # a longer form of a name that is replaced already
            if len(stem) <= 5 and stem.upper() == stem:
                table[stem] = _short(word, used)
            else:
                # A second, unlike name of the same company ("Sunwoda" and "Xinwangda").
                table[stem], spelled = (next(fresh) if spelled else word), True
    return table


def replacer(table: dict[str, str]) -> Callable[[Any], str]:
    forms = {**{old.upper(): new.upper() for old, new in table.items() if len(old) > 3}, **table}
    pattern = re.compile(r"(?<![\w&])(?:" + "|".join(
        re.escape(old) for old in sorted(forms, key=lambda name: (-len(name), name))) + r")(?![\w&])")
    return lambda text: pattern.sub(lambda match: forms[match[0]], str(text or ""))


def rename(labels: dict[str, Any], texts: dict[str, str]) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    """New labels, new texts by label, and the table of names."""
    everything = "\n".join(texts.values()) + json.dumps(labels, ensure_ascii=False)
    table = replacements(labels["entities"], everything)
    change = replacer(table)

    def walk(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: walk(item) for key, item in value.items()}
        return [walk(item) for item in value] if isinstance(value, list) else (
            change(value) if isinstance(value, str) else value)

    entities = {}
    for key, entity in labels["entities"].items():
        names = list(dict.fromkeys(change(name) for name in [entity["name"], *(entity.get("aliases") or [])]))
        entities[key] = {"name": names[0], "aliases": names[1:]}
    documents = []
    for document in labels["documents"]:
        new = {key: value for key, value in document.items() if key not in ("url", "text_sha256")}
        new["title"] = change(document.get("title"))
        new["relations"] = [{**relation, "events": [
            {**event, "evidence": walk(event.get("evidence") or []),
             **({"product": change(event["product"])} if event.get("product") else {})}
            for event in relation.get("events") or []]} for relation in document.get("relations") or []]
        if document.get("names"):
            new["names"] = walk(document["names"])
        documents.append(new)
    return ({**labels, "entities": entities, "documents": documents,
             "note": "Invented company names, made by scripts/rename_texts.py."},
            {label: change(text) for label, text in texts.items()}, table)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--texts", type=Path, required=True, help="the labelled texts, w01.txt and so on")
    parser.add_argument("--labels", type=Path, default=ROOT / "examples/labels/labels.json")
    parser.add_argument("--output", type=Path, default=Path("outputs/renamed"))
    args = parser.parse_args(argv)

    labels = load_labels(args.labels)
    texts = {document["label"]: (args.texts / f"{document['label']}.txt").read_text(encoding="utf-8")
             for document in labels["documents"]}
    labels, texts, table = rename(labels, texts)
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
    (args.output / "names.json").write_text(json.dumps(table, indent=1, ensure_ascii=False), encoding="utf-8")
    left = sum(bool(re.search(rf"(?<!\w){re.escape(old)}(?!\w)", text, re.I))
               for old in table if len(old) > 3 for text in texts.values())
    print(f"{len(table)} names replaced in {len(texts)} texts; {left} place(s) where an old name is left")
    load_labels(args.output / "labels.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
