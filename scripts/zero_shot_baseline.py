"""A baseline without SChain's checks: one zero-shot prompt, then the names are merged.

    PYTHONPATH=. python scripts/zero_shot_baseline.py --config CONFIG --input TEXTS

It follows the method of AlMahri, Xu and Brintrup (arXiv:2408.07705): entity types and relations
are described without an example of a solved text, and a second prompt numbers the names so that
two forms of one company get one number. Like their graph it is static, so every relation is
active. There is no evidence sentence, no second model and no rule. The wording of both prompts
is our own, because theirs may not be changed (CC BY-NC-ND); their results came from GPT-4 and
cannot be compared with the numbers of this script. So it is inspired by their method and does
not repeat it: they merge the names of every type of entity, here only the two sides of a supply
relation are merged, because nothing else is scored.

The facts are written where the config stores them, so ``evaluate`` reads them like any run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from schain.checkpoint import atomic_write_json, atomic_write_parquet
from schain.config import load_config, storage_path
from schain.documents import load_document
from schain.llm.adjudication import _parse_object
from schain.names import normalization_key

EXTRACT = """\
Build a supply chain knowledge graph from the text below. Return JSON only.

Entities. Find every entity of these types:
1. Company: a business, such as a car maker, a parts maker or a trader.
2. Location: a country, a region or a city.
3. Material: a raw or processed material, such as lithium, steel or graphite.
4. Product: something that is made and sold, such as a battery, a seat or a car model.
5. Mine: a place where a raw material is extracted.
6. Person: a named person.

Relationships. Find every relationship of these types between the entities:
1. suppliesTo: a company supplies, delivers or sells to another company, or is its supplier.
2. produces: a company or a mine makes, manufactures or extracts a product or a material.
3. locatedIn: a company or a mine is, operates or has its seat in a location.
4. owns: a company owns or holds a company or a mine.

Write each entity once, with its name as in the text. In suppliesTo the supplier is the source.

{{"entities": [{{"name": "", "type": ""}}],
 "relationships": [{{"source": "", "type": "", "target": ""}}]}}

Text:
{text}
"""

MERGE = """\
You are an expert in the names of companies. Give every name below a number. Names of the same
company get the same number, names of different companies get different numbers.
Return JSON only: {{"names": [{{"name": "", "number": 1}}]}}

Names:
{names}
"""
MAX_CHARACTERS = 24_000         # longer texts are read in parts
NAMES_PER_CALL = 80


def _ask(llm: Any, prompt: str, field: str, cache: Path) -> dict[str, Any]:
    model = getattr(llm, "model_name", "")
    path = cache / f"{hashlib.sha256(f'{model}|{prompt}'.encode()).hexdigest()[:20]}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    raw = llm.invoke(prompt).content
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".txt").write_text(f"{prompt}\n\n=== answer ===\n{raw}", encoding="utf-8")
    answer = _parse_object(raw)
    if not isinstance(answer.get(field), list):
        raise ValueError(f"no list {field!r} in the answer")
    atomic_write_json(path, answer)
    return answer


def _parts(text: str) -> list[str]:
    parts = [""]
    for paragraph in text.split("\n"):
        if parts[-1] and len(parts[-1]) + len(paragraph) > MAX_CHARACTERS:
            parts.append("")
        parts[-1] += paragraph + "\n"
    return parts


def merged_names(llm: Any, names: list[str], cache: Path) -> dict[str, str]:
    """Name -> id. Names that the model leaves out stay on their own."""
    ids = {name: f"company:{normalization_key(name)}" for name in names}
    for start in range(0, len(names), NAMES_PER_CALL):
        batch = names[start:start + NAMES_PER_CALL]
        first: dict[str, str] = {}
        for row in _ask(llm, MERGE.format(names="\n".join(batch)), "names", cache)["names"]:
            name = str(row.get("name") or "") if isinstance(row, dict) else ""
            if name in batch and row.get("number") is not None:
                ids[name] = first.setdefault(str(row["number"]), ids[name])
    return ids


def _pairs(answer: dict[str, Any]) -> set[tuple[str, str]]:
    """Supplier and customer, unless the model itself says that one of them is no company."""
    entities = [row for row in answer.get("entities") or [] if isinstance(row, dict)]
    companies = {normalization_key(str(row.get("name") or "")) for row in entities
                 if str(row.get("type") or "").strip().casefold() == "company"}
    others = {normalization_key(str(row.get("name") or "")) for row in entities} - companies
    pairs = {(str(row.get("source") or "").strip(), str(row.get("target") or "").strip())
             for row in answer["relationships"] if isinstance(row, dict) and row.get("type") == "suppliesTo"}
    return {pair for pair in pairs if not {normalization_key(name) for name in pair} & others}


def run(llm: Any, texts: list[Path], cache: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Facts, edges and the texts whose answer could not be read. Any other error stops the run."""
    rows, failed = [], []
    for path in texts:
        document = load_document(path)
        try:
            answers = [_ask(llm, EXTRACT.format(text=part), "relationships", cache)
                       for part in _parts(document["text"])]
        except ValueError as error:
            print(f"failed: {path.name}: {error}")
            failed.append(path.name)
            continue
        pairs = set().union(*map(_pairs, answers))
        rows += [{"doc_id": document["doc_id"], "relation": "suppliesTo", "subject_name": supplier,
                  "object_name": customer, "supply_status": "active", "evidence": "",
                  "published_at": document.get("published_at")}
                 for supplier, customer in sorted(pairs) if supplier and customer and supplier != customer]
    columns = ["doc_id", "relation", "subject_name", "object_name", "supply_status", "evidence", "published_at"]
    facts = pd.DataFrame(rows, columns=columns)
    names = sorted({*facts["subject_name"], *facts["object_name"]})
    ids = merged_names(llm, names, cache) if names else {}
    for side in ("subject", "object"):
        facts[f"{side}_id"] = facts[f"{side}_name"].map(ids)
    edges = facts.drop_duplicates(["subject_id", "object_id"])[
        ["relation", "subject_id", "subject_name", "object_id", "object_name"]].assign(supply_state="active")
    return facts, edges, failed


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="a folder with text files")
    args = parser.parse_args(argv)

    from schain.llm.provider import build_llm

    config = load_config(args.config)
    texts = sorted(args.input.glob("*.txt"))
    if not texts:
        parser.error(f"no .txt file in {args.input}")
    facts, edges, failed = run(build_llm(config), texts, storage_path(config, "extractions") / "zero_shot")
    atomic_write_json(storage_path(config, "extracted_facts").with_name("failed_texts.json"), failed)
    atomic_write_parquet(facts, storage_path(config, "extracted_facts"))
    atomic_write_parquet(edges, storage_path(config, "edge_support"))
    print(f"{len(facts)} supply relations from {len(texts)} texts; {len(failed)} failed")
    return 1 if len(failed) == len(texts) else 0


if __name__ == "__main__":
    raise SystemExit(main())
