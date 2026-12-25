#!/usr/bin/env python
"""Measure the choice of chunks on the labelled texts, without a model.

    python scripts/retrieval_check.py --texts path/to/texts --output outputs/retrieval_check.json

``--texts`` holds one file per label, for example w01.txt. The texts are not in this
repository, because they belong to their publishers.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from schain.checkpoint import atomic_write_json
from schain.documents import make_document
from schain.kg.relation_evidence import load_relation_evidence
from schain.retrieval.evaluate import (
    bury_documents, evidence_recall, join_documents, labelled_documents, verdict,
)


def write_long(folder: Path, documents: list[dict], labels: dict) -> None:
    """The texts, and the labels under the ids that these longer texts have."""
    (folder / "texts").mkdir(parents=True, exist_ok=True)
    by_label = {row["label"]: row for row in labels["documents"]}
    rows = []
    for document in documents:
        row = by_label[document["name"]]
        # The day stands first, where a reader and the pipeline look for it.
        text = f"Published: {row['published_at']}\n\n{document['text']}\n"
        (folder / "texts" / f"{document['name']}.txt").write_text(text, encoding="utf-8")
        record = make_document(text)
        rows.append({**row, "doc_id": record["doc_id"], "text_sha256": record["content_hash"]})
    atomic_write_json(folder / "labels.json", {**labels, "documents": rows})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--labels", type=Path, default=Path("examples/labels/labels.json"))
    parser.add_argument("--texts", type=Path, required=True)
    parser.add_argument("--split", choices=("tune", "test", "all"), default="tune",
                        help="the settings are chosen on the tune part")
    parser.add_argument("--output", type=Path, default=Path("outputs/retrieval_check.json"))
    parser.add_argument("--join", type=int, default=10, help="short texts per long document")
    parser.add_argument("--filler", type=Path, default=None, metavar="FOLDER",
                        help="texts about other things; adds long documents with one relevant part")
    parser.add_argument("--repeats", type=int, default=5, help="random orders of the joined texts")
    parser.add_argument("--write", type=Path, default=None, metavar="FOLDER",
                        help="also write the long documents and their labels, for scripts/gpu_day.py")
    args = parser.parse_args()
    policy = load_relation_evidence(None)
    texts = {path.stem: path.read_text(encoding="utf-8") for path in sorted(args.texts.glob("*.txt"))}
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    documents = labelled_documents(labels, texts)
    everything = documents
    split = {row["label"]: row.get("split", "test") for row in labels["documents"]}
    documents = [row for row in documents if args.split in ("all", split[row["name"]])]
    if not documents:
        parser.error(f"no labelled text in {args.texts}")

    report = {"split": args.split, "documents": len(documents), "joined": args.join, "repeats": args.repeats, "results": []}
    long = [join_documents(documents, args.join, seed) for seed in range(args.repeats)]
    print(f"{'documents':10} {'method':7} {'limit':>5} {'read':>6} {'recall':>7} {'endings missed':>15}")
    groups = {"short": [documents], "joined": long}
    if args.filler:
        filler = [path.read_text(encoding="utf-8") for path in sorted(args.filler.glob("*.txt"))]
        groups["buried"] = [bury_documents(documents, filler, 40000, seed) for seed in range(args.repeats)]
    for kind, sets in groups.items():
        full = [evidence_recall(group, {"method": "all"}, policy) for group in sets]
        for method, shares in (("all", (1.0,)), ("random", (.2, .3, .5, .7)), ("bm25", (.2, .3, .5, .7))):
            for share in shares:
                rows = [evidence_recall(group, {
                    "method": method, "share": share, "min_characters": 0, "seed": seed}, policy)
                    for seed, group in enumerate(sets)]
                mean = {key: statistics.fmean(row[key] for row in rows) for key in rows[0]}
                report["results"].append({"documents": kind, "method": method, "limit": share, **mean,
                                          "verdict": verdict(rows, full)})
                print(f"{kind:10} {method:7} {share:5.1f} {mean['share_read']:6.2f} {mean['recall']:7.3f} "
                      f"{mean['endings_missed']:6.1f} of {mean['endings']:.0f}"
                      + ("  passes" if report["results"][-1]["verdict"]["may_be_tried_with_the_model"] else ""))
    atomic_write_json(args.output, report)
    if args.write and args.filler:
        write_long(args.write, bury_documents(everything, filler, 40000, 0), labels)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
