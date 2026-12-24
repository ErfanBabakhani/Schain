"""How many of the sentences that prove a relation are in the chosen chunks.

Measured before any model runs: what the selection leaves out can never be extracted.
"""
from __future__ import annotations

import random
from typing import Any, Iterable, Mapping, Optional, Sequence

from .select import covered, select_chunks, spans

ENDINGS = ("ended", "planned_end")
# Fixed before the first measurement. All three must hold before the selection may be used.
MIN_SAVING, MAX_LOSS = 0.30, 0.02


def plain(text: str) -> str:
    return " ".join(text.split())


def split(text: str, size: int = 2000, overlap: int = 200) -> list[str]:
    """The chunks that extraction makes."""
    from neo4j_graphrag.experimental.components.text_splitters.fixed_size_splitter import FixedSizeSplitter

    from ..async_runtime import run_async

    chunks = run_async(FixedSizeSplitter(chunk_size=size, chunk_overlap=overlap).run(text=text))
    return [chunk.text for chunk in chunks.chunks]


def labelled_documents(labels: Mapping[str, Any], texts: Mapping[str, str]) -> list[dict[str, Any]]:
    """Text and proving sentences of every labelled document whose text is at hand."""
    result = []
    for document in labels["documents"]:
        if document["label"] in texts:
            proofs = {(sentence, event["status"] in ENDINGS)
                      for relation in document["relations"] for event in relation["events"]
                      for sentence in event["evidence"]}
            result.append({"name": document["label"], "text": texts[document["label"]],
                           "proofs": sorted(proofs)})
    return result


def join_documents(documents: Sequence[Mapping[str, Any]], size: int, seed: int) -> list[dict[str, Any]]:
    """Long documents made of several short ones, because all labelled texts are short.

    Nearly every part then speaks about supply, which makes the choice harder than in an
    annual report, where most pages do not.
    """
    order = random.Random(seed).sample(list(documents), len(documents))
    return [{"name": "+".join(d["name"] for d in part), "text": "\n\n".join(d["text"] for d in part),
             "proofs": [proof for d in part for proof in d["proofs"]]}
            for part in (order[i:i + size] for i in range(0, len(order), size))]


def bury_documents(
    documents: Sequence[Mapping[str, Any]], filler: Sequence[str], characters: int, seed: int,
) -> list[dict[str, Any]]:
    """Each short text somewhere inside a long one about other things, like an annual report."""
    rng = random.Random(seed)
    result = []
    for document in documents:
        paragraphs = [part for text in rng.sample(list(filler), len(filler))
                      for part in text.split("\n") if len(part) > 80]
        around, size = [], 0
        for paragraph in paragraphs:
            if size >= characters:
                break
            around.append(paragraph)
            size += len(paragraph)
        place = rng.randint(1, len(around))
        result.append({**document, "text": "\n\n".join(
            [*around[:place], document["text"], *around[place:]])})
    return result


def evidence_recall(
    documents: Iterable[Mapping[str, Any]], settings: Mapping[str, Any],
    policy: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    found = proofs = endings = endings_found = read = total = 0
    for document in documents:
        text = document["text"]
        chunks = split(text)
        chosen = select_chunks(text, chunks, settings, policy=policy)
        places = spans(text, chunks)
        read += covered(places[i] for i in chosen)
        total += covered(places)
        kept = [plain(chunks[i]) for i in chosen]
        for sentence, ending in document["proofs"]:
            here = any(plain(sentence) in chunk for chunk in kept)
            proofs += 1
            found += here
            endings += ending
            endings_found += ending and here
    return {"proofs": proofs, "recall": found / proofs if proofs else None,
            "endings": endings, "endings_missed": endings - endings_found,
            "share_read": read / total if total else None}


def verdict(selected: Mapping[str, Any], full: Mapping[str, Any]) -> dict[str, bool]:
    checks = {
        "saves_enough": 1 - selected["share_read"] / full["share_read"] >= MIN_SAVING,
        "keeps_the_proofs": full["recall"] - selected["recall"] <= MAX_LOSS,
        "misses_no_ending": selected["endings_missed"] <= full["endings_missed"],
    }
    return {**checks, "may_be_tried_with_the_model": all(checks.values())}
