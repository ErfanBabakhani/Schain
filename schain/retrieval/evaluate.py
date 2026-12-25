"""How many of the sentences that prove a relation are in the chosen chunks.

Measured before any model runs: what the selection leaves out can never be extracted.
"""
from __future__ import annotations

import random
from statistics import fmean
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
            result.append({
                "name": document["label"], "text": texts[document["label"]], "proofs": sorted(proofs),
                # An event is still told as long as one of its sentences is read.
                "events": [(tuple(event["evidence"]), event["status"] in ENDINGS)
                           for relation in document["relations"] for event in relation["events"]]})
    return result


def join_documents(documents: Sequence[Mapping[str, Any]], size: int, seed: int) -> list[dict[str, Any]]:
    """Long documents made of several short ones, because all labelled texts are short.

    Nearly every part then speaks about supply, which makes the choice harder than in an
    annual report, where most pages do not.
    """
    order = random.Random(seed).sample(list(documents), len(documents))
    return [{"name": "+".join(d["name"] for d in part), "text": "\n\n".join(d["text"] for d in part),
             "proofs": [proof for d in part for proof in d["proofs"]],
             "events": [event for d in part for event in d["events"]]}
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
    """``events_kept`` counts an event with one kept sentence. That sentence may not name both
    companies, so ``events_complete``, all sentences kept, is the careful lower number."""
    found = proofs = events = events_kept = complete = endings = endings_found = read = total = 0
    for document in documents:
        text = document["text"]
        chunks = split(text)
        chosen = select_chunks(text, chunks, settings, policy=policy)
        places = spans(text, chunks)
        read += covered(places[i] for i in chosen)
        total += covered(places)
        kept = [plain(chunks[i]) for i in chosen]
        here = {sentence: any(plain(sentence) in chunk for chunk in kept)
                for sentence, _ in document["proofs"]}
        proofs += len(document["proofs"])
        found += sum(here[sentence] for sentence, _ in document["proofs"])
        for sentences, ending in document["events"]:
            told = any(here[sentence] for sentence in sentences)
            events += 1
            events_kept += told
            complete += all(here[sentence] for sentence in sentences)
            endings += ending
            endings_found += ending and told
    return {"proofs": proofs, "recall": found / proofs if proofs else None,
            "events": events, "events_kept": events_kept / events if events else None,
            "events_complete": complete / events if events else None,
            "endings": endings, "endings_missed": endings - endings_found,
            "share_read": read / total if total else None}


def verdict(selected: Sequence[Mapping[str, Any]], full: Sequence[Mapping[str, Any]]) -> dict[str, bool]:
    """Compare each set of texts with the reading of all chunks of the same set.

    Passing means that a test with the model is worth its cost, not that it may be switched on.
    """
    pairs = list(zip(selected, full, strict=True))
    checks = {
        "saves_enough": fmean(1 - some["share_read"] / everything["share_read"]
                              for some, everything in pairs) >= MIN_SAVING,
        "keeps_the_proofs": fmean(everything["recall"] - some["recall"] for some, everything in pairs) <= MAX_LOSS,
        "misses_no_ending": all(some["endings_missed"] <= everything["endings_missed"]
                                for some, everything in pairs),
    }
    return {**checks, "may_be_tried_with_the_model": all(checks.values())}
