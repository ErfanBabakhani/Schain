"""Choose chunks of a long document before extraction (off by default).

``bm25`` ranks the chunks by words that announce supply or a change of it, ``random`` is its
control with the same limit. Both always keep the opening of the document, which introduces
the company names, and add the neighbours of a chosen chunk so that "the company" can be
understood. A chunk that was left out is unexamined; it does not say "no relation".
"""
from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter
from typing import Any, Iterable, Mapping, Optional, Sequence

METHODS = ("all", "random", "bm25")
DEFAULTS = {"method": "all", "share": 0.5, "min_characters": 12000, "neighbours": 1, "seed": 0}
# Words for the time of a relation. The policy file lists only words for supply itself.
TIME_WORDS = """
    end ends ended ending stop stops stopped cease ceased terminate terminated termination
    cancel cancelled canceled cancellation discontinue discontinued expire expired expires
    replace replaced replaces switch switched drop dropped former formerly longer
    suspend suspended suspension pause paused halt halted resume resumed reduce reduced
    renew renewed renewal extend extended extension begin began start started contract
    agreement order orders award awarded
""".split()
_STOP = frozenset("a an and as at by for from in is its of on or our the to was were with".split())
_WORD = re.compile(r"[^\W_]+")


def words(text: str) -> list[str]:
    return [word for word in _WORD.findall(text.casefold()) if word not in _STOP]


def supply_words(policy: Optional[Mapping[str, Any]]) -> set[str]:
    """Words of the supply phrases in config/relation_evidence.yaml, plus the time words."""
    supply = (policy or {}).get("suppliesTo") or {}
    phrases = [phrase for name in ("positive", "ambiguous") for phrase in supply.get(name) or []]
    return {word for phrase in phrases for word in words(phrase)} | set(TIME_WORDS)


def bm25(chunks: Sequence[Sequence[str]], query: Iterable[str], k1: float = 1.2, b: float = 0.75) -> list[float]:
    """Okapi BM25 (Robertson and Zaragoza 2009) with the idf that cannot be negative."""
    counts = [Counter(chunk) for chunk in chunks]
    average = sum(map(len, chunks)) / len(chunks) or 1.0
    scores = [0.0] * len(chunks)
    for word in sorted(set(query)):
        holding = sum(word in count for count in counts)
        if not holding:
            continue
        idf = math.log(1 + (len(chunks) - holding + 0.5) / (holding + 0.5))
        for i, count in enumerate(counts):
            if count[word]:
                length = k1 * (1 - b + b * len(chunks[i]) / average)
                scores[i] += idf * count[word] * (k1 + 1) / (count[word] + length)
    return scores


def spans(text: str, chunks: Sequence[str]) -> list[tuple[int, int]]:
    """Where each chunk stands in the text. Neighbours overlap by less than half."""
    result, start = [], 0
    for chunk in chunks:
        found = text.find(chunk, start)
        first = found if found >= 0 else start
        result.append((first, first + len(chunk)))
        start = first + len(chunk) // 2 + 1     # a repeated passage must not be found twice
    return result


def covered(places: Iterable[tuple[int, int]]) -> int:
    """Characters in at least one of the places, so that an overlap counts once."""
    total, last = 0, 0
    for first, end in sorted(places):
        total += max(0, end - max(first, last))
        last = max(last, end)
    return total


def select_chunks(
    text: str, chunks: Sequence[str], settings: Mapping[str, Any], *,
    policy: Optional[Mapping[str, Any]] = None, names: Iterable[str] = (),
) -> list[int]:
    """Indices of the chunks to read, in the order of the document."""
    settings = {**DEFAULTS, **settings}
    method, everything = settings["method"], list(range(len(chunks)))
    if method not in METHODS:
        raise ValueError(f"chunk_selection.method must be one of {', '.join(METHODS)}, not {method!r}")
    if not 0 < float(settings["share"]) <= 1:
        raise ValueError("chunk_selection.share must be above 0 and at most 1")
    if method == "all" or len(text) < int(settings["min_characters"]) or len(chunks) < 3:
        return everything

    if method == "random":
        digest = hashlib.sha256(f"{settings['seed']}:{text}".encode()).hexdigest()
        ranked = random.Random(digest).sample(everything, len(everything))
    else:
        query = supply_words(policy) | {word for name in names for word in words(name)}
        scores = bm25([words(chunk) for chunk in chunks], query)
        ranked = sorted((i for i in everything if scores[i] > 0), key=lambda i: (-scores[i], i))

    places = spans(text, chunks)
    limit = float(settings["share"]) * covered(places)
    chosen = {0}

    def add(index: int) -> None:
        if 0 <= index < len(chunks) and covered(places[i] for i in chosen | {index}) <= limit:
            chosen.add(index)

    for index in ranked:
        add(index)
        if index in chosen:
            for step in range(1, int(settings["neighbours"]) + 1):
                add(index - step)
                add(index + step)
    return sorted(chosen)
