"""New versions of a page, a file or a supplier list that was read before.

A changed text at a known address is a new document that remembers its source. What the
older version said stays as evidence of its own day. A sentence that is in both versions is
not news, so it keeps the earlier day and cannot confirm a relation a second time.
"""
from __future__ import annotations

import hashlib
import logging
import re
from datetime import date
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd

from .. import state
from ..checkpoint import atomic_write_parquet
from ..config import storage_path
from ..documents import normalize_url
from ..kg.facts import document_provenance, fact_id, upsert_facts_parquet
from ..kg.temporal import NOT_LISTED, text_of
from ..tabular import UNREAD_ROWS
from ..kg.validate import redate_facts
from ..pipeline import _load_persisted_document

logger = logging.getLogger(__name__)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


def file_key(path: Path, root: Path) -> str:
    """A file is known by its path inside the input folder, also when that folder moves."""
    root = root if root.is_dir() else root.parent
    return "file:" + path.relative_to(root).as_posix()


def url_key(document: dict[str, Any]) -> str:
    return "url:" + (normalize_url(document.get("canonical_source_url")) or document["source_url"])


def _plain(text: Any) -> str:
    return " ".join(text_of(text).split())


def _in_order(text: Any) -> list[str]:
    """The different sentences of a text, in the order of their first appearance."""
    return list(dict.fromkeys(
        plain for part in _SENTENCE_END.split(text_of(text)) if (plain := _plain(part))))


def _earlier(connection, key: str) -> list[str]:
    """Documents of this source, also those read before versions were recorded."""
    known = state.source_versions(connection, key)
    if known:
        return known
    kind, name = key.split(":", 1)
    if kind == "url":
        rows = connection.execute(
            "SELECT doc_id FROM documents WHERE source_url = ? ORDER BY created_at, rowid", (name,))
        return [row["doc_id"] for row in rows.fetchall()]
    rows = connection.execute(
        "SELECT doc_id, source_path FROM documents WHERE source_path IS NOT NULL "
        "ORDER BY created_at, rowid").fetchall()
    return [row["doc_id"] for row in rows
            if Path(row["source_path"]).as_posix().endswith("/" + name)]


def list_seen_again(document: dict[str, Any], key: str, connection, day: date) -> dict[str, Any]:
    """The list as it is today, under an id of its own if an older content came back.

    A list that names A, then does not, and then names it again is equal to its first version.
    What it says today is still news: A is back. So the content and the day on which it was
    seen are two things. A list that did not change since the last look says nothing new.
    """
    shown = state.version_shown_on(connection, key, day.isoformat())
    known = {doc: (state.source_version(connection, key, doc) or {}).get("same_as") or doc
             for doc in state.source_versions(connection, key)}
    if shown is None or document["doc_id"] not in known.values():
        return document
    if known[shown["doc_id"]] != document["doc_id"]:
        own_day = document.get("published_at")
        if own_day and shown["published_at"] and own_day <= shown["published_at"]:
            return document         # an old file was handed in again
        content = hashlib.sha256(f"{document['content_hash']}|{day.isoformat()}".encode()).hexdigest()
        return {**document, "doc_id": content[:len(document["doc_id"])], "content_hash": content,
                "same_content_as": document["doc_id"]}
    if shown["same_as"]:
        content = _load_content_hash(connection, shown["doc_id"])
        return {**document, "doc_id": shown["doc_id"], "content_hash": content,
                "same_content_as": document["doc_id"]}
    return document


def _load_content_hash(connection, doc_id: str) -> str:
    row = connection.execute("SELECT content_hash FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
    return row["content_hash"] if row else doc_id


def register_version(
    document: dict[str, Any], key: str, config: dict[str, Any], connection, day: date,
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """The document to read, or None, and what a page without new text lost or moved.

    A later version keeps the day it was first given. The page may still show its old date,
    and reading it again must not move the news back to that date.
    """
    today, doc_id = day.isoformat(), document["doc_id"]
    earlier = _earlier(connection, key)
    if not state.source_versions(connection, key):
        for old in earlier:
            state.record_source_version(connection, key, old, today)
    if doc_id in earlier or not earlier:
        first = not earlier or earlier[0] == doc_id
        # Versions stored before the day was kept here have it in their document.
        known = (state.source_version(connection, key, doc_id) or {}).get("published_at") or text_of(
            (_load_persisted_document(config, doc_id) or {}).get("published_at")) or None
        state.record_source_version(connection, key, doc_id, today, known or document.get("published_at"))
        if first:
            return {**document, "published_at": document.get("published_at") or known}, None
        return {**document, "published_at": known or document.get("published_at"),
                "version_of": earlier[0]}, None
    if document.get("content_source") == "title_snippet":
        return None, None       # another headline for a page we have is not a new version

    previous = _load_persisted_document(config, earlier[-1]) or {}
    if "_table" not in document:
        old, new = _in_order(previous.get("text")), _in_order(document["text"])
        if set(new) <= set(old):
            # Only layout changed, or something was removed or moved. Neither is a statement
            # about a relation, so nothing is read, but the report of the week says it.
            state.record_source_version(connection, key, doc_id, today, unread=True)
            seen = state.source_version(connection, key, doc_id)
            removed = [sentence for sentence in old if sentence not in set(new)]
            moved = [sentence for sentence in old if sentence in set(new)] != new
            if seen["first_seen"] != today or not (removed or moved):
                return None, None
            return None, {"source": key.split(":", 1)[1], "sentences_removed": removed[:20],
                          "order_changed": moved}
    published, before = document.get("published_at"), text_of(previous.get("published_at"))
    if not published or (before and published <= before):
        # The page still shows its first date. The change is not older than our last look,
        # and all that is certain is that it was there today.
        published = today
    state.record_source_version(
        connection, key, doc_id, today, published, same_as=document.get("same_content_as"))
    logger.info("%s has a new version: %s after %s", key, doc_id, earlier[-1])
    return {**document, "published_at": published, "version_of": earlier[0]}, None


def lists_before(config: dict[str, Any], connection, key: str, doc_id: str, day: date) -> list[str]:
    """The versions of a list to compare this one with, if this week compares them, oldest first.

    That is the last version without an unread row, and every one after it. A name that was
    missing from a version with a gap is still open, so the version before it counts too.

    The first week in which the new list was read reports the difference, and so does every
    rerun of that week. A list that could not be read proves nothing about its names.
    """
    chain = state.source_versions(connection, key)
    known = state.source_version(connection, key, doc_id)
    if known is None or known["compared_on"] not in (None, day.isoformat()) or not _was_read(connection, doc_id):
        return []
    before = [old for old in chain[:chain.index(doc_id)] if _was_read(connection, old)]
    state.set_compared(connection, key, doc_id, day.isoformat())
    for place in reversed(range(len(before))):
        if UNREAD_ROWS not in text_of((_load_persisted_document(config, before[place]) or {}).get("text")):
            return before[place:]
    return before


def _was_read(connection, doc_id: str) -> bool:
    return state.document_status(connection, doc_id) in (state.RESOLVED, state.COMMITTED)


def keep_first_dates(config: dict[str, Any], connection) -> int:
    """Give every sentence the day of the first version that contained it.

    Safe to repeat, so a run that stopped halfway is repaired by the next one.
    """
    path = storage_path(config, "extracted_facts")
    if not path.exists():
        return 0
    facts = pd.read_parquet(path)
    if "version_of" not in facts:
        return 0
    versioned = facts[facts.version_of.notna() & (facts.model != "table")]
    changed = 0
    for doc_id in sorted(set(versioned.doc_id)):
        key = connection.execute(
            "SELECT source_key FROM source_versions WHERE doc_id = ?", (doc_id,)).fetchone()
        if key is None:
            continue
        chain = state.source_versions(connection, key["source_key"])
        older = [_load_persisted_document(config, old) or {} for old in chain[:chain.index(doc_id)]]
        for index, row in versioned[versioned.doc_id == doc_id].iterrows():
            quote = _plain(row["evidence"])
            first = next((old for old in older if quote and quote in _plain(old.get("text"))), None)
            day = text_of((first or {}).get("published_at")) or None
            if first is None or day is None or row["published_at"] == day:
                continue
            fixed = redate_facts(facts.loc[[index]], doc_id, day)
            facts = facts.astype({column: object for column in fixed.columns
                                  if facts[column].dtype != fixed[column].dtype})
            facts.loc[[index]] = fixed
            changed += 1
    if changed:
        atomic_write_parquet(facts, path)
    return changed


def missing_from_list(
    config: dict[str, Any], document: dict[str, Any], previous: Sequence[str], complete: bool,
    unread_rows: Sequence[int] = (),
) -> list[dict[str, Any]]:
    """Pairs of the previous versions (:func:`lists_before`) that are gone from this list.

    A missing name is not an ending. It is only reported, unless the user said that the
    list is complete; then the relation becomes uncertain. A list with a row that could not be
    read is not complete, because the missing name may stand there.
    """
    path = storage_path(config, "extracted_facts")
    facts = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    if facts.empty:
        return []
    supply = facts[(facts.relation == "suppliesTo") & (facts.model == "table")
                   & (facts.supply_status != NOT_LISTED)]
    here = supply[supply.doc_id == document["doc_id"]]
    present = set(zip(here.subject_id, here.object_id))
    complete = complete and not unread_rows
    gone, rows = [], []
    old = pd.concat([supply[supply.doc_id == doc_id] for doc_id in reversed(previous)]
                    ).drop_duplicates(["subject_id", "object_id"])
    for row in old.to_dict("records"):
        if (row["subject_id"], row["object_id"]) in present:
            continue
        gone.append({"supplier": row["subject_name"], "customer": row["object_name"],
                     "list": document["title"], "list_is_complete": complete,
                     **({"rows_without_a_name": list(unread_rows)[:20]} if unread_rows else {})})
        note = (f"{document['title']}: no row for {row['subject_name']} -> {row['object_name']}; "
                "an earlier version had one.")
        rows.append({
            **row, **document_provenance(document), "doc_id": document["doc_id"],
            "fact_id": fact_id(document["doc_id"], row["subject_id"], "suppliesTo", row["object_id"],
                               evidence=note, chunk_index=-1),
            "evidence": note, "evidence_quote_grounded": False, "expansion_relevant": False,
            "supply_status": NOT_LISTED, "supplied_item": None, "quantity": None,
            "quantity_unit": None, "table_rows": 0})
    if complete and rows:
        upsert_facts_parquet(pd.DataFrame(rows), path)
    return gone
