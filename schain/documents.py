"""Load one input file into a normalized document record.

This is the front of the INGEST path. It is deliberately dull: read the file,
normalize the text, compute the identifiers that later deduplication depends on,
and append to the raw/normalized data layers.

Identifiers (docs/PROJECT_DECISIONS.md section 9):

* ``content_hash`` - sha256 of the normalized text; catches the same text arriving twice.
* ``source_url``   - normalized URL; catches the same location arriving twice.
* ``doc_id``       - short prefix of the content hash, used as the join key everywhere else.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import unicodedata
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from xml.etree import ElementTree

import pandas as pd

from .checkpoint import atomic_write_parquet
from .kg.temporal import publication_date_in_text

logger = logging.getLogger(__name__)

TEXT_SUFFIXES = {".txt", ".md", ".text"}
DOC_ID_LENGTH = 16
_TRACKING_PREFIXES = ("utm_", "fbclid", "gclid", "mc_cid", "mc_eid")
_PUBLISHER_TITLE_SPLIT = re.compile(
    r"^(?P<title>.+?)\s+[-–—|]\s+(?P<publisher>[A-Za-z0-9][^|]{1,80})$"
)


def normalize_text(raw: str) -> str:
    """Unicode-normalize, drop a BOM, and make line endings and trailing space uniform.

    Text normalization runs before hashing, so trivial formatting differences do not
    produce two different documents.
    """
    text = unicodedata.normalize("NFC", raw.replace("﻿", ""))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def split_publisher_title(title: str) -> tuple[str, Optional[str]]:
    """Split ``Headline - Publisher`` into article title and publisher provenance.

    Publisher attribution must not be treated as article content for entity extraction.
    """
    text = " ".join(str(title or "").split()).strip()
    if not text:
        return "", None
    match = _PUBLISHER_TITLE_SPLIT.match(text)
    if not match:
        return text, None
    article = match.group("title").strip()
    publisher = match.group("publisher").strip()
    # Avoid splitting compound headlines that use dashes mid-sentence without a
    # plausible publisher token (too short / all-lowercase single word is ok).
    if len(article) < 8 or len(publisher) < 2:
        return text, None
    return article, publisher


def normalize_url(url: Optional[str]) -> Optional[str]:
    """Lower-case scheme/host, drop the fragment and tracking parameters, tidy the path."""
    if not url:
        return None
    parts = urlsplit(url.strip())
    query = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith(_TRACKING_PREFIXES)
    ]
    path = parts.path.rstrip("/") or "/"
    return urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), path, urlencode(query), "")
    )


def content_hash(text: str) -> str:
    """sha256 of the normalized text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _word_text(path: Path) -> str:
    """Paragraphs and table rows of a Word file in reading order, without deleted text."""
    word = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    try:
        with zipfile.ZipFile(path) as archive:
            body = ElementTree.fromstring(archive.read("word/document.xml")).find(f"{word}body")
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as error:
        raise ValueError(f"{path.name} is not a readable Word file") from error

    def text(element) -> str:
        parts = []
        for node in element.iter():
            if node.tag == f"{word}t":
                parts.append(node.text or "")
            elif node.tag in (f"{word}tab", f"{word}br"):
                parts.append(" ")
        return " ".join("".join(parts).split())

    def lines(parent) -> Iterator[str]:
        for block in parent:
            if block.tag == f"{word}p":
                yield text(block)
            elif block.tag == f"{word}tbl":
                for row in block.iter(f"{word}tr"):
                    yield " | ".join(
                        " ".join(filter(None, map(text, cell.iter(f"{word}p"))))
                        for cell in row.findall(f"{word}tc"))
            elif block.tag == f"{word}sdt":     # a content control around other blocks
                yield from lines(block.find(f"{word}sdtContent") or ())

    return "\n\n".join(line for line in lines(body if body is not None else ()) if line)


def read_document_text(path: Path) -> str:
    """Read a text or Word file directly, or a PDF through the neo4j-graphrag PdfLoader."""
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        from neo4j_graphrag.components.pdf_loader import PdfLoader

        loaded = asyncio.run(PdfLoader().run(filepath=path))
        return loaded.text
    if suffix == ".docx":
        return _word_text(path)
    raise ValueError(
        f"unsupported input type {suffix!r}; expected one of "
        f"{sorted(TEXT_SUFFIXES)}, .docx or .pdf"
    )


def make_document(
    text: str,
    source_url: Optional[str] = None,
    title: Optional[str] = None,
    source_path: Optional[str] = None,
    content_source: str = "file",
    retrieval_url: Optional[str] = None,
    canonical_source_url: Optional[str] = None,
    source_domain: Optional[str] = None,
    source_known: Optional[bool] = None,
    source_class: Optional[str] = None,
    source_base_score: Optional[float] = None,
    source_effective_score: Optional[float] = None,
    source_group_id: Optional[str] = None,
    provider: Optional[str] = None,
    query: Optional[str] = None,
    origin_entity: Optional[str] = None,
    tier: Optional[int] = None,
    publisher_name: Optional[str] = None,
    publisher_url: Optional[str] = None,
    published_at: Optional[str] = None,
) -> dict[str, Any]:
    """Build the normalized document record from raw text.

    Used both by INGEST (text read from a file) and by EXPAND (text from retrieval).

    ``content_source`` records where the text came from - "file" for INGEST,
    "full_text" or "title_snippet" for retrieved documents - so it is visible later
    whether a fact was extracted from an article body or only from a headline.
    ``published_at`` is the publication day (ISO), or None when it is not known.
    """
    clean_title = title
    publisher = publisher_name
    if title and publisher:
        suffix = re.compile(r"\s+[-–—|]\s+" + re.escape(publisher) + r"\s*$", re.I)
        clean_title = suffix.sub("", title)
        # Only known metadata is stripped, and only from fallback lines. A dash in
        # a real headline/body is not sufficient evidence of a publisher suffix.
        if content_source == "title_snippet":
            text = "\n".join(suffix.sub("", line) for line in text.splitlines())

    text = normalize_text(text)
    if not text:
        raise ValueError("document is empty after normalization")

    digest = content_hash(text)
    return {
        "doc_id": digest[:DOC_ID_LENGTH],
        "content_hash": digest,
        "source_path": source_path,
        "source_url": normalize_url(source_url),
        "title": clean_title or title or (Path(source_path).stem if source_path else ""),
        "publisher_name": publisher,
        "publisher_url": normalize_url(publisher_url),
        "text": text,
        "char_count": len(text),
        "content_source": content_source,
        "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "retrieval_url": normalize_url(retrieval_url or source_url),
        "canonical_source_url": normalize_url(canonical_source_url),
        "source_domain": source_domain,
        "source_known": source_known,
        "source_class": source_class,
        "source_base_score": source_base_score,
        "source_effective_score": source_effective_score,
        "source_group_id": source_group_id,
        "provider": provider,
        "query": query,
        "origin_entity": origin_entity,
        "tier": tier,
        "published_at": published_at,
    }


def load_document(
    path: Path,
    source_url: Optional[str] = None,
    title: Optional[str] = None,
    default_date: Optional[str] = None,
) -> dict[str, Any]:
    """Build the normalized document record for one input file.

    ``default_date`` (ISO day) is used when the file states no date of its own.
    """
    path = Path(path)
    text = read_document_text(path)
    record = make_document(
        text,
        source_url=source_url,
        title=title or path.stem,
        source_path=str(path),
        published_at=publication_date_in_text(text) or default_date,
    )
    logger.info(
        "loaded document %s (%s, %d chars)", record["doc_id"], path.name, record["char_count"]
    )
    return record


def iter_input_files(target: Path, patterns: list[str]) -> list[Path]:
    """Input files for INGEST: the file itself, or every match inside a directory."""
    target = Path(target)
    if target.is_file():
        return [target]
    if not target.exists():
        raise FileNotFoundError(f"input path does not exist: {target}")
    files: list[Path] = []
    for pattern in patterns:
        files.extend(sorted(target.rglob(pattern)))
    return sorted(set(files))


def append_raw_jsonl(record: dict[str, Any], path: Path) -> None:
    """Append the record to the raw JSONL layer, skipping a doc_id already present."""
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip() and json.loads(line).get("doc_id") == record["doc_id"]:
                    logger.info("doc_id %s already in %s", record["doc_id"], path.name)
                    return
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def upsert_normalized_parquet(record: dict[str, Any], path: Path) -> None:
    """Write the record to the normalized Parquet layer, replacing any earlier copy."""
    frame = pd.DataFrame([record])
    if path.exists():
        frame = pd.concat([pd.read_parquet(path), frame], ignore_index=True)
        frame = frame.drop_duplicates(subset="doc_id", keep="last").reset_index(drop=True)
    atomic_write_parquet(frame, path)
