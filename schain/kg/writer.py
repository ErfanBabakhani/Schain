"""Idempotent Neo4j writes.

Why this is not ``neo4j_graphrag.components.kg_writer.Neo4jWriter``: that writer issues
``CREATE (n:__KGBuilder__ {...})`` and relies on a follow-up resolver pass
(``apoc.refactor.mergeNodes``) to collapse duplicates afterwards.
docs/PROJECT_DECISIONS.md section 9 requires the opposite order - canonical ids plus
MERGE, so a repeated or resumed run cannot create a duplicate in the first place.

Every node gets its ontology label plus a shared ``:Entity`` label. The shared label
carries the uniqueness constraint on ``canonical_id`` and lets relationship writes match
endpoints without knowing their type.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Iterable, Optional

import neo4j
import pandas as pd

from .temporal import STATE_COLUMNS

logger = logging.getLogger(__name__)

CONSTRAINT_NAME = "entity_canonical_id"


def _validate(value: str, allowed: Iterable[str], kind: str) -> str:
    """Guard the only two values interpolated into Cypher: labels and relation types."""
    allowed = tuple(allowed)
    if value not in allowed:
        raise ValueError(f"unknown {kind} {value!r}; allowed: {', '.join(allowed)}")
    return value


def ensure_constraints(driver: neo4j.Driver, database: str) -> None:
    """Create the uniqueness constraint that makes MERGE on canonical_id safe and fast."""
    driver.execute_query(
        f"CREATE CONSTRAINT {CONSTRAINT_NAME} IF NOT EXISTS "
        "FOR (n:Entity) REQUIRE n.canonical_id IS UNIQUE",
        database_=database,
    )


def _batched(rows: list[dict[str, Any]], size: int):
    """Yield fixed-size batches, so one statement does not carry an unbounded payload."""
    for start in range(0, len(rows), max(1, size)):
        yield rows[start : start + max(1, size)]


def merge_nodes(
    driver: neo4j.Driver,
    database: str,
    nodes: list[dict[str, Any]],
    entity_types: Iterable[str],
    batch_size: int = 1000,
) -> int:
    """MERGE canonical entities, one statement per ontology label.

    Labels cannot be parameterized in Cypher, so nodes are grouped by label and each
    label is checked against the ontology before it is interpolated.
    """
    written = 0
    by_label: dict[str, list[dict[str, Any]]] = {}
    for node in nodes:
        by_label.setdefault(node["label"], []).append(node)

    entity_types = tuple(entity_types)
    for label in by_label:
        _validate(label, entity_types, "entity label")
    for label, rows in by_label.items():
        query = (
            "UNWIND $rows AS row "
            f"MERGE (e:{label}:Entity {{canonical_id: row.canonical_id}}) "
            "ON CREATE SET e.name = row.name, e.first_seen_doc_id = row.doc_id "
            "SET e.name = row.name, "
            # set union, so aliases accumulate without duplicating
            "    e.aliases = [a IN coalesce(e.aliases, []) WHERE NOT a IN row.aliases]"
            "               + row.aliases"
        )
        for batch in _batched(rows, batch_size):
            driver.execute_query(query, rows=batch, database_=database)
        written += len(rows)
        logger.info("merged %d %s node(s)", len(rows), label)
    return written


def merge_relationships(
    driver: neo4j.Driver,
    database: str,
    relationships: list[dict[str, Any]],
    relation_types: Iterable[str],
    batch_size: int = 1000,
) -> int:
    """MERGE relationships, one statement per relation type.

    Each semantic edge retains all source documents and quote-to-document records.
    Neo4j properties cannot hold a list of maps, so ``evidence_records`` is a list of
    JSON strings. Stable serialization makes repeated writes idempotent. The original
    scalar ``evidence`` property remains available to older Cypher queries.
    """
    written = 0
    by_type: dict[str, list[dict[str, Any]]] = {}
    for relationship in relationships:
        row = dict(relationship)
        record = {
            key: _property_value(row.get(key))
            for key in (
                "fact_id", "doc_id", "chunk_index", "evidence", "source_url",
                "canonical_source_url", "retrieval_url", "model",
                "validation_status", "ontology_valid", "evidence_validated",
                "evidence_quote_grounded", "direction_explicit",
                "supply_status", "event_date", "event_start", "event_end", "published_at",
                "supplied_item", "change",
            )
        }
        row["evidence_record"] = json.dumps(
            record, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False,
        )
        row["fact_ids"] = [record["fact_id"]] if record["fact_id"] else []
        # A fact written again, for example with a corrected date, replaces its old record.
        row["same_fact"] = f'"fact_id":{json.dumps(record["fact_id"])},' if record["fact_id"] else None
        row["source_urls"] = sorted({
            record[key] for key in ("source_url", "canonical_source_url", "retrieval_url")
            if record[key]
        })
        by_type.setdefault(row["type"], []).append(row)

    relation_types = tuple(relation_types)
    for relation_type in by_type:
        _validate(relation_type, relation_types, "relation type")
    for relation_type, rows in by_type.items():
        query = (
            "UNWIND $rows AS row "
            "MATCH (a:Entity {canonical_id: row.start_id}) "
            "MATCH (b:Entity {canonical_id: row.end_id}) "
            f"MERGE (a)-[r:{relation_type}]->(b) "
            "ON CREATE SET r.first_seen_doc_id = row.doc_id "
            "SET r.evidence = coalesce(r.evidence, row.evidence), "
            "    r.source_doc_ids = [d IN coalesce(r.source_doc_ids, []) "
            "                        WHERE d <> row.doc_id] + [row.doc_id], "
            "    r.fact_ids = [f IN coalesce(r.fact_ids, []) "
            "                  WHERE NOT f IN row.fact_ids] + row.fact_ids, "
            "    r.source_urls = [u IN coalesce(r.source_urls, []) "
            "                     WHERE NOT u IN row.source_urls] + row.source_urls, "
            "    r.evidence_records = [v IN coalesce(r.evidence_records, []) "
            "                          WHERE v <> row.evidence_record AND "
            "                          (row.same_fact IS NULL OR NOT v CONTAINS row.same_fact)"
            "                         ] + [row.evidence_record]"
        )
        for batch in _batched(rows, batch_size):
            driver.execute_query(query, rows=batch, database_=database)
        written += len(rows)
        logger.info("merged %d %s relationship(s)", len(rows), relation_type)
    return written


def write_relation_states(
    driver: neo4j.Driver, database: str, edges: Iterable[dict[str, Any]], as_of: str,
    batch_size: int = 1000,
) -> int:
    """Store the computed state of every supply relation on its edge.

    The state depends on the day and on all evidence, so it is written as a whole after a
    run and replaces the state of the last run. ``products`` is a JSON string.
    """
    rows = [
        {"start_id": edge["subject_id"], "end_id": edge["object_id"], "state": {
            "state_as_of": as_of,
            **{column: _property_value(edge.get(column)) for column in STATE_COLUMNS}}}
        for edge in edges if edge.get("relation") == "suppliesTo"]
    query = (
        "UNWIND $rows AS row "
        "MATCH (:Entity {canonical_id: row.start_id})-[r:suppliesTo]->"
        "(:Entity {canonical_id: row.end_id}) SET r += row.state")
    for batch in _batched(rows, batch_size):
        driver.execute_query(query, rows=batch, database_=database)
    return len(rows)


def _property_value(value: Any) -> Any:
    """Convert nullable pandas scalars to JSON/Neo4j-compatible property values."""
    if value is None or pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def facts_to_graph_rows(
    facts: "Any", resolution: Optional[dict[str, dict[str, Any]]] = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Turn the facts table into the node and relationship rows the writer expects.

    Deriving the graph write from the facts table (rather than from the raw extraction)
    keeps Neo4j and the Parquet layer describing exactly the same set of facts.
    """
    nodes: dict[str, dict[str, Any]] = {}
    aliases_by_id: dict[str, set[str]] = {}
    for entry in (resolution or {}).values():
        aliases_by_id.setdefault(entry["canonical_id"], set()).update(entry["aliases"])

    relationships: list[dict[str, Any]] = []
    for row in facts.to_dict("records"):
        for prefix in ("subject", "object"):
            canonical = row[f"{prefix}_id"]
            aliases_by_id.setdefault(canonical, set()).add(row[f"{prefix}_mention"])
            nodes[canonical] = {
                "canonical_id": canonical,
                "label": row[f"{prefix}_type"],
                "name": row[f"{prefix}_name"],
                "aliases": sorted(aliases_by_id.get(canonical, set())),
                "doc_id": row["doc_id"],
            }
        relationships.append(
            {
                "type": row["relation"],
                "start_id": row["subject_id"],
                "end_id": row["object_id"],
                "evidence": row["evidence"],
                "doc_id": row["doc_id"],
                **{
                    field: _property_value(row.get(field))
                    for field in (
                        "fact_id", "chunk_index", "source_url", "canonical_source_url",
                        "retrieval_url", "model", "validation_status", "ontology_valid",
                        "evidence_validated", "evidence_quote_grounded", "direction_explicit",
                        "supply_status", "event_date", "event_start", "event_end", "published_at",
                        "supplied_item", "change",
                    )
                },
            }
        )
    return list(nodes.values()), relationships
