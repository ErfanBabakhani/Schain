"""HYBRID mode: read the documents you have first, then search the web around them.

The two halves are the existing INGEST and EXPAND drivers on one shared checkpoint, so
every fact passes the same extraction and validation whatever it came from. This module
adds only what the combination needs:

* supply relations found in the documents enter the tier search like discovered ones;
* a company known only from the documents is not searched on the web without permission,
  because a search sends its name to outside services;
* a report of what the web confirmed, added or changed relative to the documents.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from . import state
from .checkpoint import atomic_write_json
from .config import seed_entities, storage_path
from .documents import iter_input_files
from .expansion.loop import run_expand
from .ingest import run_ingest
from .kg.support import aggregate_edge_support, contextualize_facts, refresh_edge_support
from .kg.temporal import as_of_date
from .names import canonical_id
from .run_config import ensure_run_snapshot

logger = logging.getLogger(__name__)

FILE_SOURCE = "file"
WEB_SOURCES = ("full_text", "title_snippet")
COMPANY_TYPES = ("Company", "Mine")
# States in which the customer has this supplier on the as-of date.
CURRENT_STATES = ("active", "ending")


def hybrid_input(config: dict[str, Any], input_path: Optional[Path] = None) -> Path:
    ingest_config = config.get("ingest") or {}
    return Path(input_path or ingest_config.get("input", "data/corpus"))


def validate_hybrid(config: dict[str, Any], input_path: Optional[Path] = None) -> None:
    """Refuse a run that cannot be HYBRID, before a restart can clear anything."""
    if not seed_entities(config):
        raise ValueError(
            "hybrid needs the company to start from: pass --seed NAME (repeatable). "
            "Its name is sent to the configured search providers."
        )
    target = hybrid_input(config, input_path)
    patterns = (config.get("ingest") or {}).get("file_patterns", ["*.txt", "*.md", "*.pdf", "*.docx", "*.xlsx", "*.csv"])
    if not iter_input_files(target, patterns):
        raise ValueError(f"no input documents matched {patterns} under {target}")


def load_facts(config: dict[str, Any]) -> pd.DataFrame:
    path = storage_path(config, "extracted_facts")
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def link_documents_to_customers(config: dict[str, Any], connection) -> int:
    """Associate each input document with the customers its supply relations name.

    A web document belongs to the company it was retrieved for, and only that link lets
    its suppliers advance a tier. An input document was retrieved for nobody, so the
    customer in each accepted relation takes that place.
    """
    facts = load_facts(config)
    if facts.empty:
        return 0
    rows = facts[(facts.content_source == FILE_SOURCE) & (facts.relation == "suppliesTo")]
    pairs = sorted(set(zip(rows.doc_id.astype(str), rows.object_id.astype(str))))
    for doc_id, customer in pairs:
        state.add_document_origin(connection, doc_id, customer, None)
    refresh_edge_support(config)
    return len(pairs)


def _company_ids(facts: pd.DataFrame) -> set[str]:
    if facts.empty:
        return set()
    ids: set[str] = set()
    for side in ("subject", "object"):
        ids.update(facts.loc[facts[f"{side}_type"].isin(COMPANY_TYPES), f"{side}_id"].astype(str))
    return ids


def public_companies(config: dict[str, Any], ontology: dict[str, Any]) -> set[str]:
    """Companies that a web page names or that the user allowed to search."""
    facts = load_facts(config)
    public = (
        _company_ids(facts[facts.content_source.isin(WEB_SOURCES)]) if not facts.empty else set()
    )
    aliases = {
        str(alias).casefold(): name
        for alias, name in ((ontology.get("aliases") or {}).get("Company") or {}).items()
    }
    for name in (config.get("hybrid") or {}).get("allowed_names") or []:
        public.add(canonical_id("Company", aliases.get(str(name).casefold(), str(name))))
    return public


def withheld_companies(
    config: dict[str, Any], connection, ontology: dict[str, Any],
) -> dict[str, str]:
    """``{entity_key: name}`` of queued companies whose name must not leave the machine.

    A name may be searched when the user gave it (a seed or an allowed name) or when an
    accepted fact from a web page already contains the company. Anything else, including
    a company whose origin is unclear, is withheld.
    """
    settings = config.get("hybrid") or {}
    if settings.get("search_private_names", False):
        return {}
    public = public_companies(config, ontology)
    allowed_names = {str(name).casefold() for name in settings.get("allowed_names") or []}
    rows = connection.execute(
        "SELECT entity_key, entity_name, tier FROM frontier WHERE status IN (?, ?) AND expandable=1",
        (state.PENDING, state.PROCESSING),
    ).fetchall()
    return {
        row["entity_key"]: row["entity_name"] for row in rows
        if int(row["tier"]) != 0 and row["entity_key"] not in public
        and str(row["entity_name"]).casefold() not in allowed_names
    }


def _supply_edges(facts: pd.DataFrame, config: dict[str, Any], connection) -> dict[str, dict]:
    if facts.empty:
        return {}
    support = aggregate_edge_support(
        contextualize_facts(facts, state.document_origins(connection)), config=config,
    )
    return {
        row["edge_key"]: row
        for row in support[support.relation == "suppliesTo"].to_dict(orient="records")
    }


def _without_supplier(edges: dict[str, dict], companies: dict[str, str]) -> dict[str, str]:
    supplied = {row["object_id"] for row in edges.values() if row["supply_state"] in CURRENT_STATES}
    return {key: name for key, name in companies.items() if key not in supplied}


# What a state says about supply; the other states say nothing definite.
_SAYS = {"active": "supplies", "ending": "supplies", "ended": "ended", "planned": "planned"}


def document_gaps(config: dict[str, Any], connection) -> set[str]:
    """Companies in the documents for which no current supplier is known."""
    facts = load_facts(config)
    if facts.empty:
        return set()
    from_files = facts[facts.content_source == FILE_SOURCE]
    return set(_without_supplier(
        _supply_edges(facts, config, connection), dict.fromkeys(_company_ids(from_files), "")))


def coverage_report(
    config: dict[str, Any], connection, withheld: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """What the documents say, and what the web confirmed, added or changed."""
    facts = load_facts(config)
    from_files = facts[facts.content_source == FILE_SOURCE] if not facts.empty else facts
    documents = _supply_edges(from_files, config, connection)
    from_web = facts[facts.content_source != FILE_SOURCE] if not facts.empty else facts
    web = _supply_edges(from_web, config, connection)
    everything = _supply_edges(facts, config, connection)

    relations: dict[str, list[dict[str, Any]]] = {"documents": [], "both": [], "web": []}
    changed = []
    for key, row in sorted(everything.items(), key=lambda kv: (kv[1]["object_name"], kv[1]["subject_name"])):
        item = {
            "supplier": row["subject_name"], "customer": row["object_name"],
            "state": row["supply_state"], "document_count": int(row["document_count"]),
        }
        if row["evidence_origin"] == "both":
            # The same relation on the web is a confirmation only if both say the same of it.
            said = [_SAYS.get(edges[key]["supply_state"] if key in edges else None)
                    for edges in (documents, web)]
            item["documents_say"], item["web_says"] = (answer or "unclear" for answer in said)
            item["web"] = ("unclear" if None in said
                           else "confirms" if said[0] == said[1] else "differs")
        relations.setdefault(row["evidence_origin"] or "unknown", []).append(item)
        before = documents.get(key)
        if before is not None and before["supply_state"] != row["supply_state"]:
            changed.append({
                "supplier": row["subject_name"], "customer": row["object_name"],
                "state_in_documents": before["supply_state"], "state_with_web": row["supply_state"],
            })

    def web_answer(answer: str) -> int:
        return sum(item["web"] == answer for item in relations["both"])

    companies: dict[str, str] = {}
    if not from_files.empty:
        for side in ("subject", "object"):
            rows = from_files[from_files[f"{side}_type"] == "Company"]
            companies.update(zip(rows[f"{side}_id"].astype(str), rows[f"{side}_name"].astype(str)))
    gaps_before = _without_supplier(documents, companies)
    gaps_after = _without_supplier(everything, companies)
    return {
        "as_of": str(as_of_date(config)),
        "counts": {
            "relations_in_documents": len(documents),
            "relations_only_in_documents": len(relations["documents"]),
            "relations_confirmed_by_web": web_answer("confirms"),
            "relations_different_on_web": web_answer("differs"),
            "relations_unclear_on_web": web_answer("unclear"),
            "relations_added_by_web": len(relations["web"]),
            "relations_changed_by_web": len(changed),
            "companies_in_documents": len(companies),
            "companies_without_supplier_in_documents": len(gaps_before),
            "companies_without_supplier_after_web": len(gaps_after),
            "names_not_searched": len(withheld or {}),
        },
        "relations": relations,
        "changed_by_web": changed,
        "supplier_found_by_web": sorted(name for key, name in gaps_before.items() if key not in gaps_after),
        "still_without_supplier": sorted(gaps_after.values()),
        # Known only from the documents. Allow them with --allow-name or --search-private-names.
        "names_not_searched": sorted((withheld or {}).values()),
    }


def run_hybrid(
    config: dict[str, Any], connection, llm, ontology: dict[str, Any], driver=None,
    input_path: Optional[Path] = None, checkpoint_manager=None, judge_llm=None,
    fill_gaps: int = 0,
) -> dict[str, Any]:
    """INGEST, then EXPAND on the same checkpoint, then compare the two kinds of evidence.

    With ``fill_gaps`` the web is first asked about companies of the documents without a
    supplier, and at the end about up to that many relations that are old or rest on one source.
    """
    validate_hybrid(config, input_path)
    # Before the first document, so that none looks like a leftover of an unknown run.
    ensure_run_snapshot(config)
    for block in ("llm", "judge_llm"):
        if (config.get(block) or {}).get("provider") == "api":
            logger.warning("%s.provider is api: the text of your documents is sent to that service", block)
    private = not (config.get("hybrid") or {}).get("search_private_names", False)
    if private:
        # A spelling found only in the documents must not reach a query either.
        config.setdefault("expansion", {}).setdefault("retrieval", {})["alias_query_max"] = 0

    ingest_summary = run_ingest(
        config, connection, llm, ontology, driver, hybrid_input(config, input_path),
        checkpoint_manager=checkpoint_manager, judge_llm=judge_llm,
    )
    if ingest_summary["documents_failed"] >= ingest_summary["files"]:
        raise RuntimeError("no input document could be processed; the web search was not started")
    link_documents_to_customers(config, connection)

    summary = run_expand(
        config, connection, llm, ontology, driver,
        checkpoint_manager=checkpoint_manager, judge_llm=judge_llm,
        withheld_companies=(
            (lambda: set(withheld_companies(config, connection, ontology))) if private else None
        ),
        first_companies=(lambda: document_gaps(config, connection)) if fill_gaps else None,
    )
    if fill_gaps:
        from .weekly.research import gaps_first
        from .weekly.update import search_again, settle

        details: dict[str, Any] = {"searched": []}
        day = as_of_date(config)
        failures = search_again(
            config, connection, llm, ontology, driver,
            storage_path(config, "state_db").parent / "gap_searches" / day.isoformat(), day,
            fill_gaps, judge_llm, details, rank=gaps_first)
        settle(config, connection)
        summary["documents_failed"] = int(summary.get("documents_failed") or 0) + failures
        summary["gap_searches"] = details["searched"]
    withheld = withheld_companies(config, connection, ontology)
    report = coverage_report(config, connection, withheld)
    report_path = storage_path(config, "state_db").with_name("hybrid_report.json")
    atomic_write_json(report_path, report)

    failed = int(ingest_summary["documents_failed"])
    summary["ingest"] = ingest_summary
    summary["documents_failed"] = int(summary.get("documents_failed") or 0) + failed
    summary["completion"]["input_documents_failed"] = failed
    summary["hybrid"] = {"report": str(report_path), **report["counts"]}
    logger.info("HYBRID: %s", report["counts"])
    if withheld:
        logger.warning(
            "%d compan(ies) known only from your documents were not searched on the web; "
            "see names_not_searched in %s", len(withheld), report_path,
        )
    return summary
