"""UPDATE mode: bring a stored graph to a new day.

Documents read before are not given to a model again. New documents, a targeted search for
known relations and the search for new companies are each optional. Then every state is
computed again as of the day, and the week gets its own folder. The same week with the same
input adds nothing.
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from .. import state
from ..checkpoint import atomic_write_json
from ..config import resolve_path, seed_entities, storage_path
from ..documents import make_document
from ..expansion.frontier import seed_frontier
from ..hybrid import link_documents_to_customers, public_companies, withheld_companies
from ..ingest import run_ingest
from ..kg.support import refresh_edge_support
from ..pipeline import process_document, store_relation_states
from ..run_config import snapshot_path
from ..sources.base import SearchResult, build_client
from ..sources.origin import origin_name_variants
from ..sources.retrieve import (
    PROVIDERS, _add_full_text, _company_aliases, _run_query, allowed_sites, append_search_results, excluded_sites,
    document_kwargs_from_result, enrich_search_results, from_allowed_site, limit_to_sites,
    load_search_results, mentions_entity,
)
from .research import ORDERS
from .snapshot import relation_rows, write_week
from .versions import (
    file_key, keep_first_dates, list_seen_again, lists_before, missing_from_list, register_version, url_key,
)

logger = logging.getLogger(__name__)


def run_update(
    config: dict[str, Any], connection, llm, ontology: dict[str, Any], driver=None, *,
    day: date, input_path: Optional[Path] = None, searches: int = 0, discover: bool = False,
    document_date: Optional[str] = None, checkpoint_manager=None, judge_llm=None,
) -> dict[str, Any]:
    if day > datetime.now(timezone.utc).date():
        raise ValueError(f"--as-of {day} is in the future")
    config.setdefault("temporal", {})["as_of"] = day.isoformat()
    settings = config.get("weekly") or {}
    folder = resolve_path(settings.get("output", "outputs/weekly")) / day.isoformat()
    summary: dict[str, Any] = {"as_of": day.isoformat(), "folder": str(folder),
                               "documents_processed": 0, "documents_failed": 0}
    details: dict[str, Any] = {"missing_from_lists": [], "pages_without_new_text": [],
                               "searched": [], "not_searched_private": []}

    _restore_run(config, connection, ontology)
    if input_path is not None:
        ingest = _read_documents(config, connection, llm, ontology, driver, Path(input_path), day,
                                 document_date, checkpoint_manager, judge_llm, details)
        summary["ingest"] = ingest
        summary["documents_failed"] += ingest["documents_failed"]
        summary["documents_processed"] += ingest["documents_processed"] + ingest["documents_skipped"]
    settle(config, connection)

    if searches:
        failed = search_again(config, connection, llm, ontology, driver, folder, day, searches,
                               judge_llm, details)
        summary["documents_failed"] += failed
        summary["documents_processed"] += sum(row["documents_read"] for row in details["searched"]) - failed
        settle(config, connection)
    if discover:
        from ..expansion.loop import run_expand
        expand = run_expand(
            config, connection, llm, ontology, driver, checkpoint_manager=checkpoint_manager,
            judge_llm=judge_llm,
            withheld_companies=lambda: set(withheld_companies(config, connection, ontology)))
        summary["discover"] = {key: expand.get(key) for key in (
            "documents_processed", "documents_failed", "facts", "stop_reason")}
        summary["documents_failed"] += int(expand.get("documents_failed") or 0)
        summary["documents_processed"] += int(expand.get("documents_processed") or 0)
        settle(config, connection)

    changes = write_week(config, folder, day, details)
    if driver is not None:
        summary["relation_states"] = store_relation_states(driver, config)
    summary["changes"] = {name: len(changes[name]) for name in (
        "new_relations", "changed_relations", "changed_products", "missing_from_lists", "searched")}
    summary["graph_export"] = str(folder / "graph.json")
    summary["completion"] = {"complete": summary["documents_failed"] == 0, "export_success": True}
    return summary


def _restore_run(config: dict[str, Any], connection, ontology: dict[str, Any]) -> None:
    """Take the seeds of the stored run, unless the user named some."""
    path = snapshot_path(config)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8")).get("effective_config") or {}
        config["ingest"] = saved.get("ingest", config.get("ingest"))
        if not seed_entities(config):
            config["seeds"] = saved.get("seeds") or {}
    if seed_entities(config):
        seed_frontier(connection, config, ontology)
    if not (config.get("hybrid") or {}).get("search_private_names", False):
        # A spelling found only in the documents must not reach a query.
        config.setdefault("expansion", {}).setdefault("retrieval", {})["alias_query_max"] = 0


def settle(config: dict[str, Any], connection) -> None:
    """Dates of repeated sentences, the customers of new files, then all states and tiers."""
    keep_first_dates(config, connection)
    if not link_documents_to_customers(config, connection):
        refresh_edge_support(config)


def _read_documents(
    config, connection, llm, ontology, driver, target: Path, day: date,
    document_date: Optional[str], checkpoint_manager, judge_llm, details: dict[str, Any],
) -> dict[str, Any]:
    lists: list[tuple[dict[str, Any], str, dict[str, Any]]] = []

    def prepare(document: dict[str, Any], path: Path) -> Optional[dict[str, Any]]:
        table = document.get("_table")
        # An undated list describes the week it was handed in. An undated text may be old.
        key = file_key(path, target)
        document["published_at"] = document.get("published_at") or document_date
        if table:
            document = list_seen_again(document, key, connection, day)
        if table and not document["published_at"]:
            known = state.source_version(connection, key, document["doc_id"]) or {}
            document["published_at"] = known.get("published_at") or day.isoformat()
        document, note = register_version(document, key, config, connection, day)
        if note:
            details["pages_without_new_text"].append(note)
        if table:
            lists.append((document, key, table[1]))
        return document

    summary = run_ingest(config, connection, llm, ontology, driver, target,
                         checkpoint_manager=checkpoint_manager, judge_llm=judge_llm, prepare=prepare)
    # Only now it is known which lists were read.
    for document, key, mapping in lists:
        if previous := lists_before(config, connection, key, document["doc_id"], day):
            details["missing_from_lists"] += missing_from_list(
                config, document, previous, bool(mapping.get("complete")), mapping.get("unread_rows") or ())
    return summary


# --- targeted search -------------------------------------------------------------------


def _seeds(connection) -> list[str]:
    return [row["entity_key"] for row in
            connection.execute("SELECT entity_key FROM frontier WHERE tier = 0").fetchall()]


def _plan(
    config: dict[str, Any], connection, ontology: dict[str, Any], folder: Path, day: date,
    searches: int, details: dict[str, Any], rank: Optional[Callable] = None,
) -> list[dict[str, Any]]:
    """The relations to search this week. Kept in a file, so a rerun asks the same ones."""
    path = folder / "searches.json"
    plan = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    rows = relation_rows(config)
    if not (config.get("hybrid") or {}).get("search_private_names", False):
        # A search tells the provider that these two companies are connected.
        public = public_companies(config, ontology) | set(_seeds(connection))
        private = [row for row in rows if not {row["subject_id"], row["object_id"]} <= public]
        details["not_searched_private"] = [
            {"supplier": row["subject_name"], "customer": row["object_name"]} for row in private]
        hidden = {row["edge_key"] for row in private}
        rows = [row for row in rows if row["edge_key"] not in hidden]
    checked = {key: date.fromisoformat(value) for key, value in
               state.relation_checks(connection, day.isoformat()).items()}
    planned = {item["edge_key"] for item in plan}
    ended, settings = [], config.get("relation_search") or {}
    if rank is None:
        rank, share = ORDERS[settings.get("order", "oldest")], float(settings.get("ended_share", 0.0))
        # With two searches a week and a share of 20% every fifth search is for an ended relation.
        week = day.toordinal() // 7
        places = int((week + 1) * searches * share + 1e-9) - int(week * searches * share + 1e-9)
        ended = rank(rows, day, seeds=_seeds(connection), checked=checked, states=("ended",))[:places]
    queue = rank(rows, day, seeds=_seeds(connection), checked=checked)
    # The places for ended relations come last, and are given back when there are none.
    for row in [*queue[:searches - len(ended)], *ended, *queue[searches - len(ended):]]:
        if len(plan) >= searches:
            break
        if row["edge_key"] not in planned:
            planned.add(row["edge_key"])
            plan.append({key: row[key] for key in (
                "edge_key", "subject_id", "subject_name", "object_id", "object_name",
                "supply_state", "priority", "priority_parts")})
    atomic_write_json(path, plan)
    return plan[:searches]


def search_again(
    config, connection, llm, ontology, driver, folder: Path, day: date, searches: int,
    judge_llm, details: dict[str, Any], rank: Optional[Callable] = None,
) -> int:
    """Search for known relations, read what is new, and return the number of failures."""
    folder.mkdir(parents=True, exist_ok=True)
    limit = int((config.get("relation_search") or {}).get("documents_per_relation", 3))
    failed = 0
    for item in _plan(config, connection, ontology, folder, day, searches, details, rank):
        tier = connection.execute(
            "SELECT tier FROM frontier WHERE entity_key = ?", (item["object_id"],)).fetchone()
        tier = int(tier["tier"]) if tier else None
        read = new = 0
        results, complete = asyncio.run(_find_reports(config, connection, item, tier, day))
        for result in results:
            if read >= limit:
                break
            try:
                document = make_document(result.document_text(), **document_kwargs_from_result(result))
            except ValueError:
                continue
            document, note = register_version(document, url_key(document), config, connection, day)
            if note:
                details["pages_without_new_text"].append(note)
            if document is None:
                continue
            read += 1
            try:
                outcome = process_document(
                    document, config, connection, llm, ontology, driver,
                    origin_entity=item["object_id"], tier=tier, judge_llm=judge_llm)
                new += not outcome["skipped"]
            except Exception as error:  # noqa: BLE001 - one bad page must not stop the week
                logger.error("document %s failed: %s", document["doc_id"], error)
                failed += 1
        if complete:
            state.record_relation_check(connection, item["edge_key"], day.isoformat())
        details["searched"].append({
            "supplier": item["subject_name"], "customer": item["object_name"],
            "priority": round(item["priority"], 3), "priority_parts": item["priority_parts"],
            "search_complete": complete, "documents_read": read, "new_documents": new})
    return failed


async def _find_reports(
    config: dict[str, Any], connection, item: dict[str, Any], tier: Optional[int], day: date,
) -> tuple[list[SearchResult], bool]:
    """Reports that name both companies and were out by ``day``, newest first.

    One neutral query and one about an ending, so that the search does not only look for
    the end of a relation. The second value is False when a provider failed.
    """
    settings = config.get("relation_search") or {}
    sources = (config.get("expansion") or {}).get("sources") or {}
    concurrency = config.get("concurrency") or {}
    retrieval = (config.get("expansion") or {}).get("retrieval") or {}
    semaphore = asyncio.Semaphore(max(1, concurrency.get("retrieval", 8)))
    path = storage_path(config, "search_results")
    aliases = _company_aliases(config)
    # The week is part of the key: next week the same words are a new search.
    key = f"{item['edge_key']}@{day.isoformat()}"
    cached, found, complete = [], [], True
    sites, excluded = allowed_sites(config), excluded_sites(config)
    async with build_client(concurrency.get("http_timeout_seconds", 20)) as client:
        for template in settings.get("queries") or []:
            words = template.format(supplier=item["subject_name"], customer=item["object_name"])
            for provider in settings.get("providers") or []:
                query = limit_to_sites(words, provider, sites, excluded)
                options = sources.get(provider) or {}
                if provider not in PROVIDERS or not options.get("enabled", False):
                    continue
                sid = state.search_id(key, tier or 0, provider, query)
                if state.search_completed(connection, sid):
                    cached.append(sid)
                    continue
                try:
                    batch = await _run_query(client, semaphore, provider, query, int(
                        settings.get("results_per_query", 10)), options, item["object_id"], tier, sid)
                except Exception as error:  # noqa: BLE001 - the other providers still count
                    logger.warning("%s failed for %s: %s", provider, query, error)
                    state.record_search(connection, sid, key, tier or 0, provider, query,
                                        state.FAILED, error=str(error))
                    complete = False
                    continue
                append_search_results(batch, path)
                state.record_search(connection, sid, key, tier or 0, provider, query,
                                    state.DONE, len({result.url for result in batch}))
                found += batch
        results = _on_time([result for result in load_search_results(path, cached) + found
                            if from_allowed_site(result, sites, excluded)], day)
        await _add_full_text(
            client, semaphore, results, sources,
            max_title_lookups=int(retrieval.get("max_title_lookups_per_entity", 3)))
        await enrich_search_results(results, config, client=client)
        append_search_results(results, path)
    names = [(item[side], origin_name_variants(item[side], aliases))
             for side in ("subject_name", "object_name")]
    return [result for result in results if from_allowed_site(result, [], excluded) and all(
        mentions_entity(result.document_text(), name, variants) for name, variants in names)], complete


def _on_time(results: list[SearchResult], day: date) -> list[SearchResult]:
    """One result per address, without anything that may be from after ``day``."""
    today = datetime.now(timezone.utc).date()
    kept: dict[str, tuple[str, SearchResult]] = {}
    for result in results:
        published = document_kwargs_from_result(result)["published_at"]
        if published is None and day < today or published and published > day.isoformat():
            continue
        kept.setdefault(result.canonical_source_url or result.url, (published or "", result))
    return [result for _, result in sorted(kept.values(), key=lambda pair: pair[0], reverse=True)]
