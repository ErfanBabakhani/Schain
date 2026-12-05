"""Durable retrieval and event storage for the online Expand comparison."""

import asyncio
from collections import defaultdict
from contextlib import closing, contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import math
import sqlite3
import threading
import time
from uuid import uuid4

import pandas as pd

from . import state
from .benchmark_inputs import digest, restore_result, result_row
from .documents import normalize_url
from .kg.support import contextualize_facts
from .run_config import _safe
from .sources.base import request_error

CACHE_VERSION = 1
_retries = ContextVar("online_retrieval_retries", default=0)
_http_status = ContextVar("online_retrieval_http_status", default=None)


def now():
    return datetime.now(timezone.utc).isoformat()


def retrieval_identity(config, provenance):
    expansion = config["expansion"]
    return digest([CACHE_VERSION, provenance, _safe({
        "sources": expansion.get("sources"), "search": expansion.get("search"),
        "retrieval": expansion.get("retrieval"), "concurrency": config.get("concurrency"),
    })])


class RetrievalError(RuntimeError):
    """An unavailable outcome, including a failure replayed from the cache."""


class BenchmarkPaused(RuntimeError):
    stop_reason = "pause_requested"


class RetryAfterClient:
    """Use the native client with one bounded retry if the server advertises a delay."""

    def __init__(self, client, wait_limit, check_time):
        self.client, self.wait_limit, self.check_time = client, wait_limit, check_time

    async def get(self, *args, **kwargs):
        self.check_time()
        response = await self.client.get(*args, **kwargs)
        _http_status.set(response.status_code)
        delay = response.headers.get("Retry-After")
        if response.status_code in (429, 503) and delay:
            try:
                seconds = (float(delay) if delay.isdecimal() else
                           (parsedate_to_datetime(delay) - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                return response
            if max(0, seconds) <= self.wait_limit:
                _retries.set(_retries.get() + 1)
                await asyncio.sleep(max(0, seconds))
                self.check_time()
                response = await self.client.get(*args, **kwargs)
                _http_status.set(response.status_code)
        return response

    async def head(self, *args, **kwargs):
        self.check_time()
        response = await self.client.head(*args, **kwargs)
        _http_status.set(response.status_code)
        return response


class OnlineBenchmark:
    online = True

    def __init__(self, cache_path, fingerprint, run_dir, policy, run_id, tokenizer,
                 event_sink, elapsed, check_time):
        self.cache_path, self.fingerprint = cache_path, fingerprint
        self.policy, self.run_id, self.tokenizer = policy, run_id, tokenizer
        self.event_sink, self.elapsed = event_sink, elapsed
        self.check_time = check_time
        self.events_path = run_dir / "online_events.sqlite3"
        self.pending = {}
        self.company_names = {}
        for path, schema in (
            (cache_path, """CREATE TABLE IF NOT EXISTS outcomes (
                key TEXT PRIMARY KEY, version INTEGER NOT NULL, kind TEXT NOT NULL,
                config_sha256 TEXT NOT NULL, request TEXT NOT NULL,
                response TEXT NOT NULL, response_sha256 TEXT NOT NULL,
                recorded_at TEXT NOT NULL, origin_policy TEXT NOT NULL, origin_run TEXT NOT NULL
            )"""),
            (self.events_path, """CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, kind TEXT NOT NULL, timestamp TEXT NOT NULL,
                active_seconds REAL NOT NULL, payload TEXT NOT NULL
            ); CREATE TABLE IF NOT EXISTS seen (
                kind TEXT NOT NULL, key TEXT NOT NULL, PRIMARY KEY(kind, key)
            )"""),
        ):
            with closing(sqlite3.connect(path, timeout=30)) as db:
                # The workspace can move between Slurm nodes between sessions.
                db.execute("PRAGMA journal_mode=DELETE")
                db.executescript(schema)
        with closing(sqlite3.connect(cache_path, timeout=30)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS cache_identity (sha256 TEXT PRIMARY KEY)")
            previous = db.execute("SELECT sha256 FROM cache_identity").fetchone()
            if previous and previous[0] != fingerprint:
                raise ValueError("shared online cache uses different retrieval settings or code")
            db.execute("INSERT OR IGNORE INTO cache_identity VALUES (?)", (fingerprint,))

    def emit(self, kind, **payload):
        with closing(sqlite3.connect(self.events_path, timeout=30)) as db, db:
            self._emit(db, kind, payload)

    @contextmanager
    def activity_clock(self):
        stopped = threading.Event()

        def heartbeat():
            while not stopped.wait(5):
                self.emit("heartbeat")

        worker = threading.Thread(target=heartbeat, daemon=True)
        worker.start()
        try:
            yield
        finally:
            stopped.set()
            worker.join()

    def _emit(self, db, kind, payload):
        company = payload.get("company_id")
        if kind == "frontier_claimed":
            self.company_names[company] = payload["company"]
        if company:
            payload.setdefault("company", self.company_names.get(company, company))
        db.execute("INSERT INTO events(kind,timestamp,active_seconds,payload) VALUES (?,?,?,?)",
                   (kind, now(), self.elapsed(), json.dumps({
                       "policy": self.policy, "run_id": self.run_id, **payload,
                   }, ensure_ascii=False)))

    def _new(self, db, kind, keys):
        added = []
        for key in sorted(keys):
            if db.execute("INSERT OR IGNORE INTO seen VALUES (?,?)", (kind, key)).rowcount:
                added.append(key)
        return added

    def event(self, entity, tier, result, outcome, **detail):
        self.event_sink(entity, tier, result, outcome, **detail)
        source = normalize_url(result.canonical_source_url or result.url) or result.url
        with closing(sqlite3.connect(self.events_path, timeout=30)) as db, db:
            unique = outcome == "canonical_candidate" and bool(self._new(db, "candidate", {source}))
            self._emit(db, "candidate", {
                "company_id": entity, "tier": tier, "outcome": outcome, "unique": unique,
                "url": result.url, "canonical_url": result.canonical_source_url,
                "title": result.title, "snippet": result.snippet, "provider": result.provider,
                "query": result.query, "rank": result.provider_rank, **detail,
            })

    def client(self, client, config):
        wait_limit = min(20, config.get("concurrency", {}).get("http_timeout_seconds", 20))
        return RetryAfterClient(client, wait_limit, self.check_time)

    async def _outcome(self, kind, request, context, resolve):
        key = digest([CACHE_VERSION, self.fingerprint, kind, request])
        start, started = now(), time.monotonic()
        context = {**context, "request_id": uuid4().hex}
        self.emit("retrieval_started", **context, retrieval_kind=kind, cache_key=key)
        lock = self.pending.setdefault(key, asyncio.Lock())
        async with lock:
            with closing(sqlite3.connect(self.cache_path, timeout=30)) as db:
                record = db.execute("SELECT response,response_sha256,recorded_at,origin_policy,origin_run "
                                    "FROM outcomes WHERE key=?", (key,)).fetchone()
                hit = record is not None
                if not hit:
                    try:
                        self.check_time()
                        _retries.set(0)
                        _http_status.set(None)
                        outcome = await resolve()
                    except BaseException as error:
                        self.emit("retrieval_aborted", **context, retrieval_kind=kind, cache_key=key,
                                  cache_hit=False, started_at=start, ended_at=now(),
                                  duration_seconds=time.monotonic() - started, error=type(error).__name__)
                        raise
                    outcome["retries"] = _retries.get()
                    outcome.setdefault("http_status", _http_status.get())
                    encoded = json.dumps(outcome, ensure_ascii=False)
                    record = encoded, digest(outcome), now(), self.policy, self.run_id
                    with db:
                        db.execute("INSERT INTO outcomes VALUES (?,?,?,?,?,?,?,?,?,?)", (
                            key, CACHE_VERSION, kind, self.fingerprint, json.dumps(_safe(request)), *record,
                        ))
                encoded, sha, recorded_at, origin_policy, origin_run = record
                outcome = json.loads(encoded)
                if digest(outcome) != sha:
                    raise ValueError("online retrieval cache content hash mismatch")
        self.pending.pop(key, None)
        code = outcome.get("error")
        status = "empty" if outcome.get("result_count") == 0 else "success"
        if code:
            blocked = outcome.get("http_status") in (401, 403, 429) or code.startswith(
                ("missing_environment:", "provider_challenge"),
            )
            status = "partial" if outcome.get("result_count") else "blocked" if blocked else "failed"
        self.emit(kind, **context, cache_hit=hit, cache_key=key, cache_version=CACHE_VERSION,
                  cache_origin_policy=origin_policy, cache_origin_run=origin_run,
                  recorded_at=recorded_at, response_sha256=sha, started_at=start, ended_at=now(),
                  duration_seconds=time.monotonic() - started, status=status, error=code,
                  http_status=outcome.get("http_status"), retries=0 if hit else outcome["retries"],
                  recorded_retries=outcome["retries"], result_count=outcome.get("result_count"),
                  content_sha256=outcome.get("content_sha256"), artifact=f"{self.cache_path.name}#{key}")
        return outcome, key, hit

    async def search(self, provider, query, max_results, options, company, tier, fetch, *, purpose="discovery"):
        backend = options.get("backend", "duckduckgo" if provider == "general_web" else provider)
        request = {"provider": provider, "backend": backend, "query": query, "max_results": max_results,
                   "options": _safe(options), "options_sha256": digest(options)}

        async def resolve():
            request_error.set(None)
            try:
                results = await fetch()
            except Exception as error:
                if getattr(error, "stop_reason", None):
                    raise
                return {"error": request_error.get() or type(error).__name__, "result_count": 0, "rows": []}
            return {"error": request_error.get(), "result_count": len(results),
                    "rows": [result_row(result) for result in results]}

        outcome, key, hit = await self._outcome("search", request, {
            "provider": provider, "backend": backend, "query": query, "max_results": max_results,
            "company_id": company, "tier": tier, "purpose": purpose,
        }, resolve)
        if outcome["error"] and not outcome["rows"]:
            code = outcome["error"]
            if outcome.get("http_status"):
                code = f"{code} (HTTP {outcome['http_status']})"
            raise RetrievalError(f"{provider}/{backend}: {code}")
        results = [restore_result(row) for row in outcome["rows"]]
        for result in results:
            result._online_search_artifact = f"{self.cache_path.name}#{key}"
            result._online_search_hit = hit
        return results

    async def download(self, target, result, fetch, action):
        async def resolve():
            text, status, error = await fetch()
            return {"text": text, "http_status": status, "error": error,
                    "content_sha256": digest(text) if text else None}

        outcome, _, _ = await self._outcome("download", normalize_url(target) or target, {
            "url": target, "company_id": result.entity_key, "tier": result.tier,
            "query": result.query, "provider": result.provider, "action": action,
        }, resolve)
        return outcome["text"], outcome["http_status"], outcome["error"]

    def recorded_provider_body(self, artifact, result):
        """Look up the selected candidate's provider-supplied body in its own search response."""
        filename, key = artifact.split("#", 1)
        if filename != self.cache_path.name:
            raise ValueError("provider-body reference is outside this online retrieval cache")
        with closing(sqlite3.connect(self.cache_path, timeout=30)) as db:
            row = db.execute("SELECT response,response_sha256 FROM outcomes WHERE key=? AND kind='search' AND config_sha256=?",
                             (key, self.fingerprint)).fetchone()
        if row is None:
            raise ValueError("the selected search response is missing from the shared retrieval cache")
        outcome = json.loads(row[0])
        if digest(outcome) != row[1]:
            raise ValueError("online retrieval cache content hash mismatch")
        for item in outcome["rows"]:
            saved = restore_result(item)
            if (saved.provider, saved.query, saved.url) == (result.provider, result.query, result.url):
                return saved.cached_full_text or saved.text
        raise ValueError("selected provider body does not belong to its frozen search response")

    async def canonical(self, result, resolve_url):
        async def resolve():
            url = await resolve_url()
            return {"canonical_url": url, "error": None if url else "canonical_unresolved"}

        outcome, _, _ = await self._outcome("canonical", [normalize_url(result.url) or result.url,
                                                   result.publisher_url], {
            "url": result.url, "provider": result.provider, "query": result.query,
            "company_id": result.entity_key, "tier": result.tier,
        }, resolve)
        return outcome["canonical_url"]

    def retrieval_failed(self):
        with closing(sqlite3.connect(self.events_path)) as db:
            row = db.execute("""SELECT payload FROM events WHERE
                (kind IN ('search', 'download_unavailable') AND json_extract(payload,'$.error') IS NOT NULL)
                OR (kind IN ('download', 'canonical') AND
                    (json_extract(payload,'$.http_status') IN (401,403,429) OR
                     json_extract(payload,'$.http_status') >= 500 OR
                     json_extract(payload,'$.error') IN ('TIMEOUT','FETCH_FAILED')))
                ORDER BY id LIMIT 1""").fetchone()
        return json.loads(row[0]) if row else None

    def graph(self, connection, ontology, *, doc_id=None):
        from .benchmark_report import company_alias_ids, relationships, resolve_id

        facts_path = self.events_path.parent / "facts.parquet"
        if not facts_path.exists():
            return
        facts = pd.read_parquet(facts_path, filters=[("doc_id", "=", doc_id)] if doc_id else None)
        aliases = company_alias_ids(ontology)
        seeds = {row[0] for row in connection.execute("SELECT entity_key FROM frontier WHERE tier=0")}
        nodes, companies, edges = set(), set(), set()
        for row in facts.itertuples():
            subject, object_ = (resolve_id(key, aliases) for key in (row.subject_id, row.object_id))
            nodes.update((subject, object_))
            companies.update(key for key in (subject, object_) if key.startswith("company:"))
            edges.add(json.dumps([subject, row.relation, object_]))
        supported = relationships(contextualize_facts(facts, state.document_origins(connection)),
                                  aliases, require_witness=True)
        ledger = state.run_value(connection, f"input_budget:{self.run_id}", {})
        with closing(sqlite3.connect(self.events_path, timeout=30)) as db, db:
            new = {kind: self._new(db, kind, keys) for kind, keys in {
                "nodes": nodes - seeds, "companies": companies - seeds, "edges": edges,
                "supply_edges": {json.dumps(key) for key in supported},
            }.items()}
            if any(new.values()):
                self._emit(db, "graph", {"input_tokens": ledger.get("spent_estimate", 0), **new})


def last_activity(run_dir):
    path = run_dir / "online_events.sqlite3"
    if path.exists():
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            row = db.execute("SELECT MAX(active_seconds) FROM events").fetchone()
            return row[0] or 0
    return 0


def limits(connection, manifest, *, extend_budget=None, extend_minutes=None):
    """Apply an explicit increase and its audit row in the same SQLite transaction."""
    run_id = manifest["run_id"]
    key = f"input_budget:{run_id}"
    connection.execute("""CREATE TABLE IF NOT EXISTS online_limit_history (
        id INTEGER PRIMARY KEY, changed_at TEXT NOT NULL, old_budget INTEGER NOT NULL,
        new_budget INTEGER NOT NULL, old_minutes REAL NOT NULL, new_minutes REAL NOT NULL,
        input_tokens INTEGER NOT NULL
    )""")
    row = connection.execute("SELECT new_budget,new_minutes FROM online_limit_history ORDER BY id DESC LIMIT 1").fetchone()
    previous_budget, previous_minutes = row or (manifest["input_token_budget"], manifest["active_minutes"])
    budget = previous_budget if extend_budget is None else extend_budget
    minutes = previous_minutes if extend_minutes is None else extend_minutes
    ledger = state.run_value(connection, key, {})
    consumed = ledger.get("spent_estimate", 0)
    if budget < consumed:
        raise ValueError(f"token ceiling cannot be below {consumed} already consumed tokens")
    if budget < previous_budget or minutes < previous_minutes or not math.isfinite(minutes):
        raise ValueError("online resume limits may only increase")
    if budget != previous_budget or minutes != previous_minutes:
        with connection:
            connection.execute("""INSERT INTO online_limit_history
                (changed_at,old_budget,new_budget,old_minutes,new_minutes,input_tokens) VALUES (?,?,?,?,?,?)""",
                (now(), previous_budget, budget, previous_minutes, minutes, consumed))
            if ledger and budget > previous_budget:
                ledger["limit"] = budget
                ledger.pop("first_rejection", None)
                connection.execute("UPDATE expansion_run_state SET value=? WHERE key=?", (json.dumps(ledger), key))
    return budget, minutes


def checkpoint_adaptive(connection, plan_key, plan, *updates):
    """Commit a pending action plan together with the corresponding learner progress."""
    with connection:
        connection.executemany(
            "INSERT INTO expansion_run_state VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            [(key, json.dumps(value)) for key, value in ((plan_key, plan), *updates)],
        )


def reset_prompt_cache(config):
    """Optional vLLM management request. It does not invoke model inference."""
    import os
    import httpx

    llm = config["llm"]
    if llm.get("provider") != "local" or llm.get("backend", "vllm") != "vllm":
        raise ValueError("prompt-cache reset requires the configured local vLLM backend")
    endpoint = llm.get("base_url") or os.environ.get("LLM_API_BASE_URL") or "http://localhost:8000/v1"
    key = os.environ.get("LLM_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else None
    try:
        response = httpx.post(endpoint.rstrip("/").removesuffix("/v1") + "/reset_prefix_cache",
                              headers=headers, timeout=10)
        response.raise_for_status()
    except httpx.HTTPError as error:
        status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else type(error).__name__
        raise RuntimeError(f"vLLM prompt-cache reset failed ({status}). Check the server management endpoint.") from None
