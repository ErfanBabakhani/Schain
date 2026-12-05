import asyncio
import csv
import json
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from schain import benchmark, benchmark_report, state
from schain.benchmark_inputs import ONLINE
from schain.benchmark_online import BenchmarkPaused, RetryAfterClient
from schain.expansion import loop
from schain.expansion.escalation import STAGE_D
from schain.sources import PROVIDERS, retrieve
from schain.sources.base import SearchResult, request_error
from .conftest import DOCUMENT_TEXT, OfflineTokenizer
from .test_selection_benchmark import FakeModel, change, fake_contexts


@pytest.fixture
def online_experiment(tmp_path, monkeypatch):
    config = tmp_path / "online.yaml"
    config.write_text(
        "include: [config/online_selection_benchmark.yaml]\n"
        "seeds: {ev_manufacturers: [BMW]}\n"
        "runtime: {max_minutes: 10}\n"
        "expansion:\n"
        "  max_tier: 2\n"
        "  retrieval: {zero_yield_rescue: false}\n"
        "  search:\n"
        "    defaults: {providers: [general_web]}\n"
        "    tiers:\n"
        "      0: {queries: [{query: 'supplies \"{entity}\"'}]}\n"
        "      1: {queries: [{query: 'supplies \"{entity}\"'}]}\n"
        "  selection: {target_tokens_per_candidate: 100000}\n",
        encoding="utf-8",
    )
    args = SimpleNamespace(config=config, workspace=tmp_path / "arms", mode=ONLINE, policy="legacy",
                           seed=42, budget=200000, warmup=3, batch_size=3, resume=False, session_minutes=0)
    monkeypatch.setattr(benchmark, "git_provenance", lambda: {"git_commit": "test", "working_source_sha256": "test"})
    monkeypatch.setattr(loop, "build_document_contexts", fake_contexts)
    searched, downloaded = [], []

    async def search(_client, query, _limit, _options):
        searched.append(query)
        if query != 'supplies "BMW"':
            return []
        return [SearchResult("general_web", query, f"CATL supplies BMW battery cells in agreement {i}",
                             f"https://fixture.test/{i}", DOCUMENT_TEXT + f" Report {i}.")
                for i in range(3)]

    async def download(_client, url):
        downloaded.append(url)
        return DOCUMENT_TEXT + f" Archived body for {url}. " * 4, 200, None

    monkeypatch.setitem(PROVIDERS, "general_web", search)
    monkeypatch.setattr(retrieve, "fetch_article_text", download)
    return args, searched, downloaded


def run(args, *, model=None, tokenizer=OfflineTokenizer, interrupted=lambda: False):
    return benchmark.run_arm(args, llm_factory=lambda _: model or FakeModel(),
                             tokenizer_factory=lambda _: tokenizer(), interrupted=interrupted)


def run_dir(report):
    return Path(report["effective_config"]["storage"]["state_db"]).parent


def events(report, kind):
    return [event for name, _, event in benchmark_report.online_events(run_dir(report)) if name == kind]


def test_online_discovers_suppliers_with_no_inventory_and_no_cross_arm_leakage(online_experiment, monkeypatch):
    args, searched, downloaded = online_experiment
    legacy_model = FakeModel()
    legacy = run(args, model=legacy_model)
    assert legacy["stop_reason"] == "frontier_exhaustion", legacy["error"]
    supplier_query = 'supplies "Contemporary Amperex Technology Co. Limited"'
    assert supplier_query in searched and len(downloaded) == 3
    assert legacy["new_supplier_relationships"] == 1 and not legacy["complete"]
    assert legacy["requests"] == len(legacy_model.prompts)
    assert legacy["output_tokens"] == 3 * legacy["requests"]

    monkeypatch.setattr(loop, "choose_action",
                        lambda *_args, **_kwargs: ("skip", {"scores": {"skip": 0}, "probabilities": None}))
    adaptive = run(change(args, policy="adaptive_linucb"))
    assert adaptive["stop_reason"] == "frontier_exhaustion", adaptive["error"]
    assert adaptive["input_tokens"] == 0 and adaptive["new_supplier_relationships"] == 0
    assert searched == ['supplies "BMW"', supplier_query]
    assert all(event["cache_hit"] and event["query"] == 'supplies "BMW"'
               and event["cache_origin_policy"] == "legacy" for event in events(adaptive, "search"))
    with closing(state.connect(run_dir(adaptive) / "state.db")) as db:
        assert [row[0] for row in db.execute("SELECT entity_name FROM frontier")] == ["BMW"]
        assert list(state.run_value(db, f"adaptive_model:{adaptive['run_id']}")["counts"].values()) == [0, 0, 0]
    assert run_dir(legacy) != run_dir(adaptive)
    with (run_dir(adaptive) / "minutes.csv").open(newline="", encoding="utf-8") as handle:
        minutes = list(csv.DictReader(handle))
    assert float(minutes[-1]["cumulative_skip"]) == 3
    assert float(minutes[-1]["cumulative_unique_candidates"]) == 3
    output = benchmark_report.export_comparison(args.workspace, token_checkpoints=[0])
    assert (output / "online_token_checkpoints.csv").read_text().count("\n") == 3


def test_online_adaptive_updates_actual_actions_and_reuses_document_cache(online_experiment, monkeypatch):
    args, searched, downloaded = online_experiment
    legacy = run(args)
    assert legacy["stop_reason"] == "frontier_exhaustion", legacy["error"]

    def choose(_model, _context, *, estimated_costs, rng, **_):
        assert set(estimated_costs) == {"snippet", "full_text"}
        value = rng.random()
        action = "full_text" if value > .75 else "snippet" if value > .3 else "skip"
        return action, {"scores": {action: 1, "skip": 0}, "probabilities": None}

    monkeypatch.setattr(loop, "choose_action", choose)
    model = FakeModel()
    adaptive = run(change(args, policy="adaptive_linucb"), model=model)
    assert adaptive["stop_reason"] == "frontier_exhaustion", adaptive["error"]
    assert adaptive["candidate_decisions"] == 3
    assert len(downloaded) == 3 and len(searched) == 2
    assert [row["cache_hit"] for row in events(adaptive, "download")] == [True]
    assert {row["action"] for row in events(adaptive, "learner_updated")} == {"full_text", "snippet"}
    assert adaptive["requests"] == len(model.prompts)
    assert sum(row["input_tokens"] for row in events(adaptive, "input_tokens")) == adaptive["input_tokens"]
    with closing(state.connect(run_dir(adaptive) / "state.db")) as db:
        assert state.run_value(db, f"adaptive_model:{adaptive['run_id']}")["counts"] == {
            "full_text": 1, "snippet": 1, "both": 0,
        }


def test_online_provider_failure_is_frozen_and_reported(online_experiment, monkeypatch):
    args, _, _ = online_experiment
    calls = []

    async def fail(_client, query, _limit, _options):
        calls.append(query)
        request_error.set("missing_environment:BRAVE_SEARCH_API_KEY")
        return []

    monkeypatch.setitem(PROVIDERS, "general_web", fail)
    legacy = run(args)
    adaptive = run(change(args, policy="adaptive_linucb"))
    assert len(calls) == 1
    for arm in (legacy, adaptive):
        assert arm["stop_reason"] == "provider_failure" and not arm["complete"]
        assert "BRAVE_SEARCH_API_KEY" in arm["error"] and arm["input_tokens"] == 0


def test_online_interruption_reuses_recorded_retrieval_and_resumes_once(online_experiment, monkeypatch):
    args, searched, downloaded = online_experiment
    interrupted = False
    process = loop.process_document

    def interrupt_after_document(*args, **kwargs):
        nonlocal interrupted
        result = process(*args, **kwargs)
        interrupted = True
        return result

    monkeypatch.setattr(loop, "process_document", interrupt_after_document)
    model = FakeModel()
    first = run(args, model=model, interrupted=lambda: interrupted)
    assert first["stop_reason"] == "external_interruption", first["error"]
    assert first["candidates_successfully_processed"] == 1
    assert len(searched) == 1 and len(downloaded) == 3
    monkeypatch.setattr(loop, "process_document", process)
    second = run(change(args, resume=True), model=model)
    assert second["stop_reason"] == "frontier_exhaustion", second["error"]
    assert second["run_id"] == first["run_id"]
    assert second["candidates_successfully_processed"] == 3
    assert len(events(second, "learner_updated")) == 0
    assert len(searched) == 2 and len(downloaded) == 3
    assert second["requests"] == len(model.prompts)


def test_online_cumulative_budget_and_time_extensions_are_audited(online_experiment):
    args, _, _ = online_experiment

    class DenyValidation(OfflineTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            if "for each candidate, decide" in messages[-1]["content"].lower():
                return range(12000)
            return super().apply_chat_template(messages, **kwargs)

    args = change(args, budget=10000)
    first = run(args, tokenizer=DenyValidation)
    assert first["stop_reason"] == "token_budget" and 0 < first["input_tokens"] < 10000, first["error"]
    assert first["first_rejected_request"] and not first["complete"]
    with pytest.raises(ValueError, match="already consumed"):
        run(change(args, resume=True, extend_budget=1), tokenizer=DenyValidation)
    second = run(change(args, resume=True, extend_budget=60000, extend_minutes=20), tokenizer=DenyValidation)
    assert second["stop_reason"] == "frontier_exhaustion", second["error"]
    assert second["run_id"] == first["run_id"] and second["input_tokens"] > first["input_tokens"]
    assert second["input_token_budget"] == 60000 and second["active_minutes"] == 20
    history, = second["limit_history"]
    assert history["input_tokens"] == first["input_tokens"]
    assert (history["old_minutes"], history["new_minutes"]) == (10, 20)
    assert json.loads((run_dir(second) / "experiment.json").read_text())["input_token_budget"] == 10000


def test_online_resumes_pending_adaptive_batch_and_learner_without_new_decisions(online_experiment, monkeypatch):
    args, _, _ = online_experiment
    assert run(args)["stop_reason"] == "frontier_exhaustion"
    args = change(args, policy="adaptive_linucb")
    monkeypatch.setattr(loop, "choose_action", lambda *_args, **_kwargs: (
        "snippet", {"scores": {"snippet": 1, "skip": 0}, "probabilities": None},
    ))
    process = loop.process_document
    interrupted = False

    def interrupt_after_document(*args, **kwargs):
        nonlocal interrupted
        document_summary = process(*args, **kwargs)
        interrupted = True
        return document_summary

    monkeypatch.setattr(loop, "process_document", interrupt_after_document)
    model = FakeModel()
    first = run(args, model=model, interrupted=lambda: interrupted)
    assert first["stop_reason"] == "external_interruption", first["error"]
    assert first["candidate_decisions"] == 3
    assert first["candidates_successfully_processed"] == 1
    assert len(events(first, "learner_updated")) == 1

    monkeypatch.setattr(loop, "process_document", process)
    monkeypatch.setattr(loop, "choose_action", lambda *a, **k: pytest.fail("reselected a saved decision"))
    second = run(change(args, resume=True), model=model)
    assert second["stop_reason"] == "frontier_exhaustion", second["error"]
    assert second["candidate_decisions"] == second["candidates_successfully_processed"] == 3
    assert [event["model"]["counts"]["snippet"] for event in events(second, "learner_updated")] == [1, 2, 3]
    assert sum("never combine evidence across document IDs" in prompt for prompt in model.prompts) == 1
    assert second["requests"] == len(model.prompts)


def test_online_interrupted_download_preserves_durable_outcomes(online_experiment, monkeypatch):
    args, searched, downloaded = online_experiment
    fetch = retrieve.fetch_article_text
    paused = True

    async def interrupt_download(client, url):
        if paused and downloaded:
            raise BenchmarkPaused("fixture interruption after the first download")
        return await fetch(client, url)

    monkeypatch.setattr(retrieve, "fetch_article_text", interrupt_download)
    first = run(args)
    assert first["stop_reason"] == "external_interruption" and first["requests"] == 0
    assert len(events(first, "download")) == 1 and events(first, "retrieval_aborted")
    paused = False
    second = run(change(args, resume=True))
    assert second["stop_reason"] == "frontier_exhaustion", second["error"]
    assert second["run_id"] == first["run_id"]
    assert len(searched) == 2 and len(downloaded) == 3
    assert sum(event["cache_hit"] for event in events(second, "download")) == 1


def test_online_resume_can_extend_an_exhausted_active_time_limit(online_experiment):
    args, searched, _ = online_experiment
    args.config.write_text(args.config.read_text(encoding="utf-8").replace("max_minutes: 10", "max_minutes: 0.000001"),
                           encoding="utf-8")
    first = run(args)
    assert first["stop_reason"] == "time_limit" and not searched and first["requests"] == 0
    second = run(change(args, resume=True, extend_minutes=10))
    assert second["stop_reason"] == "frontier_exhaustion", second["error"]
    assert second["run_id"] == first["run_id"] and second["elapsed_seconds"] >= first["elapsed_seconds"]
    assert second["elapsed_seconds"] < 60 and second["active_minutes"] == 10


def test_online_query_planner_uses_the_strict_ledger(online_experiment, monkeypatch):
    args, searched, _ = online_experiment
    monkeypatch.setattr(loop, "_escalation_stages_for", lambda *_: [STAGE_D])
    model = FakeModel()
    args = change(args, budget=10)
    first = run(args, model=model)
    assert first["stop_reason"] == "token_budget", first["error"]
    assert not searched and not model.prompts and first["first_rejected_request"]
    second = run(change(args, resume=True, extend_budget=200000), model=model)
    assert second["stop_reason"] == "frontier_exhaustion", second["error"]
    assert searched and len(model.prompts) == second["requests"] == 1
    assert events(second, "model_started")[0]["phase"] == "retrieval"
    assert second["phases"]["retrieval"]["input_tokens"] == second["input_tokens"] > 0


@pytest.mark.parametrize(("delay", "expected"), [("0", [429, 200]), ("120", [429])])
def test_online_retry_after_is_bounded(delay, expected):
    calls = []

    async def get(_url):
        status = 200 if calls else 429
        calls.append(status)
        return SimpleNamespace(status_code=status, headers={"Retry-After": delay})

    client = RetryAfterClient(SimpleNamespace(get=get), 20, lambda: None)
    response = asyncio.run(client.get("https://fixture.test"))
    assert response.status_code == expected[-1] and calls == expected
