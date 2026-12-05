from contextlib import closing

import pytest

from schain import state
from schain.benchmark_diagnostics import read_events
from schain.expansion import aligned, aligned_expand, loop
from .test_online_selection_benchmark import online_experiment, run, run_dir
from .test_selection_benchmark import FakeModel, change, fake_contexts


def configured(online_experiment, monkeypatch, *, cap=None):
    args, searched, downloaded = online_experiment
    yaml = args.config.read_text(encoding="utf-8").replace("online_selection_benchmark.yaml", "aligned_live_benchmark.yaml")
    yaml += "benchmark:\n  aligned_selection:\n    budget_controller: {gain_coefficient: 100}\n"
    if cap is not None:
        yaml += f"    cost_model: {{transaction_token_cap: {cap}}}\n"
    args.config.write_text(yaml, encoding="utf-8")
    monkeypatch.setattr(loop, "choose_action", lambda *a, **k: ("skip", {"scores": {"skip": 0}, "probabilities": None}))
    baseline = run(change(args, policy="adaptive_linucb"))
    assert baseline["stop_reason"] == "frontier_exhaustion", baseline["error"]
    monkeypatch.setattr(aligned_expand, "build_document_contexts", fake_contexts)
    return change(args, policy="aligned_linucb"), baseline, searched, downloaded


def journal_rows(report, kind):
    return [row for event, row in read_events(run_dir(report) / "state.db") if event == kind]


def test_aligned_live_uses_all_three_modes_with_immediate_feedback(online_experiment, monkeypatch):
    args, baseline, searched, downloaded = configured(online_experiment, monkeypatch)
    history_sizes = []

    def contexts(candidates, *args, **kwargs):
        assert all(result.text is None and result.cached_full_text is None for result in candidates)
        history_sizes.append(len(kwargs["history"]))
        return fake_contexts(candidates)

    def prefer_distinct_modes(model, contexts, spec):
        preferred = aligned.ACTIONS[sum(model.counts.values()) % 3]
        for i, action, score in real(model, contexts, spec):
            yield i, action, {**score, "clipped_ucb": 1 if action == preferred else 0}

    real = aligned.optimistic_scores
    monkeypatch.setattr(aligned_expand, "build_document_contexts", contexts)
    monkeypatch.setattr(aligned, "optimistic_scores", prefer_distinct_modes)
    model = FakeModel()
    report = run(args, model=model)
    assert report["stop_reason"] == "frontier_exhaustion", report["error"]
    assert report["comparison_sha256"] == baseline["comparison_sha256"]
    assert report["paid_observations"] == {"snippet": 1, "full_text": 1, "both": 1}
    assert history_sizes == [0, 1, 2]
    assert len(downloaded) == 2 and len(searched) == 2 and report["new_supplier_relationships"] == 1
    decisions = journal_rows(report, "decision_selected")
    assert [row["selected_action"] for row in decisions] == ["snippet", "full_text", "both"]
    assert [row["action_observation_count"] for row in decisions] == [0, 0, 0]
    rows = journal_rows(report, "transaction_settled")
    assert rows[0]["graph_version_before"] != rows[0]["graph_version_after"]
    assert sum(row["actual_charged_cost"] for row in rows) == report["input_tokens"]
    assert report["nonselection_input_tokens"] == report["unsettled_input_tokens"] == 0
    assert len(journal_rows(report, "arrival_closed")) == 2
    assert "Full document:" in "\n".join(model.prompts)
    assert "never combine evidence across document IDs" not in "\n".join(model.prompts)
    assert any(row["directly_attributed_keys"] for row in rows)


def test_aligned_live_refuses_ambiguous_dispatch_until_explicit_reconciliation(online_experiment, monkeypatch):
    args, _, _, _ = configured(online_experiment, monkeypatch)
    process = aligned_expand.process_document

    def interrupted(document, config, connection, llm, *a, **kw):
        llm.invoke("fixture charged request")
        raise KeyboardInterrupt

    monkeypatch.setattr(aligned_expand, "process_document", interrupted)
    model = FakeModel()
    first = run(args, model=model)
    assert first["stop_reason"] == "external_interruption" and first["input_tokens"] > 0
    assert first["pending_decision"] == 1 and first["unsettled_input_tokens"] == first["input_tokens"]
    monkeypatch.setattr(aligned_expand, "process_document", process)
    second = run(change(args, resume=True), model=model)
    assert second["stop_reason"] == "unresolved_transaction" and len(model.prompts) == 1
    assert second["input_tokens"] == first["input_tokens"] and second["pending_decision"] == 1
    third = run(change(args, resume=True, acknowledge_censored=1), model=model)
    assert third["pending_decision"] is None and third["unsettled_input_tokens"] == 0
    assert third["transaction_outcomes"]["censored"] == 1
    failed, = [row for row in journal_rows(third, "transaction_settled") if row["transaction_status"] == "censored"]
    assert failed["reward"] is None and failed["actual_charged_cost"] == first["input_tokens"]
    assert first["run_id"] == third["run_id"]


def test_aligned_live_recovers_resolved_document_before_settlement(online_experiment, monkeypatch):
    args, _, _, _ = configured(online_experiment, monkeypatch)
    finish = aligned_expand._finish

    def interrupt(*a, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(aligned_expand, "_finish", interrupt)
    model = FakeModel()
    first = run(args, model=model)
    assert first["stop_reason"] == "external_interruption", first["error"]
    assert first["candidates_successfully_processed"] == 0 and first["input_tokens"] > 0
    monkeypatch.setattr(aligned_expand, "_finish", finish)
    resumed = run(change(args, resume=True), model=model)
    assert resumed["stop_reason"] == "frontier_exhaustion", resumed["error"]
    settled = journal_rows(resumed, "transaction_settled")
    assert len({row["decision_id"] for row in settled}) == len(settled) == 3
    assert sum(resumed["paid_observations"].values()) == 3
    assert sum(row["actual_charged_cost"] for row in settled) == resumed["input_tokens"]
    with closing(state.connect(run_dir(resumed) / "state.db")) as db:
        assert db.execute("SELECT MAX(attempts) FROM documents").fetchone()[0] == 1


def test_aligned_transaction_cap_preserves_the_global_gate(online_experiment, monkeypatch):
    args, _, _, _ = configured(online_experiment, monkeypatch, cap=10)
    model = FakeModel()
    report = run(args, model=model)
    assert report["stop_reason"] == "candidate_errors", report["error"]
    assert report["input_tokens"] == 0 and report["first_rejected_request"] is None and not model.prompts
    assert sum(report["paid_observations"].values()) == 0 and report["transaction_outcomes"] == {"censored": 3}
    assert all(row["reservation_refund"] == 10 and row["reward"] is None
               for row in journal_rows(report, "transaction_settled"))
