from contextlib import closing
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from schain import benchmark, benchmark_report, state
from schain.benchmark_diagnostics import (
    allocation, diagnose, exact_causal_oracle, reference_keys, singleton_exact_marginals, structural, synthetic_fixture,
)
from schain.benchmark_theory import freeze_manifest, load_manifest
from schain.expansion.adaptive import ACTIONS
from schain.expansion.aligned import AlignedJournal, CHECKPOINT, optimistic_scores, settings

X = [1., 0, 0, 0, 0, 0, 0, 0]


@pytest.fixture
def db():
    with closing(state.connect(":memory:")) as connection:
        yield connection


def spec(*, confidence=None, scale=1000, gain=1, horizon=4):
    return settings({"confidence": {"parameter_norm_bound": 1., **(confidence or {})},
                     "budget_controller": {"cost_reference_tokens": scale, "gain_coefficient": gain}},
                    horizon=horizon, deterministic=True)


def pick(journal, ids, costs):
    return journal.choose(ids, [X] * len(ids), costs)[0]


def test_action_specific_confidence_and_checkpoint_round_trip(db):
    config = spec(confidence={"failure_probability": .05})
    journal = AlignedJournal(db, config, 6000)
    journal.open("one", ["a", "b"])
    choice = pick(journal, ["a"], [{"full_text": 1000}])
    journal.select(choice)
    journal.settle(1000, "completed_positive", new_edges=5)
    resumed = AlignedJournal(db, config, 6000)
    assert resumed.model.counts == {"snippet": 0, "full_text": 1, "both": 0}
    np.testing.assert_array_equal(resumed.model.b[1], X)
    np.testing.assert_array_equal(resumed.model.A[1], np.eye(8) + np.outer(X, X))
    scores = dict((action, row) for _, action, row in optimistic_scores(resumed.model, [X], config))
    full = scores["full_text"]
    assert full["logdet_ratio"] == pytest.approx(np.log(2))
    assert full["confidence_radius"] == pytest.approx(1 + .5 * np.sqrt(np.log(2) + 2 * np.log(3 / .05)))
    assert full["leverage"] == pytest.approx(.5)
    assert full["predicted_reward"] == pytest.approx(.5)
    assert full["clipped_ucb"] == 1 and full["unclipped_ucb"] > 1
    assert scores["snippet"]["predicted_reward"] == 0
    for _ in range(300):
        resumed.model.update("both", np.ones(8), .3)
    assert all(row["leverage"] >= 0 and np.isfinite(row["unclipped_ucb"])
               for _, _, row in optimistic_scores(resumed.model, [np.ones(8)], config))
    with pytest.raises(ValueError, match="incompatible"):
        AlignedJournal(db, spec(), 6000)


def test_affordability_ties_and_one_update_per_close(db):
    journal = AlignedJournal(db, spec(horizon=4), 4000)
    journal.open("rich", ["a", "b", "c"])
    choice, audit = journal.choose(["b", "a", "c"], [X] * 3,
                                   [{"snippet": 800}, {"snippet": 5000, "both": 800}, {"full_text": 800}])
    assert (choice["document_id"], choice["selected_action"]) == ("a", "both")
    assert not next(row for row in audit if row["estimated_cost"] == 5000)["affordable"]
    journal.select(choice)
    assert journal.price() == 0
    with pytest.raises(ValueError, match="immediate"):
        pick(journal, ["b"], [{"snippet": 800}])
    journal.settle(800, "failed_zero", new_edges=0)
    assert journal.price() == pytest.approx(.4)
    assert pick(journal, ["a"], [{"snippet": 1}]) is None
    queued = pick(journal, ["b"], [{"snippet": 800}])
    journal.select(queued)
    journal.settle(800, "completed_zero", new_edges=0)
    assert journal.remaining == 2400 and journal.current["cumulative_batch_charge"] > 1000
    assert pick(journal, ["c"], [{"snippet": 2000}]) is None  # affordable, but strictly negative surplus
    assert journal.close("test_close") and not journal.close("duplicate_close")
    assert journal.data["queue"] == 600
    resumed = AlignedJournal(db, spec(horizon=4), 4000)
    assert not resumed.open("rich", ["a"])
    assert resumed.open("empty", [])
    resumed.close("empty_arrival")
    assert resumed.data["queue"] == 0 and resumed.remaining == 2400


def test_raw_and_normalized_prices_match():
    with closing(state.connect(":memory:")) as a, closing(state.connect(":memory:")) as b:
        raw = AlignedJournal(a, spec(scale=1, gain=1_000_000), 8000)
        normalized = AlignedJournal(b, spec(scale=1000, gain=1), 8000)
        for journal in (raw, normalized):
            journal.open("first", ["first", "second"])
            journal.select(pick(journal, ["first"], [{"snippet": 1200}]))
            journal.settle(1200, "completed_positive", new_edges=1)
        assert pick(raw, ["second"], [{"both": 800}])["selected_score"] == pytest.approx(
            pick(normalized, ["second"], [{"both": 800}])["selected_score"])


def test_actual_settlement_overrun_and_extension_preserve_open_target(db):
    operational = settings({"confidence": {"mode": "heuristic"}, "budget_controller": {"expected_batches": 4}})
    journal = AlignedJournal(db, operational, 4000)
    journal.sync_nonselection(200)
    journal.open("existing", ["first"])
    journal.select(pick(journal, ["first"], [{"snippet": 500}]))
    journal.settle(750, "censored")
    assert journal.data["charged"] == 750 and journal.data["nonselection"] == 200
    assert journal.remaining == 3050 and journal.model.counts["snippet"] == 0
    extended = AlignedJournal(db, operational, 6000)
    assert extended.current["nominal_batch_target"] == 1000 and extended.remaining == 5050
    extended.close("menu_consumed")
    extended.open("next", [])
    assert extended.current["nominal_batch_target"] == 1500
    events = {kind: json.loads(payload) for kind, payload in db.execute("SELECT kind,payload FROM aligned_events")}
    assert events["budget_extended"]["old_target"] == 1000 and events["budget_extended"]["new_target"] == 1500
    assert events["transaction_settled"]["reservation_overrun"] == 250


@pytest.fixture
def theory(tmp_path, monkeypatch):
    def make(kind="additive", batches=3):
        path = tmp_path / f"{kind}.json"
        freeze_manifest(path, synthetic_fixture(kind, batches))
        return SimpleNamespace(config=Path("config/aligned_theory_benchmark.yaml"), mode="theory-replay",
                               policy="aligned_linucb", seed=42, dataset=path, workspace=tmp_path / "runs",
                               resume=False, replay_order="shuffled", parameter_norm_bound=1.), load_manifest(path)

    monkeypatch.setattr(benchmark, "git_provenance", lambda: {"git_commit": "fixture", "working_source_sha256": "fixture"})
    return make


def test_theory_resume_settles_exactly_once_and_hides_marks(theory, monkeypatch):
    args, archive = theory()
    real = AlignedJournal.select
    interrupted = False

    def pause_at_selection(journal, choice, **kwargs):
        nonlocal interrupted
        assert all("outcomes" not in doc for doc in journal.current["menu"])
        real(journal, choice, **kwargs)
        interrupted = True

    monkeypatch.setattr(AlignedJournal, "select", pause_at_selection)
    first = benchmark.run_arm(args, interrupted=lambda: interrupted)
    assert not first["complete"] and first["known_charged_cost"] == 0
    monkeypatch.setattr(AlignedJournal, "select", real)
    args.resume = True
    resumed = benchmark.run_arm(args)
    assert resumed["complete"] and resumed["run_id"] == first["run_id"] and resumed["actual_input_tokens"] is None
    assert resumed["known_charged_cost"] <= archive["budget"]
    again = benchmark.run_arm(args)
    assert again == resumed
    args.resume = False
    args.workspace = args.workspace / "independent"
    assert benchmark.run_arm(args)["known_charged_cost"] == resumed["known_charged_cost"]


def test_theory_reference_bounds_and_counterexample(theory):
    args, archive = theory("counterexample", 3)
    oracle = exact_causal_oracle(archive)
    greedy = singleton_exact_marginals(archive)
    assert oracle == pytest.approx(3.6) and greedy <= 3
    assert oracle - greedy >= .6 - 1e-10
    assert exact_causal_oracle(archive, shuffled=True) == pytest.approx(oracle)
    signatures = reference_keys(archive)
    result = structural(archive, signatures)
    assert result["theorem_1_overlap_bound"] > 0 and result["theorem_1_repeat_bound"] == 0
    assert allocation(archive, signatures, reference_tokens=1000, order="shuffled")["theorem_2_finite_population_bound"] == 0
    args.policy = "sequential_aligned_linucb"
    assert benchmark.run_arm(args)["complete"]


@pytest.mark.parametrize("kind", ["overlap", "periodic", "stationary"])
def test_synthetic_archive_diagnostics_and_report(theory, kind):
    args, archive = theory(kind, 4)
    report = benchmark.run_arm(args)
    run_dir, = (args.workspace / "theory-replay").iterdir()
    result = diagnose(archive, order="shuffled", database=run_dir / "state.db")
    assert result["allocation"]["theorem_2_finite_population_bound"] >= 0
    assert len(result["allocation"]["opening_price_diagnostics"]) == 4
    assert report["closed_arrivals"] == 4
    assert (benchmark_report.export_comparison(args.workspace) / "theory_repetitions.csv").is_file()
    if kind == "overlap":
        assert result["structural"]["distinct_potential_repeat_keys"] > 0
    assert diagnose({**archive, "outcomes_as_reference": False})["allocation"] is None
    assert allocation(archive, reference_keys(archive), reference_tokens=1000,
                      order="chronological")["temporal_slope_imbalance"] is None


def test_manifest_validation_and_config_rejection(theory):
    args, archive = theory()
    args.parameter_norm_bound = None
    with pytest.raises(ValueError, match="parameter_norm_bound"):
        benchmark.run_arm(args)
    args.parameter_norm_bound = 1.
    args.extend_budget = archive["budget"] + 1000
    with pytest.raises(ValueError, match="manifest budgets"):
        benchmark.run_arm(args)
    archive["budget"] += 1000
    args.dataset.write_text(json.dumps(archive), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_manifest(args.dataset)


def test_theorem_two_nonzero_variance_and_temporal_law():
    archive = synthetic_fixture("periodic", 2)
    doc = archive["arrivals"][0]["candidates"][0]
    doc["charges"] = {"snippet": 1000}
    doc["outcomes"] = {"snippet": {"status": "completed", "keys": ["private"]}}
    archive["arrivals"][0]["candidates"] = [doc]
    signatures = reference_keys(archive)
    shuffled = allocation(archive, signatures, reference_tokens=1000, order="shuffled")
    assert shuffled["integrated_slope_stddev"] == pytest.approx(.1)
    assert shuffled["theorem_2_finite_population_bound"] == pytest.approx(.05)
    law = {"stage_marginals": [{"arrival-0": 1}, {"arrival-1": 1}],
           "conditional_forecasts": {"1": {"2": {"arrival-1": 1}}}}
    chronological = allocation(archive, signatures, reference_tokens=1000, order="chronological", law=law)
    assert chronological["temporal_slope_imbalance"] == [.5, 0]
    assert chronological["conditional_predictability_estimates"][0]["rho_estimate"] == 0
    assert chronological["theorem_2_finite_population_bound"] is None


def test_fixed_charge_adapters_have_independent_state(theory):
    args, archive = theory()
    outputs = [benchmark.run_arm(SimpleNamespace(**{**vars(args), "policy": policy}))
               for policy in ("legacy", "adaptive_linucb", "aligned_linucb", "sequential_aligned_linucb")]
    assert len({row["run_id"] for row in outputs}) == 4
    assert len({row["comparison_sha256"] for row in outputs}) == 1
    assert all(row["complete"] and row["known_charged_cost"] <= archive["budget"] for row in outputs)
    assert sum(outputs[0]["paid_observations"].values()) == 0
