"""The GPU script, from the plan to the tables, with a made-up model and no server."""
from __future__ import annotations

import contextlib
import importlib.util
import json
import re

import pytest

from schain.__main__ import main
from schain.weekly.replay import score_weeks
from schain.weekly.synthetic import World, write_texts

from .conftest import REPO_ROOT, StubLLM


@pytest.fixture
def gpu_day():
    spec = importlib.util.spec_from_file_location("gpu_day", REPO_ROOT / "scripts/gpu_day.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SentenceLLM(StubLLM):
    """Reads "A supplies B with ..." and nothing else."""

    def _answer(self, prompt):
        answer = super()._answer(prompt)
        if answer != self.extraction:
            return answer
        found = re.search(r"^((\w+ \w+) supplies (\w+ \w+) with [\w ]+\.)", prompt.rsplit("Input text:", 1)[-1], re.M)
        if not found:
            return json.dumps({"nodes": [], "relationships": []})
        sentence, supplier, customer = found.groups()
        return json.dumps({
            "nodes": [{"id": n, "label": "Company", "properties": {"name": n}} for n in (supplier, customer)],
            "relationships": [{"type": "suppliesTo", "start_node_id": supplier, "end_node_id": customer,
                               "properties": {"evidence": sentence, "status": "active"}}]})


@pytest.fixture
def inputs(tmp_path):
    weeks = tmp_path / "weeks"
    write_texts(World(relations=3, weeks=3, running_at_start=1, mention_rate=1, end_rate=0, copies=0), 1, weeks)
    texts = tmp_path / "texts"
    texts.mkdir()
    (texts / "w01.txt").write_text("Published: 2026-01-05\n\nAlder Forge supplies Brant Forge with discs.\n",
                                   encoding="utf-8")
    return texts, weeks


def test_the_plan_starts_nothing(gpu_day, inputs, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gpu_day.subprocess, "Popen", lambda *a, **k: pytest.fail("a server was started"))
    monkeypatch.setattr(gpu_day, "schain", lambda *a, **k: pytest.fail("a run was started"))
    assert gpu_day.main(["--texts", str(inputs[0]), "--output", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "Nothing was started" in out and "left out: synthetic weeks" in out
    assert not (tmp_path / "out").exists()


def test_stop_and_continue(gpu_day, inputs, tmp_path, monkeypatch, capsys):
    texts, weeks = inputs
    out, calls, started = tmp_path / "out", [], []
    monkeypatch.setattr("schain.__main__.build_llm", lambda config: SentenceLLM())
    monkeypatch.setattr("schain.__main__.build_judge_llm", lambda config: None)

    def run(*arguments, log):
        calls.append(arguments[0])
        assert main(list(arguments)) == 0

    @contextlib.contextmanager
    def servers(group, logs):
        started.append(group)
        yield

    monkeypatch.setattr(gpu_day, "schain", run)
    monkeypatch.setattr(gpu_day, "Servers", servers)
    monkeypatch.setattr(gpu_day, "RUNS", {name: gpu_day.RUNS[name] for name in (
        "old model, old prompts", "synthetic weeks")})
    command = ["--texts", str(texts), "--weeks", str(weeks), "--output", str(out), "--repeats", "1", "--go"]
    assert gpu_day.main(command) == 0
    assert started == ["old", "new with judge"]
    assert calls.count("ingest") == 1 and calls.count("update") == len(list((weeks / "weeks").iterdir()))
    result = json.loads((out / "tune/synthetic-weeks/1/result.json").read_text(encoding="utf-8"))
    assert result["scores"]["relations_never_found"] == 0
    assert result["scores"]["accuracy"] == 1
    page = (out / "tables.md").read_text(encoding="utf-8")
    assert "old model, old prompts (tune)" in page and "Synthetic weeks" in page

    calls.clear()
    assert gpu_day.main(command) == 0 and calls == []      # nothing is repeated
    monkeypatch.setattr(gpu_day, "schain", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no memory")))
    assert gpu_day.main([*command, "--final", "synthetic weeks"]) == 1
    assert "no memory" in capsys.readouterr().err


def test_every_run_has_its_own_storage_and_models(gpu_day, tmp_path):
    from schain.config import load_config

    seen = set()
    for name, (servers, kind, settings) in gpu_day.RUNS.items():
        config = load_config(gpu_day.write_config(tmp_path / gpu_day.slug(name), servers, settings, kind == "weeks"))
        seen.add(config["storage"]["state_db"])
        assert config["llm"]["model"] == gpu_day.SERVERS[servers][0][0]
        assert bool(config["judge_llm"]) == (servers == "new with judge")
        assert config["temporal"]["read_products_and_changes"] is ("old prompts" not in name)
        assert config["validation"]["evidence"]["require_source_quote"] is True     # merged, not replaced
    assert len(seen) == len(gpu_day.RUNS)


def test_a_renamed_supplier_is_one_relation(tmp_path):
    truth = {"relations": [{"supplier_names": ["Alder Forge", "Aldertec 1"], "customer": "Brant Forge",
                            "item": "x", "periods": [["2025-01-01", "2025-01-20"]]},
                           {"supplier_names": ["Lomond Forge"], "customer": "Brant Forge",
                            "item": "x", "periods": [["2025-01-01", None]]}]}
    (tmp_path / "truth.json").write_text(json.dumps(truth), encoding="utf-8")
    for day, name, state in (("2025-01-13", "Alder Forge", "active"), ("2025-01-27", "Aldertec 1", "ended")):
        folder = tmp_path / "weeks" / day
        folder.mkdir(parents=True)
        (folder / "relations.json").write_text(json.dumps({"k": {
            "supplier": name, "customer": "Brant Forge", "supply_state": state}}), encoding="utf-8")
    result = score_weeks(tmp_path / "truth.json", tmp_path / "weeks")
    assert (result["when_found"]["accuracy"], result["ending_recall"], result["relations_never_found"]) == (1, 1, 1)
    # The relation that was never found is running in both weeks, so half of all answers are wrong.
    assert result["accuracy"] == .5
    (folder / "relations.json").write_text(json.dumps({"k": {
        "supplier": "Nobody", "customer": "Brant Forge", "supply_state": "active"}}), encoding="utf-8")
    invented = score_weeks(tmp_path / "truth.json", tmp_path / "weeks")
    assert invented["relations_invented"] == 1 and invented["accuracy"] < .5
