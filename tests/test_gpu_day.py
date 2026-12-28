"""The GPU script, from the plan to the tables, with a made-up model and no server."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import re
from types import SimpleNamespace

import pytest
import yaml

from schain.__main__ import main
from schain.documents import make_document
from schain.validation.labelled import evaluate_labels, load_labels
from schain.weekly.replay import score_weeks
from schain.weekly.synthetic import World, write_texts

from .conftest import REPO_ROOT, StubLLM


def script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def label(name, split, supplier, customer, sentence):
    return {"doc_id": make_document(f"Published: 2026-01-05\n\n{sentence}\n")["doc_id"], "label": name,
            "title": f"{supplier} news", "published_at": "2026-01-05", "category": "active", "split": split,
            "relations": [{"supplier": supplier, "customer": customer, "state": "active", "events": [
                {"status": "active", "evidence": [sentence]}]}]}


SENTENCES = {"w01": "Alder Forge supplies Brant Forge with discs.",
             "w02": "Corvin Forge supplies Brant Forge with seats."}
GOLD = {"status": "provisional", "entities": {
    "alder": {"name": "Alder Forge", "aliases": ["Alder"]}, "brant": {"name": "Brant Forge", "aliases": ["BRNT"]},
    "corvin": {"name": "Corvin Forge", "aliases": []}},
    "documents": [label("w01", "tune", "alder", "brant", SENTENCES["w01"]),
                  label("w02", "test", "corvin", "brant", SENTENCES["w02"])]}


@pytest.fixture
def gpu_day(tmp_path, monkeypatch):
    module = script("gpu_day")
    path = tmp_path / "gold.json"
    path.write_text(json.dumps(GOLD), encoding="utf-8")
    monkeypatch.setattr(module, "LABELS", path)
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
    for name, sentence in SENTENCES.items():
        (texts / f"{name}.txt").write_text(f"Published: 2026-01-05\n\n{sentence}\n", encoding="utf-8")
    return texts, weeks


def test_the_plan_starts_nothing(gpu_day, inputs, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gpu_day.subprocess, "Popen", lambda *a, **k: pytest.fail("a server was started"))
    monkeypatch.setattr(gpu_day, "schain", lambda *a, **k: pytest.fail("a run was started"))
    assert gpu_day.main(["--texts", str(inputs[0]), "--output", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "Nothing was started" in out and "left out: synthetic weeks" in out
    assert not (tmp_path / "out").exists() and "status of the labels: provisional" in out


def test_a_wrong_text_stops_the_plan(gpu_day, inputs, tmp_path, monkeypatch, capsys):
    texts, weeks = inputs
    monkeypatch.setattr(gpu_day, "Servers", lambda *a: pytest.fail("a server was started"))
    command = ["--texts", str(texts), "--weeks", str(weeks), "--output", str(tmp_path / "out"), "--go"]

    def refused():
        with pytest.raises(SystemExit):
            gpu_day.main(command)
        return capsys.readouterr().err

    original = (texts / "w01.txt").read_text(encoding="utf-8")
    (texts / "w01.txt").write_text(original.replace("discs", "seats"), encoding="utf-8")
    assert "w01.txt is not the text that was labelled" in refused()
    (texts / "w01.txt").unlink()
    assert "w01.txt does not exist" in refused()
    (texts / "w01.txt").write_text(original, encoding="utf-8")
    (weeks / "weeks/2031-01-06").mkdir()
    assert "week 2031-01-06 is empty" in refused()
    (weeks / "truth.json").unlink()
    assert "no truth.json" in refused()


def test_final_smoke_and_only(gpu_day, inputs, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    command = ["--texts", str(inputs[0]), "--weeks", str(inputs[1]), "--output", str(out)]

    def planned(*more):
        assert gpu_day.main([*command, *more]) == 0
        return re.findall(r"run (\d): (.+) -> .*[\\/](tune|test|smoke)[\\/][^\\/]+[\\/]\d\n", capsys.readouterr().out)

    assert {name for _, name, _ in planned("--final", "both additions")} == {
        "both additions", "old model alone", "zero-shot baseline"}
    assert planned("--final", "synthetic weeks") == [("1", "synthetic weeks", "test")]
    assert planned("--only", "unnamed actor", "--repeats", "2") == [
        ("1", "unnamed actor", "tune"), ("2", "unnamed actor", "tune")]
    smoke = planned("--smoke")
    assert {part for *_, part in smoke} == {"smoke"} and "synthetic weeks" not in {name for _, name, _ in smoke}

    # The test part decides once: a second choice after seeing the first one is refused.
    folder = out / "test/both-additions/1"
    folder.mkdir(parents=True)
    now = gpu_day.fingerprint("both additions", {"labels": inputs[0]})
    (folder / "fingerprint.json").write_text(json.dumps(now), encoding="utf-8")
    (folder / "result.json").write_text(json.dumps({"name": "both additions"}), encoding="utf-8")
    assert {name for _, name, _ in planned("--final", "both additions")} == set(gpu_day.COMPARED)
    with pytest.raises(SystemExit):
        gpu_day.main([*command, "--final", "unnamed actor"])
    assert "already used" in capsys.readouterr().err

    # The same made-up weeks under the name "test" would be no test.
    folder = out / "tune/synthetic-weeks/1"
    folder.mkdir(parents=True)
    now = gpu_day.fingerprint("synthetic weeks", {"weeks": inputs[1]})
    (folder / "fingerprint.json").write_text(json.dumps(now), encoding="utf-8")
    with pytest.raises(SystemExit):
        gpu_day.main([*command, "--final", "synthetic weeks"])
    assert "world of its own" in capsys.readouterr().err


def test_models_that_do_not_start_leave_the_others(gpu_day, inputs, tmp_path, monkeypatch, capsys):
    @contextlib.contextmanager
    def servers(group, logs):
        if group == "old":
            raise RuntimeError("no memory")
        yield

    monkeypatch.setattr(gpu_day, "Servers", servers)
    monkeypatch.setattr(gpu_day, "run_one", lambda folder, name, *a: {
        "name": name, "split": "tune", "seconds": 1, "model_calls": {"made": {}, "failed": {}},
        "scores": {"relation_f1": 1}})
    names = ("old model alone", "new model alone")
    monkeypatch.setattr(gpu_day, "RUNS", {name: gpu_day.RUNS[name] for name in names})
    assert gpu_day.main(["--texts", str(inputs[0]), "--output", str(tmp_path / "out"), "--go"]) == 1
    captured = capsys.readouterr()
    assert "FAILED old: no memory" in captured.err and "1 run(s) failed" in captured.out
    assert "finished new model alone" in captured.out


def test_without_a_check_only_relations_are_scored(gpu_day, inputs, tmp_path, monkeypatch):
    asked = []

    class Reader(SentenceLLM):
        def _answer(self, prompt):
            asked.append("Input text:" in prompt)
            return super()._answer(prompt)

    monkeypatch.setattr("schain.__main__.build_llm", lambda config: Reader())
    monkeypatch.setattr("schain.__main__.build_judge_llm", lambda config: None)
    monkeypatch.setattr(gpu_day, "schain", lambda *arguments, log: main(list(arguments)))
    sources = {"labels": inputs[0]}
    checked = gpu_day.run_one(tmp_path / "a", "new model alone", sources, "smoke")["scores"]
    questions = len(asked)
    asked.clear()
    scores = gpu_day.run_one(tmp_path / "b", "new model, no check", sources, "smoke")["scores"]
    assert scores["relation_f1"] == checked["relation_f1"] == checked["status_f1"] == 1
    assert scores["status_f1"] is None and scores["final_ending_recall"] is None
    assert scores["texts_not_read"] == 0
    assert len(asked) < questions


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
        "old model alone", "synthetic weeks")})
    command = ["--texts", str(texts), "--weeks", str(weeks), "--output", str(out), "--repeats", "1", "--go"]
    assert gpu_day.main(command) == 0
    assert started == ["old", "new with judge"]
    assert calls.count("ingest") == 1 and calls.count("update") == len(list((weeks / "weeks").iterdir()))
    result = json.loads((out / "tune/synthetic-weeks/1/result.json").read_text(encoding="utf-8"))
    assert result["scores"]["relations_never_found"] == 0
    labelled = out / "tune/old-model-alone/1"
    scores = json.loads((labelled / "result.json").read_text(encoding="utf-8"))["scores"]
    assert scores["relation_f1"] == scores["state_accuracy"] == 1
    # What it cost is counted, and every question and answer can be read afterwards.
    made = json.loads((labelled / "result.json").read_text(encoding="utf-8"))["model_calls"]
    trace = json.loads((labelled / "data/graph.audit.json").read_text(encoding="utf-8"))
    assert made["failed"] == {} and sum(made["made"].values()) == len(trace["llm_calls"]) > 1
    assert "Alder Forge supplies" in json.dumps([call for call in trace["llm_calls"]])
    # Only the texts of this part are read, the others would cost time and give no score.
    assert [path.name for path in (labelled / "texts").iterdir()] == ["w01.txt"]
    assert result["scores"]["accuracy"] == 1
    page = (out / "tables.md").read_text(encoding="utf-8")
    assert "old model alone (tune)" in page and "Synthetic weeks" in page

    calls.clear()
    assert gpu_day.main(command) == 0 and calls == []      # nothing is repeated
    capsys.readouterr()

    # After a change of the labels the old result is kept aside, and the run is done again.
    # The model is not asked twice for the same prompt.
    answer = SentenceLLM._answer
    monkeypatch.setattr(SentenceLLM, "_answer", lambda self, prompt: pytest.fail("asked again")
                        if "Input text:" in prompt else answer(self, prompt))
    gold = tmp_path / "labels.json"
    gold.write_text(gpu_day.LABELS.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    monkeypatch.setattr(gpu_day, "LABELS", gold)
    assert gpu_day.main(command) == 0 and calls == ["ingest"]
    assert "again: old model alone 1, because of other labels" in capsys.readouterr().out
    assert (out / "old/tune-old-model-alone-1-1/result.json").exists()
    monkeypatch.setattr(gpu_day, "schain", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no memory")))
    monkeypatch.setattr(gpu_day, "RUNS", {**gpu_day.RUNS, "old model alone": ("old", "labels", {"seeds": {}})})
    assert gpu_day.main(command) == 1
    captured = capsys.readouterr()
    assert "no memory" in captured.err and "old model alone (tune)" not in (out / "tables.md").read_text(encoding="utf-8")


def test_a_run_with_lost_texts_gives_no_result(gpu_day, inputs, tmp_path, monkeypatch, capsys):
    """A server that does not answer is no mistake of the model; an unreadable answer is one."""
    from neo4j_graphrag.exceptions import LLMGenerationError

    class Broken(SentenceLLM):
        error = LLMGenerationError("Request timed out.")

        def _answer(self, prompt):
            if "Input text:" in prompt and "seats" in prompt.rsplit("Input text:", 1)[-1]:
                raise self.error
            return super()._answer(prompt)

    @contextlib.contextmanager
    def servers(group, logs):
        yield

    gold = json.loads(gpu_day.LABELS.read_text(encoding="utf-8"))
    for row in gold["documents"]:
        row.update(split="tune", event_group=row["label"])
    path = tmp_path / "both.json"
    path.write_text(json.dumps(gold), encoding="utf-8")
    llm = Broken()
    monkeypatch.setattr(gpu_day, "LABELS", path)
    monkeypatch.setattr(gpu_day, "Servers", servers)
    monkeypatch.setattr(gpu_day, "schain", lambda *arguments, log: main(list(arguments)))
    monkeypatch.setattr("schain.__main__.build_llm", lambda config: llm)
    monkeypatch.setattr("schain.__main__.build_judge_llm", lambda config: None)
    out = tmp_path / "out"
    command = ["--texts", str(inputs[0]), "--output", str(out), "--only", "old model alone", "--go"]
    assert gpu_day.main(command) == 1
    assert "1 technical failure(s)" in capsys.readouterr().err
    folder = out / "tune/old-model-alone/1"
    assert not (folder / "result.json").exists()

    llm.error = LLMGenerationError("invalid JSON in the answer")
    assert gpu_day.main(command) == 0
    scores = json.loads((folder / "result.json").read_text(encoding="utf-8"))["scores"]
    assert (scores["texts_not_read"], scores["relation_recall"]) == (1, .5)


def test_the_short_test_takes_texts_with_an_ending(gpu_day, inputs, tmp_path):
    gold = json.loads(gpu_day.LABELS.read_text(encoding="utf-8"))
    for row in gold["documents"]:
        row["split"] = "tune"
    gold["documents"][0]["relations"][0]["doubt"] = True
    gold["documents"][1]["relations"][0]["events"][0]["status"] = "ended"
    path = tmp_path / "g.json"
    path.write_text(json.dumps(gold), encoding="utf-8")
    texts, _ = gpu_day.texts_of_split(inputs[0], path, "tune", tmp_path / "short", 1)
    assert [text.name for text in texts.iterdir()] == ["w02.txt"]


def test_compressed_models_keep_their_own_names(gpu_day, tmp_path, monkeypatch):
    monkeypatch.setenv("SCHAIN_GGUF_DIR", str(tmp_path))
    monkeypatch.setenv("SCHAIN_PORT_OFFSET", "500")
    entry = gpu_day.SERVERS["new with judge"][0]
    command = gpu_day.serve_command(*entry)
    assert command[0] == "llama-server" and command[command.index("--alias") + 1] == "Qwen3.6-35B-A3B-UD-Q6_K"
    text = gpu_day.write_config(tmp_path / "run", "new with judge", {}, False).read_text(encoding="utf-8")
    assert "model: Qwen3.6-35B-A3B-UD-Q6_K" in text and "localhost:8500" in text and "localhost:8501" in text
    assert "reasoning_effort: low" in text


def test_other_weights_under_the_same_name_are_another_model(gpu_day, inputs, tmp_path, monkeypatch):
    monkeypatch.setenv("SCHAIN_GGUF_DIR", str(tmp_path))
    file = tmp_path / gpu_day.GGUF[gpu_day.OLD]
    seen = []
    for content in (b"one", b"one", b"two"):
        if not file.exists() or file.read_bytes() != content:
            file.write_bytes(content)
        seen.append(gpu_day.fingerprint("old model alone", {"labels": None})["models"])
    assert seen[0] == seen[1] != seen[2]
    assert hashlib.sha256(b"two").hexdigest() in seen[2][0]
    # The checksum is read from its note, not made again for every run.
    note = tmp_path / f"{file.name}.sha256"
    note.write_text(note.read_text().replace(hashlib.sha256(b"two").hexdigest(), "kept"))
    assert gpu_day.weights(gpu_day.OLD) == "kept"


def test_every_run_reads_the_final_states_on_one_day(gpu_day, tmp_path):
    def day(name, settings, weekly):
        path = gpu_day.write_config(tmp_path / name, "old", settings, weekly)
        return yaml.safe_load(path.read_text(encoding="utf-8"))["temporal"]

    assert day("a", {}, False) == {"as_of": gpu_day.AS_OF}
    assert day("b", gpu_day.PRODUCTS, False) == {"as_of": gpu_day.AS_OF, "read_products_and_changes": True}
    assert day("c", {}, True)["as_of"] is None        # every week has its own day
    newest = max(row["published_at"] for row in json.loads(gpu_day.LABELS.read_text(encoding="utf-8"))["documents"])
    assert newest <= gpu_day.AS_OF


def test_only_our_own_gpu_memory_counts(gpu_day, monkeypatch):
    listed = SimpleNamespace(stdout="11, 700\n12, 40\n13, 5\n")
    groups = {0: 1, 11: 2, 12: 1}
    monkeypatch.setattr(gpu_day.subprocess, "run", lambda *a, **k: listed)
    monkeypatch.setattr(gpu_day.os, "getpgid", lambda pid: groups[pid] if pid in groups
                        else (_ for _ in ()).throw(ProcessLookupError()))
    assert gpu_day.own_gpu_memory() == 40


def test_every_run_has_its_own_storage_and_models(gpu_day, tmp_path):
    from schain.config import load_config

    seen = set()
    for name, (servers, kind, settings) in gpu_day.RUNS.items():
        config = load_config(gpu_day.write_config(tmp_path / gpu_day.slug(name), servers, settings, kind == "weeks"))
        seen.add(config["storage"]["state_db"])
        assert config["llm"]["model"] == gpu_day.SERVERS[servers][0][0]
        assert config["llm"]["max_tokens"] == gpu_day.MAX_TOKENS
        assert bool(config["judge_llm"]) == servers.endswith("with judge")
        additions = (config["temporal"]["read_products_and_changes"],
                     config["validation"]["evidence"]["resolve_unnamed_actor"])
        assert additions == {
            "unnamed actor": (False, True), "products and pauses": (True, False), "both additions": (True, True),
            "synthetic weeks, products and pauses": (True, False),
            "old model alone, both additions": (True, True)}.get(name, (False, False))
        assert config["validation"]["evidence"]["enabled"] is (name != "new model, no check")
        assert config["validation"]["evidence"]["require_source_quote"] is True     # merged, not replaced
    assert len(seen) == len(gpu_day.RUNS)


def test_the_baseline_has_no_evidence_and_no_time(tmp_path):
    baseline = script("zero_shot_baseline")
    texts = []
    for name, sentence in {**SENTENCES, "w03": "Alder ended its supplies to BRNT."}.items():
        texts.append(tmp_path / f"{name}.txt")
        texts[-1].write_text(f"Published: 2026-01-05\n\n{sentence}\n", encoding="utf-8")

    class Reader:
        model_name, asked = "test", 0

        def invoke(self, prompt):
            self.asked += 1
            if "Give every name below a number" in prompt:
                numbers = {"Alder Forge": 1, "Alder": 1, "Brant Forge": 2, "BRNT": 2, "Nobody": 3}
                answer = {"names": [{"name": name, "number": number} for name, number in numbers.items()]}
            else:
                text = prompt.rsplit("Text:", 1)[-1]
                pair = ("Alder", "BRNT") if "ended" in text else (
                    "Alder Forge" if "discs" in text else "Corvin Forge", "Brant Forge")
                answer = {"entities": [{"name": "Brant Forge", "type": "Company"},
                                       {"name": "Germany", "type": "Location"}],
                          "relationships": [{"source": pair[0], "type": "suppliesTo", "target": pair[1]},
                                            # The model itself says that Germany is no company.
                                            {"source": "Germany", "type": "suppliesTo", "target": pair[1]},
                                            {"source": pair[0], "type": "produces", "target": "discs"}, "x"]}
            return SimpleNamespace(content=json.dumps(answer))

    llm = Reader()
    facts, edges, failed = baseline.run(llm, texts, tmp_path / "cache")
    # Two forms of one company are merged, and a name the model left out stays on its own.
    assert (len(facts), len(edges), failed, llm.asked) == (3, 2, [], 4)
    assert set(edges["supply_state"]) == {"active"} and "company:corvin forge" in set(edges["subject_id"])
    baseline.run(llm, texts, tmp_path / "cache")
    assert llm.asked == 4
    answers = [path.read_text(encoding="utf-8") for path in (tmp_path / "cache").glob("*.txt")]
    assert len(answers) == 4 and all("=== answer ===" in answer for answer in answers)
    report = evaluate_labels(GOLD, facts, edges)
    assert report["relations"]["recall"] == 1 and report["states"]["accuracy"] == 1
    silent = SimpleNamespace(model_name="silent", invoke=lambda prompt: SimpleNamespace(content='{"a": 1}'))
    assert baseline.run(silent, texts, tmp_path / "other")[2] == ["w01.txt", "w02.txt", "w03.txt"]


def test_invented_names_leave_the_labels_valid(inputs, tmp_path, capsys):
    names = script("rename_texts")
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(GOLD), encoding="utf-8")
    out = tmp_path / "renamed"
    assert names.main(["--texts", str(inputs[0]), "--labels", str(path), "--output", str(out)]) == 0
    assert "0 place(s) where an old name is left" in capsys.readouterr().out
    labels = load_labels(out / "labels.json")
    text = (out / "texts/w01.txt").read_text(encoding="utf-8")
    assert "Alder" not in text and "Brant" not in text and "supplies" in text and "2026-01-05" in text
    assert labels["documents"][0]["relations"][0]["events"][0]["evidence"][0] in text
    assert labels["documents"][0]["doc_id"] == make_document(text)["doc_id"]
    # The short form is still the beginning of the long one, and an abbreviation stays short.
    alder, brant = labels["entities"]["alder"], labels["entities"]["brant"]
    assert alder["name"] == f"{alder['aliases'][0]} Forge"
    assert brant["aliases"][0].isupper() and len(brant["aliases"][0]) == 3


def test_a_short_name_of_two_companies_is_renamed_in_every_text():
    """"Lomond" is the car maker in one text and the truck maker in another."""
    names = script("rename_texts")
    texts = {"w01": "Alder Forge supplies Lomond. LOMOND Cars is glad.", "w02": "Alder Forge supplies Lomond Group. Lomond pays.",
             "w03": "Alder Forge supplies LMD Metals. Lomond watches, and Alder forge does too."}
    companies = {"alder": "Alder Forge", "cars": "Lomond Cars", "group": "Lomond Group", "lmd": "LMD Metals"}
    labels = {"entities": {key: {"name": name} for key, name in companies.items()}, "documents": [
        {"label": label, "title": text.split(".")[0], "relations": [{"supplier": "alder", "customer": customer, "events": [
            {"status": "active", "evidence": [text.split(".")[0] + "."]}]}], **({"names": {"Lomond": customer}} if short else {})}
        for (label, text), customer, short in zip(texts.items(), ("cars", "group", "lmd"), (True, True, False))]}
    new, renamed, _ = names.rename(labels, texts)
    everything = json.dumps([new, renamed]).casefold()
    assert not [word for word in ("lomond", "alder", "lmd") if word in everything.replace('"supplier": "alder"', "")
                .replace('"customer": "lmd"', "").replace('"alder": {', "").replace('"lmd": {', "")]
    [car], [truck] = (list(document["names"]) for document in new["documents"][:2])
    assert car != truck and new["entities"]["cars"]["name"] == f"{car} Cars"
    assert new["entities"]["group"]["name"] == f"{truck} Group" and f"{truck} pays" in renamed["w02"]
    assert new["documents"][0]["relations"][0]["events"][0]["evidence"][0] in renamed["w01"]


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
