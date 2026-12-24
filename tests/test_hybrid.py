"""HYBRID: documents first, then the web, on one checkpoint and without leaking names."""

from __future__ import annotations

import json

import pandas as pd
import pytest
import yaml

from schain import state
from schain.__main__ import build_parser, main
from schain.config import load_config, storage_path
from schain.expansion.loop import run_expand
from schain.hybrid import coverage_report, run_hybrid, withheld_companies
from schain.kg.support import evidence_origin, load_edge_support
from schain.sources.base import SearchResult

from .conftest import REPO_ROOT, FailingLLM, StubLLM, _with_tmp_storage

CATL = "Contemporary Amperex Technology Co. Limited"
WEB_CATL = "CATL supplies battery cells to BMW AG for its electric vehicle plants."
PRIVATE = "Hidden Metals GmbH supplies nickel to BMW AG under a confidential contract."


def extraction(*relations):
    """Prompt 1 output for (supplier, customer, sentence[, status]) relations."""
    nodes, edges, ids = [], [], {}
    for supplier, customer, sentence, *status in relations:
        for name in (supplier, customer):
            if name not in ids:
                ids[name] = str(len(ids))
                nodes.append({"id": ids[name], "label": "Company", "properties": {"name": name}})
        properties = {"evidence": sentence}
        if status:
            properties["status"] = status[0]
        edges.append({"type": "suppliesTo", "start_node_id": ids[supplier],
                      "end_node_id": ids[customer], "properties": properties})
    return json.dumps({"nodes": nodes, "relationships": edges})


class ReadingLLM(StubLLM):
    """Extracts exactly the known sentences that occur in the text it is given."""

    KNOWN = {
        WEB_CATL: ("CATL", "BMW AG"),
        PRIVATE: ("Hidden Metals GmbH", "BMW AG"),
        "Deep Mine Ltd supplies nickel ore to Hidden Metals GmbH every month.":
            ("Deep Mine Ltd", "Hidden Metals GmbH"),
    }

    def _answer(self, prompt):
        answer = super()._answer(prompt)
        if answer != self.extraction:
            return answer
        text = prompt.rsplit("Input text:", 1)[-1]
        found = [(*pair, sentence) for sentence, pair in self.KNOWN.items() if sentence in text]
        return extraction(*found) if found else json.dumps({"nodes": [], "relationships": []})


@pytest.fixture
def config(tmp_path):
    config = _with_tmp_storage(load_config(REPO_ROOT / "config/hybrid.yaml"), tmp_path)
    config["seeds"] = {"cli_override": ["BMW"]}
    config["expansion"]["retrieval"]["zero_yield_rescue"] = False
    return config


@pytest.fixture
def documents(tmp_path):
    directory = tmp_path / "docs"
    directory.mkdir()
    (directory / "contracts.txt").write_text(
        f"{PRIVATE}\nDeep Mine Ltd supplies nickel ore to Hidden Metals GmbH every month.\n",
        encoding="utf-8")
    return directory


@pytest.fixture
def web(monkeypatch):
    """Web pages by company; records every company whose name is sent out."""
    pages: dict[str, list[str]] = {}
    searched: list[str] = []

    def fake(config, entity_name, entity_key, tier, connection, manifest=None, **_kwargs):
        searched.append(entity_name)
        results = []
        for index, text in enumerate(pages.get(entity_name, [])):
            url = f"https://news.example.com/{entity_key}/{index}"
            results.append(SearchResult(
                provider="test", query=entity_name, title=f"{entity_name} supplier news", url=url,
                text=text, retrieval_url=url, canonical_source_url=url,
                source_domain="news.example.com", entity_key=entity_key, tier=tier))
        return results

    monkeypatch.setattr("schain.expansion.loop.retrieve_for_entity", fake)
    return pages, searched


def run(config, connection, ontology, documents, llm=None):
    return run_hybrid(config, connection, llm or ReadingLLM(), ontology, None, documents)


@pytest.fixture
def db(config):
    connection = state.connect(storage_path(config, "state_db"))
    yield connection
    connection.close()


def tiers(connection):
    return {row["entity_name"]: row["tier"] for row in
            connection.execute("SELECT entity_name, tier FROM frontier").fetchall()}


def test_document_suppliers_enter_the_tiers_but_their_names_stay_home(
    config, db, ontology, documents, web,
):
    summary = run(config, db, ontology, documents)
    searched = web[1]
    assert searched == ["BMW"]
    assert tiers(db)["Hidden Metals GmbH"] == 1
    assert tiers(db)["Deep Mine Ltd"] == 2
    assert summary["stop_reason"] == "names_withheld"
    assert summary["completion"]["complete"] is False
    report = json.loads(open(summary["hybrid"]["report"], encoding="utf-8").read())
    assert report["names_not_searched"] == ["Deep Mine Ltd", "Hidden Metals GmbH"]


def test_an_allowed_name_is_searched_on_the_next_run_and_nothing_is_read_twice(
    config, db, ontology, documents, web,
):
    run(config, db, ontology, documents)
    config["hybrid"]["allowed_names"] = ["Hidden Metals GmbH"]
    second = ReadingLLM()
    summary = run(config, db, ontology, documents, second)
    assert web[1] == ["BMW", "Hidden Metals GmbH"]
    assert second.extraction_calls == 0
    assert summary["hybrid"]["names_not_searched"] == 1


def test_all_names_can_be_allowed_at_once(config, db, ontology, documents, web):
    config["hybrid"]["search_private_names"] = True
    summary = run(config, db, ontology, documents)
    assert web[1] == ["BMW", "Hidden Metals GmbH", "Deep Mine Ltd"]
    assert summary["completion"]["complete"] is True


def test_a_company_the_web_names_too_is_searched(config, db, ontology, documents, web):
    pages, searched = web
    pages["BMW"] = [f"Supplier news for BMW and its electric cars. {PRIVATE}"]
    run(config, db, ontology, documents)
    # The web page itself names Hidden Metals, so its name is no secret; Deep Mine still is.
    assert searched == ["BMW", "Hidden Metals GmbH"]


def test_report_separates_confirmed_added_and_document_only(config, db, ontology, documents, web):
    (documents / "list.txt").write_text(f"Supplier list 2026. {WEB_CATL}\n", encoding="utf-8")
    pages, _ = web
    pages["BMW"] = [f"Battery news today. {WEB_CATL}"]
    summary = run(config, db, ontology, documents)
    counts = summary["hybrid"]
    assert counts["relations_in_documents"] == 3
    assert counts["relations_confirmed_by_web"] == 1
    assert counts["relations_only_in_documents"] == 2
    origins = load_edge_support(config).set_index("subject_name").evidence_origin.to_dict()
    assert origins == {CATL: "both", "Hidden Metals GmbH": "documents", "Deep Mine Ltd": "documents"}


def test_report_shows_a_relation_the_web_changed_and_a_gap_it_filled(config, db, ontology):
    from .test_expand import facts_frame

    def row(source, doc, status, published, supplier="company:s", customer="company:c"):
        frame = facts_frame()
        frame = frame.assign(
            fact_id=doc, doc_id=doc, content_source=source, supply_status=status,
            published_at=published, subject_id=supplier, subject_name=supplier[8:].upper(),
            object_id=customer, object_name=customer[8:].upper(), origin_entity=customer)
        return frame

    facts = pd.concat([
        row("file", "d1", "active", "2025-01-10"),
        row("full_text", "w1", "ended", "2026-02-10"),
        row("full_text", "w2", "active", "2026-02-10", "company:new", "company:s"),
    ], ignore_index=True)
    path = storage_path(config, "extracted_facts")
    path.parent.mkdir(parents=True, exist_ok=True)
    facts.to_parquet(path, index=False)
    report = coverage_report(config, db)
    assert [(c["supplier"], c["state_in_documents"], c["state_with_web"])
            for c in report["changed_by_web"]] == [("S", "active", "ended")]
    # The web named this relation, but only to say that it is over: that confirms nothing.
    assert web_counts(report) == (0, 1, 0)
    assert report["supplier_found_by_web"] == ["S"]
    assert report["counts"]["relations_added_by_web"] == 1


def web_counts(report):
    return tuple(report["counts"][f"relations_{key}"] for key in (
        "confirmed_by_web", "different_on_web", "unclear_on_web"))


@pytest.mark.parametrize("in_documents, on_web, expected", [
    ("active", "active", (1, 0, 0)), ("ended", "ended", (1, 0, 0)),
    ("ended", "active", (0, 1, 0)), ("planned_start", "started", (0, 1, 0)),
    ("active", "uncertain", (0, 0, 1)),
])
def test_the_web_confirms_only_what_the_documents_say(config, db, in_documents, on_web, expected):
    from .test_expand import facts_frame

    facts = pd.concat([
        facts_frame().assign(fact_id=doc, doc_id=doc, content_source=source, supply_status=status,
                             published_at="2025-01-10")
        for doc, source, status in (("d", "file", in_documents), ("w", "full_text", on_web))
    ], ignore_index=True)
    path = storage_path(config, "extracted_facts")
    path.parent.mkdir(parents=True, exist_ok=True)
    facts.to_parquet(path, index=False)
    assert web_counts(coverage_report(config, db)) == expected


def test_an_unclear_origin_counts_as_private(config, db, ontology):
    state.enqueue_entity(db, "Unknown Origin AG", 1)
    assert list(withheld_companies(config, db, ontology).values()) == ["Unknown Origin AG"]


def test_no_readable_document_stops_before_the_web(config, db, ontology, documents, web):
    with pytest.raises(RuntimeError, match="web search was not started"):
        run(config, db, ontology, documents, FailingLLM())
    assert web[1] == []


def test_evidence_origin():
    assert evidence_origin([{"content_source": "file"}]) == "documents"
    assert evidence_origin([{"content_source": "title_snippet"}]) == "web"
    assert evidence_origin([{"content_source": "file"}, {"content_source": "full_text"}]) == "both"
    assert evidence_origin([{"content_source": None}]) is None


# --- command line --------------------------------------------------------------------


@pytest.fixture
def cli_config(tmp_path, config):
    config["seeds"] = {"ev_manufacturers": []}
    path = tmp_path / "hybrid.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_hybrid_is_a_mode_of_its_own():
    args = build_parser().parse_args(["hybrid", "--input", "x", "--seed", "BMW"])
    assert (args.mode, str(args.input), args.seed) == ("hybrid", "x", ["BMW"])
    assert load_config(REPO_ROOT / "config/hybrid.yaml")["hybrid"]["search_private_names"] is False


@pytest.mark.parametrize("missing", ["seed", "input"])
def test_cli_refuses_before_restart_clears_anything(cli_config, config, documents, tmp_path, missing):
    keep = storage_path(config, "extracted_facts")
    keep.parent.mkdir(parents=True, exist_ok=True)
    keep.write_bytes(b"earlier work")
    arguments = ["hybrid", "--config", str(cli_config), "--restart", "--no-save"]
    if missing == "seed":
        arguments += ["--input", str(documents)]
    else:
        arguments += ["--input", str(tmp_path / "nothing"), "--seed", "BMW"]
    assert main(arguments) == 2
    assert keep.read_bytes() == b"earlier work"


def test_cli_runs_both_halves_and_labels_the_graph(
    cli_config, config, documents, web, monkeypatch, capsys,
):
    monkeypatch.setattr("schain.__main__.build_llm", lambda config: ReadingLLM())
    assert main(["hybrid", "--config", str(cli_config), "--input", str(documents),
                 "--seed", "BMW", "--no-save"]) == 0
    assert web[1] == ["BMW"]
    summary = json.loads(capsys.readouterr().out)
    graph = json.loads(open(summary["graph_export"], encoding="utf-8").read())
    assert graph["metadata"]["mode"] == "hybrid"
    assert {edge["evidence_origin"] for edge in graph["edges"]} == {"documents"}


def test_a_spelling_from_the_documents_never_reaches_a_query(config, db, ontology, documents, web):
    from schain.expansion.escalation import build_escalation_queries

    config["expansion"]["retrieval"]["alias_query_max"] = 2
    run(config, db, ontology, documents)
    queries = build_escalation_queries(
        config, "BMW", 0, stages=["directional", "broad"], aliases=["Project Falcon"])
    assert queries and not any("Falcon" in item["query"] for item in queries)


@pytest.mark.parametrize("attempts, expected", [(1, ["FAILED"]), (2, ["PENDING", "FAILED"])])
def test_a_failed_search_is_tried_as_often_as_configured(
    config, db, ontology, monkeypatch, attempts, expected,
):
    """Checked on the frontier status after every failed search of the only seed."""
    config["runtime"]["max_retrieval_attempts"] = attempts
    seen, original = [], state.set_frontier_status

    def record(connection, key, status, *args, **kwargs):
        seen.append(status)
        return original(connection, key, status, *args, **kwargs)

    def broken(*args, **kwargs):
        raise OSError("no connection")

    monkeypatch.setattr("schain.expansion.loop.state.set_frontier_status", record)
    monkeypatch.setattr("schain.expansion.loop.retrieve_for_entity", broken)
    run_expand(config, db, ReadingLLM(), ontology, None)
    assert seen == [getattr(state, name) for name in expected]
