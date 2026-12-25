"""UPDATE mode: versions, lists, the targeted search and the folder of a week."""
from __future__ import annotations

import json
import re
from datetime import date

import pandas as pd
import pytest
import yaml

from schain import state
from schain.__main__ import main
from schain.config import load_config, storage_path
from schain.kg.support import load_edge_support
from schain.sources.base import SearchResult
from schain.weekly import update as weekly
from schain.weekly.graphiti_rule import Edge, apply_temporal_invalidation
from schain.weekly.replay import compare_rules, compare_search
from schain.weekly.research import gaps_first, importance, rank_relations
from schain.weekly.rules import HOLDS, RULES, atom_inspired, graphiti_inspired, latest_wins, static
from schain.weekly.synthetic import World, company_name, make_world, write_report, write_texts

from .conftest import REPO_ROOT, StubLLM, _with_tmp_storage

SUPPLIES = "Alpha Ltd supplies battery cells to BMW AG."
ENDED = "Alpha Ltd supplies BMW AG with battery cells no longer, the company said."
OTHER = "Beta Ltd supplies steel to BMW AG."
STATUS = {SUPPLIES: "active", ENDED: "ended", OTHER: "active"}


class WeeklyLLM(StubLLM):
    """Reads the known sentences of a text; judges each by its own status."""

    def _answer(self, prompt):
        answer = super()._answer(prompt)
        if answer == self.extraction:
            text = prompt.rsplit("Input text:", 1)[-1]
            nodes = [{"id": "c", "label": "Company", "properties": {"name": "BMW AG"}}]
            edges = []
            for sentence, status in STATUS.items():
                if sentence in text:
                    name = " ".join(sentence.split()[:2])
                    nodes.append({"id": name, "label": "Company", "properties": {"name": name}})
                    edges.append({"type": "suppliesTo", "start_node_id": name, "end_node_id": "c",
                                  "properties": {"evidence": sentence, "status": status}})
            return json.dumps({"nodes": nodes, "relationships": edges})
        if '"results"' in answer:
            ended = ENDED in prompt and SUPPLIES not in prompt
            return answer.replace('"active"', '"ended"') if ended else answer
        return answer


@pytest.fixture
def config(tmp_path):
    config = _with_tmp_storage(load_config(REPO_ROOT / "config/weekly.yaml"), tmp_path)
    config["seeds"] = {"cli_override": ["BMW AG"]}
    config["weekly"]["output"] = str(tmp_path / "weeks")
    return config


@pytest.fixture
def db(config):
    connection = state.connect(storage_path(config, "state_db"))
    yield connection
    connection.close()


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    return folder


def week(config, db, ontology, day, docs=None, **options):
    llm = WeeklyLLM()
    summary = weekly.run_update(config, db, llm, ontology, None, day=date.fromisoformat(day),
                                input_path=docs, **options)
    changes = json.loads((storage_path(config, "state_db").parents[1] / "weeks" / day
                          / "changes.json").read_text(encoding="utf-8"))
    return summary, changes, llm


def write(docs, name, day, *sentences):
    (docs / name).write_text("\n\n".join([f"Published: {day}", *sentences]) + "\n", encoding="utf-8")


def alpha(config):
    support = load_edge_support(config)
    return support[support.subject_name == "Alpha Ltd"].iloc[0]


def test_a_week_reports_what_changed_and_a_rerun_adds_nothing(config, db, ontology, docs):
    write(docs, "a.txt", "2026-11-30", SUPPLIES)
    _, changes, _ = week(config, db, ontology, "2026-12-03", docs)
    assert changes["compared_with"] is None
    assert [row["state"] for row in changes["new_relations"]] == ["active"]

    write(docs, "b.txt", "2026-12-08", ENDED)
    _, changes, llm = week(config, db, ontology, "2026-12-10", docs)
    assert llm.extraction_calls == 1        # a.txt is not read a second time
    assert changes["compared_with"] == "2026-12-03"
    assert changes["changed_relations"][0]["supply_state"] == ["active", "ended"]

    facts = pd.read_parquet(storage_path(config, "extracted_facts"))
    folder = storage_path(config, "state_db").parents[1] / "weeks" / "2026-12-10"
    before = (folder / "relations.json").read_text(encoding="utf-8")
    _, again, llm = week(config, db, ontology, "2026-12-10", docs)
    assert llm.prompts == []
    assert again == changes
    assert (folder / "relations.json").read_text(encoding="utf-8") == before
    pd.testing.assert_frame_equal(facts, pd.read_parquet(storage_path(config, "extracted_facts")))
    assert "Alpha Ltd -> BMW: state active -> ended" in (folder / "changes.md").read_text(encoding="utf-8")


def test_silence_changes_nothing(config, db, ontology, docs):
    write(docs, "a.txt", "2026-11-30", SUPPLIES)
    week(config, db, ontology, "2026-12-03", docs)
    _, changes, llm = week(config, db, ontology, "2026-12-24")
    assert llm.prompts == [] and changes["changed_relations"] == []
    assert alpha(config).supply_state == "active"


def test_an_old_sentence_in_a_new_version_does_not_confirm_again(config, db, ontology, docs):
    write(docs, "page.txt", "2026-11-02", SUPPLIES)
    week(config, db, ontology, "2026-11-05", docs)
    write(docs, "page.txt", "2026-12-07", SUPPLIES, OTHER)
    week(config, db, ontology, "2026-12-10", docs)
    row = alpha(config)
    assert row.last_confirmed == "2026-11-02"
    assert row.document_count == 1
    support = load_edge_support(config)
    assert support[support.subject_name == "Beta Ltd"].iloc[0].last_confirmed == "2026-12-07"


def test_a_changed_page_with_its_first_date_counts_from_the_day_it_was_seen(config, db, ontology, docs):
    write(docs, "page.txt", "2026-11-02", SUPPLIES)
    week(config, db, ontology, "2026-11-05", docs)
    write(docs, "page.txt", "2026-11-02", ENDED)
    week(config, db, ontology, "2026-12-10", docs)
    # Reading the same page again, in this week or a later one, must not move the news back.
    for day in (None, "2026-12-10", "2026-12-17"):
        if day:
            week(config, db, ontology, day, docs)
        facts = pd.read_parquet(storage_path(config, "extracted_facts"))
        assert dict(zip(facts.supply_status, facts.published_at)) == {
            "active": "2026-11-02", "ended": "2026-12-10"}
        assert alpha(config).supply_state == "ended"


def test_a_page_without_a_new_sentence_is_reported_and_not_read(config, db, ontology, docs):
    write(docs, "page.txt", "2026-11-02", "Suppliers:", SUPPLIES, "Former:", OTHER)
    week(config, db, ontology, "2026-11-05", docs)
    write(docs, "page.txt", "2026-11-02", "Former:", SUPPLIES)
    notes = []
    for day in ("2026-12-10", "2026-12-10", "2026-12-17"):
        _, changes, llm = week(config, db, ontology, day, docs)
        assert llm.prompts == [] and changes["changed_relations"] == []
        notes.append(changes["pages_without_new_text"])
    assert notes[0] == notes[1] == [
        {"source": "page.txt", "sentences_removed": ["Suppliers:", OTHER], "order_changed": True}]
    assert notes[2] == []       # last week's news


def supplier_list(docs, *names, complete=True):
    (docs / "list.csv.columns.yaml").write_text(
        yaml.safe_dump({"supplier": "from", "customer": "to", "complete": complete}), encoding="utf-8")
    (docs / "list.csv").write_text(
        "from,to\n" + "".join(f"{name},BMW AG\n" for name in names), encoding="utf-8")


def test_the_last_supplier_can_leave_a_complete_list(config, db, ontology, docs):
    supplier_list(docs, "Alpha Ltd")
    week(config, db, ontology, "2026-12-03", docs)
    supplier_list(docs)
    for day, missing in (("2026-12-10", 1), ("2026-12-10", 1), ("2026-12-17", 0)):
        summary, changes, _ = week(config, db, ontology, day, docs)
        assert summary["documents_failed"] == 0
        assert len(changes["missing_from_lists"]) == missing        # a rerun gives the same report
        assert alpha(config).supply_state == "uncertain"
    supplier_list(docs, complete=False)
    (docs / "list.csv").write_text("from,to\n,\n", encoding="utf-8")
    assert week(config, db, ontology, "2026-12-24", docs)[0]["documents_failed"] == 1


def test_a_list_that_could_not_be_read_proves_nothing(config, db, ontology, docs, monkeypatch):
    supplier_list(docs, "Alpha Ltd", "Beta Ltd")
    week(config, db, ontology, "2026-12-03", docs)
    supplier_list(docs, "Beta Ltd")
    with monkeypatch.context() as patch:
        patch.setattr("schain.ingest.process_table", lambda *args, **kwargs: 1 / 0)
        summary, changes, _ = week(config, db, ontology, "2026-12-10", docs)
    assert summary["documents_failed"] == 1 and changes["missing_from_lists"] == []
    assert alpha(config).supply_state == "active"
    # The week in which it is read at last reports what is gone.
    _, changes, _ = week(config, db, ontology, "2026-12-17", docs)
    assert [row["supplier"] for row in changes["missing_from_lists"]] == ["Alpha Ltd"]


def test_a_supplier_that_comes_back_to_a_list_is_confirmed_again(config, db, ontology, docs):
    """The third list is equal to the first one, but what it says on its day is new."""
    states = []
    for day, names in (("2026-12-03", ("Alpha Ltd", "Gamma Ltd")), ("2026-12-10", ("Gamma Ltd",)),
                       ("2026-12-17", ("Alpha Ltd", "Gamma Ltd")), ("2026-12-17", ("Alpha Ltd", "Gamma Ltd")),
                       ("2026-12-24", ("Alpha Ltd", "Gamma Ltd"))):
        supplier_list(docs, *names)
        _, changes, _ = week(config, db, ontology, day, docs)
        row = alpha(config)
        states.append((row.supply_state, row.last_confirmed, len(changes["missing_from_lists"])))
    assert states == [("active", "2026-12-03", 0), ("uncertain", "2026-12-03", 1),
                      ("active", "2026-12-17", 0), ("active", "2026-12-17", 0), ("active", "2026-12-17", 0)]


def test_a_row_without_a_name_makes_a_list_incomplete(config, db, ontology, docs):
    """The name that is missing may be the one that could not be read."""
    supplier_list(docs, "Alpha Ltd", "Gamma Ltd")
    week(config, db, ontology, "2026-12-03", docs)
    supplier_list(docs, "", "Gamma Ltd")
    _, changes, _ = week(config, db, ontology, "2026-12-10", docs)
    [gone] = changes["missing_from_lists"]
    assert (gone["supplier"], gone["list_is_complete"]) == ("Alpha Ltd", False) and gone["rows_without_a_name"]
    assert alpha(config).supply_state == "active"


def test_a_complete_list_after_one_with_a_gap_shows_who_is_gone(config, db, ontology, docs):
    """The readable rows of the last two lists are the same, but only the last one is complete."""
    seen = []
    for day, names in (("2026-12-03", ("Gamma Ltd", "Alpha Ltd")), ("2026-12-10", ("Gamma Ltd", "")),
                       ("2026-12-17", ("Gamma Ltd",)), ("2026-12-24", ("Gamma Ltd",))):
        supplier_list(docs, *names)
        _, changes, _ = week(config, db, ontology, day, docs)
        seen.append((alpha(config).supply_state, [row["supplier"] for row in changes["missing_from_lists"]]))
    assert seen == [("active", []), ("active", ["Alpha Ltd"]), ("uncertain", ["Alpha Ltd"]), ("uncertain", [])]


@pytest.mark.parametrize("complete, expected", [(False, "active"), (True, "uncertain")])
def test_a_name_missing_from_a_list_is_not_an_ending(config, db, ontology, docs, complete, expected):
    path = docs / "list.csv"
    (docs / "list.csv.columns.yaml").write_text(
        yaml.safe_dump({"supplier": "from", "customer": "to", "complete": complete}), encoding="utf-8")
    path.write_text("from,to\nAlpha Ltd,BMW AG\nBeta Ltd,BMW AG\n", encoding="utf-8")
    week(config, db, ontology, "2026-12-03", docs)
    path.write_text("from,to\nBeta Ltd,BMW AG\n", encoding="utf-8")
    _, changes, _ = week(config, db, ontology, "2026-12-10", docs)
    assert [row["supplier"] for row in changes["missing_from_lists"]] == ["Alpha Ltd"]
    assert alpha(config).supply_state == expected
    # Back on the list: active again.
    path.write_text("from,to\nBeta Ltd,BMW AG\nAlpha Ltd,BMW AG\nGamma Ltd,BMW AG\n", encoding="utf-8")
    week(config, db, ontology, "2026-12-17", docs)
    assert alpha(config).supply_state == "active"


def test_the_graph_of_a_past_day_by_publication_or_by_observation(config, db, ontology, docs):
    write(docs, "late.txt", "2026-10-01", SUPPLIES)
    week(config, db, ontology, "2026-12-10", docs)
    _, changes, _ = week(config, db, ontology, "2026-11-05")
    assert len(changes["new_relations"]) == 1       # it was published by then
    config["temporal"]["known_by"] = "observed"
    _, changes, _ = week(config, db, ontology, "2026-11-05")
    assert changes["new_relations"] == []           # but nobody here had read it


@pytest.mark.parametrize("known_by", ["published", "observed"])
def test_a_past_week_counts_only_the_sources_of_its_time(config, db, ontology, docs, known_by):
    config["temporal"]["known_by"] = known_by
    write(docs, "a.txt", "2026-11-30", SUPPLIES)
    week(config, db, ontology, "2026-12-03", docs)
    write(docs, "b.txt", "2026-12-08", SUPPLIES, "More.")
    write(docs, "c.txt", "2026-12-08", OTHER)
    week(config, db, ontology, "2026-12-10", docs)
    assert alpha(config).document_count == 2
    week(config, db, ontology, "2026-12-04")
    assert alpha(config).document_count == 1
    graph = json.loads((storage_path(config, "state_db").parents[1] / "weeks/2026-12-04/graph.json")
                       .read_text(encoding="utf-8"))
    assert [edge["source"] for edge in graph["edges"]] == [alpha(config).subject_id]


# --- the search for known relations ---------------------------------------------------


@pytest.fixture
def web(monkeypatch):
    pages, asked = [], []

    async def provider(client, query, max_results, options):
        asked.append(query)
        return [SearchResult(provider="google_news", query=query, title=title, url=url, text=text,
                             published=day, canonical_source_url=url)
                for title, url, text, day in pages]

    monkeypatch.setitem(weekly.PROVIDERS, "google_news", provider)
    return pages, asked


def test_a_supplier_that_leaves_the_graph_still_counts_in_the_comparison(config, db, ontology, docs):
    pytest.importorskip("networkx")
    write(docs, "a.txt", "2026-11-30", SUPPLIES)
    week(config, db, ontology, "2026-12-03", docs)
    write(docs, "b.txt", "2026-12-08", ENDED)
    _, changes, _ = week(config, db, ontology, "2026-12-10", docs)
    # The graph of this week has no supplier left, so its own numbers cannot show the loss.
    assert changes["resilience"]["last_weeks_suppliers_with_a_path"] == [1, 0]


def test_a_relation_that_nothing_confirms_is_listed(config, db, ontology, docs):
    write(docs, "a.txt", "2025-01-10", SUPPLIES)
    _, changes, _ = week(config, db, ontology, "2026-12-03", docs)
    assert [(row["supplier"], row["last_confirmed"]) for row in changes["old_confirmations"]] == [
        ("Alpha Ltd", "2025-01-10")]
    assert alpha(config).supply_state == "active"


def test_the_search_finds_an_ending_once(config, db, ontology, docs, web):
    pages, asked = web
    config["relation_search"]["providers"] = ["google_news"]
    config["hybrid"]["search_private_names"] = True
    write(docs, "a.txt", "2026-11-30", SUPPLIES)
    pages += [("Alpha leaves", "https://news.example.com/1", ENDED, "2026-12-08"),
              ("From tomorrow", "https://news.example.com/2", ENDED + " Later.", "2026-12-20"),
              ("Another firm", "https://news.example.com/3", OTHER, "2026-12-08")]
    _, changes, _ = week(config, db, ontology, "2026-12-10", docs, searches=1)
    assert len(asked) == 2 and "cancelled" in asked[1]
    assert changes["searched"][0]["new_documents"] == 1
    assert alpha(config).supply_state == "ended"

    _, again, llm = week(config, db, ontology, "2026-12-10", docs, searches=1)
    assert len(asked) == 2 and llm.prompts == []
    assert again["searched"][0]["new_documents"] == 0


def test_a_relation_known_only_from_documents_is_not_searched(config, db, ontology, docs, web):
    write(docs, "a.txt", "2026-11-30", SUPPLIES)
    _, changes, _ = week(config, db, ontology, "2026-12-10", docs, searches=5)
    assert web[1] == []
    assert changes["not_searched_private"] == [{"supplier": "Alpha Ltd", "customer": "BMW"}]


def test_a_failed_search_is_not_a_check(config, db, ontology, docs, monkeypatch):
    async def broken(client, query, max_results, options):
        raise RuntimeError("no answer")

    monkeypatch.setitem(weekly.PROVIDERS, "google_news", broken)
    config["relation_search"]["providers"] = ["google_news"]
    config["hybrid"]["search_private_names"] = True
    write(docs, "a.txt", "2026-11-30", SUPPLIES)
    _, changes, _ = week(config, db, ontology, "2026-12-10", docs, searches=1)
    assert changes["searched"][0]["search_complete"] is False
    assert state.relation_checks(db, "2027-01-01") == {}


def relation(key, supplier, customer, **more):
    return {"edge_key": key, "subject_id": supplier, "object_id": customer, "supply_state": "active",
            "last_confirmed": "2026-12-01", "document_count": 2, **more}


def test_importance_follows_the_only_supplier():
    rows = [relation("ab", "a", "seed"), relation("cd", "c", "a"),
            relation("e", "e", "seed"), relation("f", "f", "e"), relation("g", "g", "e")]
    weights = importance(rows, ["seed"])
    assert weights == {"ab": .5, "e": .5, "cd": .5, "f": .25, "g": .25}
    loop = importance([relation("1", "a", "seed"), relation("2", "seed", "a")], ["seed"])
    assert loop == {"1": 1.0, "2": 1.0}


def test_stale_and_doubtful_relations_come_first_and_a_check_sends_them_back():
    rows = [relation("fresh", "a", "s"), relation("stale", "b", "s", last_confirmed="2025-01-01"),
            relation("doubt", "c", "s", supply_state="contested"),
            relation("gone", "d", "s", supply_state="ended")]
    day = date(2026, 12, 24)
    assert [r["edge_key"] for r in rank_relations(rows, day)] == ["doubt", "stale", "fresh"]
    later = rank_relations(rows, day, checked={"stale": date(2026, 12, 17)})
    assert later[-1]["edge_key"] == "stale"
    assert [r["edge_key"] for r in rank_relations(rows, day, states=("ended",))] == ["gone"]


def test_gaps_are_stale_relations_and_then_single_sources():
    rows = [relation("well known", "a", "s"), relation("one source", "b", "s", document_count=1),
            relation("old", "c", "s", last_confirmed="2024-01-01"),
            relation("undated", "d", "s", last_confirmed=None)]
    order = [row["edge_key"] for row in gaps_first(rows, date(2026, 12, 24))]
    assert set(order[:2]) == {"old", "undated"} and order[2:] == ["one source"]


# --- the experiments ------------------------------------------------------------------


def claim(status, day, **more):
    return {"doc_id": f"{status}{day}", "published_at": day, "supply_status": status,
            "judged_scope": "relation", "event_start": None, "event_end": None, **more}


def test_graphiti_rule_as_published():
    old, new = Edge("supplies", date(2025, 1, 1)), Edge("stopped", date(2025, 6, 1))
    assert apply_temporal_invalidation(new, [old]) == [old]
    assert old.invalid_at == date(2025, 6, 1) and old.expired
    # A late report about an earlier time is closed by the newer edge.
    late = Edge("stopped", date(2025, 3, 1))
    apply_temporal_invalidation(late, [Edge("supplies", date(2025, 5, 1))])
    assert late.invalid_at == date(2025, 5, 1)


def test_rules_differ_where_they_should():
    ended = [claim("active", "2025-01-10"), claim("ended", "2025-03-01"), claim("active", "2025-05-01")]
    day = date(2025, 6, 1)
    assert static(ended, day) and latest_wins(ended, day) and graphiti_inspired(ended, day)
    assert not atom_inspired(ended, day)
    assert not graphiti_inspired(ended, date(2025, 4, 1))
    part = [claim("active", "2025-01-10"), claim("ended", "2025-03-01", judged_scope="part")]
    assert all(rule(part, date(2025, 3, 10)) for name, rule in RULES.items() if name != "snapshot 4 weeks")
    assert not any(rule(ended, date(2025, 1, 1)) for rule in RULES.values())   # nothing is known yet


def test_a_real_stop_replaces_the_announced_one_in_every_rule():
    early = [claim("active", "2025-01-01"), claim("planned_end", "2025-02-01", event_end="2025-06-01"),
             claim("ended", "2025-03-01", event_end="2025-02-28")]
    undated = [claim("active", "2025-01-01"), claim("planned_end", "2025-01-05")]
    for name in ("Graphiti-inspired", "ATOM-inspired", "SChain"):
        assert not RULES[name](early, date(2025, 3, 5)), name
        assert RULES[name](undated, date(2025, 1, 15)), name
    for name in ("Graphiti-inspired, 90 days", "ATOM-inspired, 90 days", "SChain"):
        assert not RULES[name](undated, date(2025, 6, 1)), name


def test_a_withdrawn_end_is_known_to_every_rule():
    rows = [claim("active", "2025-01-01"), claim(
        "planned_end", "2025-01-03", event_start="2025-03-01", event_end="2025-03-01"), claim("renewed", "2025-02-01")]
    for name in ("latest report wins", "Graphiti-inspired", "ATOM-inspired", "SChain"):
        assert RULES[name](rows, date(2025, 4, 1)), name
        assert not RULES[name](rows[:2], date(2025, 4, 1)), name
        # An agreement that starts after the end does not withdraw it.
    later = [*rows[:2], claim("renewed", "2025-02-01", event_start="2026-01-01", event_end="2026-01-01")]
    assert not RULES["Graphiti-inspired"](later, date(2025, 4, 1))


def test_a_misread_report_keeps_its_own_text():
    world = World(relations=60, weeks=52, confusion=(("active", "ended", 1.0),))
    claims = [c for item in make_world(world, 0) for c in item.claims if c["said"] == "active"]
    assert claims and {c["supply_status"] for c in claims} == {"ended"}
    assert "stopped" not in write_report(claims[0], "A", "B")


def test_the_world_is_repeatable_and_its_truth_is_consistent():
    world = World(relations=60, weeks=52)
    relations = make_world(world, 3)
    assert relations == make_world(world, 3) != make_world(world, 4)
    for item in relations:
        for (_, end), (start, _) in zip(item.spells, item.spells[1:]):
            assert end < start
        assert [c["published_at"] for c in item.claims] == sorted(c["published_at"] for c in item.claims)
    assert "stopped supplying" in write_report(claim("ended", "2025-03-01"), "A", "B")
    # One pair of companies has one history, as in the graph.
    for seed in range(5):
        shared = make_world(World(weeks=10, shared=.9), seed)
        assert len({(item.supplier, item.customer) for item in shared}) == len(shared) == 200
        assert len({item.supplier for item in shared}) < 150


def test_the_texts_stand_in_the_week_they_were_out(tmp_path):
    assert len({company_name(number) for number in range(1000)}) == 1000
    world = World(relations=20, weeks=20)
    count = write_texts(world, 0, tmp_path)
    files = list(tmp_path.glob("weeks/*/*.txt"))
    assert len(files) == count > 20
    for path in files:
        published = path.read_text(encoding="utf-8").split("\n")[0].removeprefix("Published: ")
        assert published <= path.parent.name
    assert json.loads((tmp_path / "truth.json").read_text(encoding="utf-8"))["synthetic"] is True


def test_no_report_no_answer_and_perfect_reports_are_understood():
    world = World(relations=80, weeks=60, silent=0, misread=0, doubtful=0, delay_days=.01, stale_rate=0,
                  false_ending_rate=0, part_end_rate=0, withdrawn=0, dated=1, announced_early=0)
    result = compare_rules(world, range(1))["rules"]
    assert result["SChain"]["accuracy"]["mean"] > .97
    assert result["static"]["ending_recall"]["mean"] < .1


def test_both_searches_cost_the_same_and_help():
    result = compare_search(World(relations=40, weeks=40, end_rate=.02), range(1), budget=4)["policies"]
    assert set(result) == {"oldest first", "priority search", "random search", "no search"}
    for name in ("oldest first", "priority search"):
        assert result[name]["accuracy"]["mean"] >= result["no search"]["accuracy"]["mean"]
    assert set(HOLDS) == set(state_names())


def state_names():
    from schain.kg.temporal import SUPPLY_STATES
    return SUPPLY_STATES


def test_cli(config, tmp_path, docs, monkeypatch, capsys):
    path = tmp_path / "weekly.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    write(docs, "a.txt", "2026-11-30", SUPPLIES)
    monkeypatch.setattr("schain.__main__.build_llm", lambda config: WeeklyLLM())
    command = ["update", "--config", str(path), "--no-save", "--input", str(docs), "--as-of", "2026-12-10"]
    assert main([*command, "--restart"]) == 2
    assert main(command) == 0
    out = capsys.readouterr().out
    summary = json.loads(out[out.index("{"):])
    assert summary["changes"]["new_relations"] == 1
    graph = json.loads(open(summary["graph_export"], encoding="utf-8").read())
    assert graph["metadata"]["mode"] == "update"
    assert {node["name"]: node["discovery_tier"] for node in graph["nodes"]}["Alpha Ltd"] == 1
    assert main([*command[:-1], "2999-01-01"]) == 1
