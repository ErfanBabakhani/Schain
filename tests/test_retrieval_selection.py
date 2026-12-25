"""Chunk selection, allowed sites, industry profiles and the gaps of documents."""
from __future__ import annotations

import json

import pytest

from schain import state
from schain.__main__ import main
from schain.llm.query_planner import GENERAL_CATEGORIES, _heuristic_categories
from schain.config import apply_profile, load_config, resolve_tier_queries, seed_entities, storage_path
from schain.hybrid import document_gaps, run_hybrid
from schain.kg.relation_evidence import load_relation_evidence
from schain.pipeline import process_document
from schain.documents import make_document
from schain.retrieval.evaluate import bury_documents, evidence_recall, join_documents, verdict
from schain.retrieval.select import bm25, covered, select_chunks, spans
from schain.run_config import _identity, _safe_config
from schain.sources.base import SearchResult
from schain.sources.retrieve import from_allowed_site, limit_to_sites

from .conftest import REPO_ROOT, StubLLM
from .test_hybrid import ReadingLLM, config, db, documents, web  # noqa: F401

CUE = "CATL no longer supplies BMW."


def pages(count=20, cue=12):
    """Chunks about the weather, one of them with the cue; no overlap."""
    chunks = [f"Page {i:02d}. " + "It rained on the hills all day. " * 20 for i in range(count)]
    chunks[cue] = f"Page {cue}. {CUE} " + "It rained on the hills all day. " * 19
    return chunks


def pick(chunks, **settings):
    return select_chunks("".join(chunks), chunks, {"method": "bm25", "min_characters": 0, **settings},
                         policy=load_relation_evidence(None))


def test_bm25_finds_the_cue_with_its_neighbours_and_the_opening():
    assert pick(pages(), share=.3) == [0, 11, 12, 13]
    assert pick(pages(), share=.3, neighbours=0) == [0, 12]


def test_both_methods_keep_the_same_limit():
    chunks = [CUE + " " + page for page in pages()]
    for method in ("bm25", "random"):
        chosen = pick(chunks, method=method, share=.5)
        assert 8 <= len(chosen) <= 10 and chosen[0] == 0
    assert pick(chunks, method="random", seed=1) != pick(chunks, method="random", seed=2)
    assert pick(chunks, method="random", seed=1) == pick(chunks, method="random", seed=1)


def test_short_documents_and_the_default_are_read_completely():
    chunks = pages()
    assert pick(chunks, min_characters=10**6) == pick(chunks, method="all") == list(range(20))
    with pytest.raises(ValueError, match="method"):
        pick(chunks, method="best")
    with pytest.raises(ValueError, match="share"):
        pick(chunks, share=0)


def test_overlaps_count_once():
    text = "abcdefghij"
    assert spans(text, ["abcd", "defg", "ghij"]) == [(0, 4), (3, 7), (6, 10)]
    assert covered([(0, 4), (3, 7)]) == 7


def test_bm25_prefers_rare_words_and_short_chunks():
    scores = bm25([["supply", "x"], ["supply", "ended"], ["supply"] + ["x"] * 9, ["y"]], ["supply", "ended"])
    assert scores[1] > scores[0] > scores[2] > scores[3] == 0


def test_the_check_before_a_model_runs():
    short = [{"name": str(i), "text": f"{CUE} Number {i}.", "proofs": [(CUE, True)],
              "events": [((CUE,), True)]} for i in range(4)]
    assert len(join_documents(short, 2, 0)) == 2
    buried = bury_documents(short, [
        f"On day {day} " + "it rained on the hills. " * 8 + "\n" for day in range(300)], 30000, 0)
    settings = {"method": "bm25", "share": .3, "min_characters": 0}
    policy = load_relation_evidence(None)
    full, chosen = (evidence_recall(buried, s, policy) for s in ({"method": "all"}, settings))
    assert full["recall"] == chosen["recall"] == 1 and chosen["share_read"] < .35
    assert verdict([chosen], [full])["may_be_tried_with_the_model"]
    # Each set is compared with the full reading of the same set, so one miss cannot hide.
    worse, unlucky = {**chosen, "endings_missed": 1}, {**full, "endings_missed": 1}
    assert not verdict([chosen, worse], [unlucky, full])["misses_no_ending"]


def test_an_event_with_one_sentence_left_is_still_told():
    texts = [{"name": "d", "text": CUE + " x" * 3000, "proofs": [(CUE, True), ("Not in the text.", True)],
              "events": [((CUE, "Not in the text."), True)]}]
    result = evidence_recall(texts, {"method": "all"})
    assert (result["recall"], result["events_kept"], result["endings_missed"]) == (.5, 1, 0)
    assert result["events_complete"] == 0       # the other sentence may be the one with the name


def test_only_the_chosen_chunks_reach_the_model(ingest_config, ontology):
    ingest_config["chunk_selection"] = {"method": "bm25", "share": .3, "min_characters": 5000}
    connection = state.connect(storage_path(ingest_config, "state_db"))
    llm = StubLLM(extraction=json.dumps({"nodes": [], "relationships": []}))
    text = " ".join(pages(40, 30))
    result = process_document(make_document(text), ingest_config, connection, llm, ontology)
    connection.close()
    assert result["extraction_coverage"] == "partial"
    assert result["extraction_chunk_selection"] == "bm25"
    assert result["extraction_characters"] < .4 * result["extraction_characters_available"]
    assert any(CUE in prompt for prompt in llm.prompts)
    assert llm.extraction_calls == result["extraction_chunks"]


def test_the_selection_is_part_of_an_experiment_only_when_it_is_on(ingest_config):
    before = _identity(_safe_config(ingest_config), None)
    assert "chunk_selection" not in before
    ingest_config["chunk_selection"]["method"] = "bm25"
    assert _identity(_safe_config(ingest_config), None) != before


# --- general features -----------------------------------------------------------------


def test_allowed_sites():
    def result(url, **more):
        return SearchResult(provider="google_news", query="q", title="t", url=url, **more)

    sites = ["reuters.com"]
    assert from_allowed_site(result("https://www.reuters.com/a"), sites)
    assert from_allowed_site(result("https://graphics.reuters.com/a"), sites)
    assert not from_allowed_site(result("https://notreuters.com/a"), sites)
    wrapped = "https://news.google.com/rss/articles/x"
    assert from_allowed_site(result(wrapped, publisher_url="https://www.reuters.com"), sites)
    assert not from_allowed_site(result(wrapped), sites)
    assert from_allowed_site(result("https://any.example/a"), [])
    assert not from_allowed_site(result("https://www.reuters.com/a"), [], sites)
    assert from_allowed_site(result("https://any.example/a"), [], sites)
    assert from_allowed_site(result(wrapped), [], sites)        # the address is not known yet
    assert limit_to_sites("q", "general_web", [], ["a.com", "b.com"]) == "q -site:a.com -site:b.com"
    assert limit_to_sites("q", "general_web", sites) == "q (site:reuters.com)"
    assert limit_to_sites("q", "wikipedia", sites) == limit_to_sites("q", "general_web", []) == "q"


def test_a_profile_changes_the_search_and_nothing_else(tmp_path):
    config = load_config(REPO_ROOT / "config/expansion.yaml")
    profiled = apply_profile(config, REPO_ROOT / "config/profiles/food.yaml")
    # No word of the car industry is left behind, neither in a plan nor in the headline check.
    assert "tires" in _heuristic_categories("BMW Group", config)
    assert _heuristic_categories("BMW Group", profiled) == list(GENERAL_CATEGORIES)
    assert "wheat" in _heuristic_categories("General Mills", profiled)
    assert "tesla" in config["expansion"]["other_companies"]
    assert "tesla" not in profiled["expansion"]["other_companies"]
    assert seed_entities(profiled)[0] == "General Mills" and "Toyota" not in seed_entities(profiled)
    queries = [spec["query"] for spec in resolve_tier_queries(profiled, 0)]
    assert '"{entity}" ingredient suppliers' in queries and len(queries) == 6
    assert "lithium" not in str(profiled["expansion"]["vocabulary"])
    assert profiled["llm"] == config["llm"] and profiled["storage"] == config["storage"]
    assert resolve_tier_queries(config, 0) != resolve_tier_queries(profiled, 0)

    path = tmp_path / "bad.yaml"
    path.write_text("llm: {model: other}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot set llm"):
        apply_profile(config, path)
    assert main(["ingest", "--profile", str(path)]) == 2
    path.write_text("queries: ['suppliers']\n", encoding="utf-8")
    with pytest.raises(ValueError, match="entity"):
        apply_profile(config, path)


def test_gaps_of_the_documents_are_searched_first(config, db, ontology, documents, web, monkeypatch):  # noqa: F811
    config["hybrid"]["search_private_names"] = True
    asked = []
    monkeypatch.setattr("schain.weekly.update.search_again", lambda *a, **k: asked.append(a[7]) or 0)
    run_hybrid(config, db, ReadingLLM(), ontology, None, documents, fill_gaps=4)
    # The documents name suppliers of BMW and of Hidden Metals, but none of Deep Mine.
    assert web[1] == ["Deep Mine Ltd", "BMW", "Hidden Metals GmbH"]
    assert asked == [4]
    names = {row["entity_key"]: row["entity_name"] for row in
             db.execute("SELECT entity_key, entity_name FROM frontier").fetchall()}
    assert [names[key] for key in document_gaps(config, db)] == ["Deep Mine Ltd"]
