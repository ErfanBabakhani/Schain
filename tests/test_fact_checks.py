"""Checks that decide whether a name, a sentence or a date may support a fact."""

import json

import pandas as pd
import pytest

from schain import state
from schain.config import load_config, storage_path
from schain.documents import load_document, make_document
from schain.ingest import run_ingest
from schain.kg.entity_types import company_type_hint
from schain.kg.resolve import MAX_KNOWN_CANDIDATES, _likely_known
from schain.kg.temporal import publication_date_in_text
from schain.kg.validate import (
    _sentence_around, _surface_present, is_generic_company_phrase, recover_evidence_quote,
)
from schain.llm.adjudication import adjudicate_supply_direction, company_meant
from schain.pipeline import process_document

from .conftest import REPO_ROOT, StubLLM


@pytest.mark.parametrize("name", [
    "Germany", "China", "the Netherlands", "U.S.", "US", "USA", "UK", "South Korea", "Europe", "Côte d’Ivoire",
])
def test_a_country_is_not_a_company(name):
    assert company_type_hint(name) == (None, "country_not_company")


@pytest.mark.parametrize("name", [
    "China Mobile", "Air France", "Canada Inc", "Bank of America", "US Steel", "Korea Zinc",
    "Jordan Ltd", "Turkey Point Energy",
])
def test_a_company_named_after_a_country_stays_a_company(name):
    assert company_type_hint(name)[1] != "country_not_company"


@pytest.mark.parametrize("name, generic", [
    ("global company", True), ("the company", True), ("Chinese OEM", True),
    ("major supplier", True), ("BMW suppliers", True), ("battery manufacturers", True),
    ("Acme Suppliers", False), ("Supplier Holdings Inc", False), ("BMW", False),
    ("The Boring Company", False), ("Ford Motor Company", False), ("National Steel Company", False), ("", False),
])
def test_only_descriptions_are_generic(name, generic):
    assert is_generic_company_phrase(name) is generic


def test_a_name_is_found_only_as_whole_words():
    assert _surface_present("Samsung SDI supplies BMW.", ["BMW"])
    assert not _surface_present("Samsung SDI supplies BMW.", ["Sam"])


def test_a_repeated_sentence_is_read_where_the_names_are():
    quote = "It supplies the cells."
    sentences = ["Weather was fine.", quote, "Nothing else.", "Filler.", "More filler.", "Still more.",
                 "CATL runs a plant for BMW.", quote]
    assert "CATL" in _sentence_around(quote, sentences, ["CATL", "BMW"])[1]


@pytest.mark.parametrize("text, expected", [
    ("Supplier file. Date: 15 January 2023. CATL supplies BMW.", "2023-01-15"),
    ("Supplier file. Delivery date: 15 January 2023.", None),
])
def test_a_date_label_inside_a_line_is_read(text, expected):
    assert publication_date_in_text(text) == expected


def test_a_given_date_is_used_only_when_the_file_states_none(tmp_path):
    dated, undated = tmp_path / "a.txt", tmp_path / "b.txt"
    dated.write_text("Date: 15 January 2023\nCATL supplies BMW.", encoding="utf-8")
    undated.write_text("CATL supplies BMW.", encoding="utf-8")
    assert load_document(dated, default_date="2024-02-01")["published_at"] == "2023-01-15"
    assert load_document(undated, default_date="2024-02-01")["published_at"] == "2024-02-01"
    assert load_document(undated)["published_at"] is None


def test_a_large_graph_still_offers_the_names_that_are_alike():
    known = [f"Unrelated {index} Works" for index in range(MAX_KNOWN_CANDIDATES + 50)]
    known += ["Contemporary Amperex Technology Co. Limited", "Robert Bosch GmbH"]
    offered = _likely_known(["CATL", "Bosch"], known, MAX_KNOWN_CANDIDATES)
    assert {"Contemporary Amperex Technology Co. Limited", "Robert Bosch GmbH"} <= set(offered)
    assert len(offered) <= MAX_KNOWN_CANDIDATES
    assert _likely_known(["CATL"], ["Zeta"], MAX_KNOWN_CANDIDATES) == ["Zeta"]


class Answering(StubLLM):
    def __init__(self, reply):
        super().__init__()
        self.reply = reply

    def _answer(self, prompt):
        self.prompts.append(prompt)
        return json.dumps(self.reply)


def storage(tmp_path):
    return {"storage": {"state_db": str(tmp_path / "state.sqlite")}}


def test_texts_that_differ_only_at_the_end_are_judged_separately(tmp_path):
    llm = Answering({"supported": True, "supplier": "A", "customer": "B", "status": "resolved"})
    for ending in ("one", "two", "two"):
        adjudicate_supply_direction(llm, storage(tmp_path), subject="A", obj="B",
                                    evidence="x" * 600 + ending, context="")
    assert len(llm.prompts) == 2


PASSAGE = ("XYZ sells software. DEF sold the Halle plant in 2021. GHI installed robots at the Leipzig "
           "plant. JKL's seat plant is new. ABC owns the Leipzig plant. This plant also supplied Ford.")


@pytest.mark.parametrize("actor, company, quote, expected", [
    ("This plant", "ABC", "ABC owns the Leipzig plant.", "ABC"),
    ("", "unknown", "", None),
    # A quote that is not in the text, that names nobody, or that explains nothing.
    ("This plant", "XYZ", "XYZ runs the plant", None),
    ("This plant", "XYZ", "ABC owns the Leipzig plant.", None),
    ("This plant", "XYZ", "XYZ sells software.", None),
    ("The mill", "ABC", "ABC owns the Leipzig plant.", None),
    # Being named next to a plant is not running it.
    ("This plant", "DEF", "DEF sold the Halle plant in 2021.", None),
    ("This plant", "GHI", "GHI installed robots at the Leipzig plant.", None),
    ("This plant", "JKL", "JKL's seat plant", "JKL"),
])
def test_who_is_meant_needs_words_that_explain_it(tmp_path, actor, company, quote, expected):
    reply = {"actor": actor, "company": company, "quote": quote}
    assert company_meant(Answering(reply), storage(tmp_path), "This plant also supplied Ford.",
                         PASSAGE, "supplier") == expected


# --- the same checks inside a whole document run ------------------------------------------

class Reading(StubLLM):
    """Extracts one given relation; every other question gets the reply it is set up with."""

    def __init__(self, supplier, customer, sentence, meant=None):
        super().__init__(
            extraction=json.dumps({
                "nodes": [{"id": "0", "label": "Company", "properties": {"name": supplier}},
                          {"id": "1", "label": "Company", "properties": {"name": customer}}],
                "relationships": [{"type": "suppliesTo", "start_node_id": "0", "end_node_id": "1",
                                   "properties": {"evidence": sentence, "status": "active"}}]}),
            disambiguation=json.dumps({"groups": [[supplier], [customer]]}))
        self.pair, self.meant = (supplier, customer), meant

    def _answer(self, prompt):
        if "Marked sentence:" in prompt:
            self.prompts.append(prompt)
            return json.dumps(self.meant)
        if "Proposed subject" in prompt:
            return json.dumps({"supported": True, "status": "resolved",
                               "supplier": self.pair[0], "customer": self.pair[1]})
        return super()._answer(prompt)


@pytest.fixture
def read(ingest_config, ontology):
    connection = state.connect(storage_path(ingest_config, "state_db"))

    def read(text, llm):
        process_document(make_document(text), ingest_config, connection, llm, ontology)
        frames = [storage_path(ingest_config, name) for name in ("extracted_facts", "rejected_facts")]
        return [pd.read_parquet(path) if path.exists() else pd.DataFrame() for path in frames]

    yield read
    connection.close()


def test_a_country_cannot_become_a_supplier(read):
    sentence = "Germany supplies engine parts to BMW."
    accepted, rejected = read(sentence, Reading("Germany", "BMW", sentence))
    assert accepted.empty
    assert "country_not_company" in rejected.iloc[0]["rejection_reason"]


@pytest.mark.parametrize("text, quote, whole", [
    ("Alpha supplies seats to Ford, its largest customer. Beta makes glass.",
     "Alpha supplies seats to Ford.", "Alpha supplies seats to Ford, its largest customer."),
    # What the model left out may turn the meaning around.
    ("Alpha supplies seats to Ford, but it will not after May.", "Alpha supplies seats to Ford.", None),
    # It stands twice, or it is another word.
    ("Alpha supplies seats to Ford, again. Alpha supplies seats to Ford, too.",
     "Alpha supplies seats to Ford.", None),
    ("Alpha supplies seats to Fordham, a dealer.", "Alpha supplies seats to Ford.", None)])
def test_a_quote_that_stops_too_early_becomes_the_whole_sentence(text, quote, whole):
    row = {"subject_mention": "Alpha", "object_mention": "Ford", "relation": "suppliesTo", "evidence": quote}
    assert recover_evidence_quote(row, text, policy={})[0] == whole


MARKED = "This plant also supplies engine parts to Ford."
ABOUT = f"ABC owns the plant in Leipzig. {MARKED}"
MEANT = {"actor": "This plant", "company": "ABC", "quote": "ABC owns the plant"}


@pytest.mark.parametrize("enabled, supplier, meant, kept", [
    (False, "XYZ", MEANT, True),
    (True, "ABC", MEANT, True),
    (True, "XYZ", MEANT, False),
    (True, "ABC", {"company": "unknown", "quote": ""}, False),
])
def test_a_sentence_without_the_name_can_be_checked(read, ingest_config, enabled, supplier, meant, kept):
    ingest_config["validation"]["evidence"]["resolve_unnamed_actor"] = enabled
    llm = Reading(supplier, "Ford", MARKED, meant)
    accepted, rejected = read(f"XYZ sells software. {ABOUT}", llm)
    assert len(accepted) == int(kept), rejected.rejection_reason.tolist()
    if not kept:
        assert rejected.iloc[0]["rejection_reason"] == "actor_not_identified:subject"
    # Asked only when switched on, and never told which company we proposed.
    asked = [prompt for prompt in llm.prompts if "Marked sentence:" in prompt]
    assert len(asked) == int(enabled)
    assert all("Proposed" not in prompt for prompt in asked)


def test_the_unnamed_actor_question_is_off_by_default():
    config = load_config(REPO_ROOT / "config/ingest.yaml")
    assert config["validation"]["evidence"]["resolve_unnamed_actor"] is False
    assert config["validation"]["ontology"]["repair_invalid_relation"] is False


def test_a_date_given_later_is_applied_without_reading_the_document_again(
    ingest_config, ontology, tmp_path,
):
    sentence = "Bosch will stop supplying brakes to BMW next month."
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "note.txt").write_text(sentence, encoding="utf-8")
    connection = state.connect(storage_path(ingest_config, "state_db"))

    def ingest(day):
        ingest_config["ingest"]["document_date"] = day
        llm = Ending("Bosch", "BMW", sentence)
        run_ingest(ingest_config, connection, llm, ontology, input_path=tmp_path / "docs")
        fact = pd.read_parquet(storage_path(ingest_config, "extracted_facts")).iloc[0]
        edge = pd.read_parquet(storage_path(ingest_config, "edge_support")).iloc[0]
        return len(llm.prompts), fact.published_at, fact.event_start, edge.end_date

    calls, published, start, end = ingest(None)
    assert calls > 0 and pd.isna(published) and pd.isna(start) and pd.isna(end)
    assert ingest("2024-05-10") == (0, "2024-05-10", "2024-06-01", "2024-06")
    # A run without a date does not take the known one away.
    assert ingest(None) == (0, "2024-05-10", "2024-06-01", "2024-06")
    connection.close()


class Ending(Reading):
    """Both models read "will stop next month"."""

    def _answer(self, prompt):
        reply = super()._answer(prompt)
        if reply == self.extraction:
            graph = json.loads(reply)
            graph["relationships"][0]["properties"].update(
                status="planned_end", event_date="next month", event_phrase="will stop")
            return json.dumps(graph)
        return reply.replace('"status": "active"', '"status": "planned_end", "event_date": "next month"')
