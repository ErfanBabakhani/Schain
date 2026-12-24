"""The agreed examples of supply relations over time, through the whole pipeline.

The models are scripted with the answers they are asked for, so these tests check what the
code does with those answers. The twelfth example of the design, "BMW will produce ... from
2028", is not here: statuses exist for suppliesTo only.
"""
import json

import pandas as pd
import pytest

from schain import state
from schain.config import storage_path
from schain.documents import make_document
from schain.graph_export import build_graph_bundle
from schain.names import canonical_id
from schain.ontology import load_ontology
from schain.pipeline import process_document

from .conftest import StubLLM


class Said:
    """One supply relation as the extractor returns it, and the judge's reading of it."""

    def __init__(self, supplier, customer, evidence, phrase, status, date="", *,
                 judged=None, decision="supports", scope="relation", reversed_by_extractor=False):
        self.supplier, self.customer, self.evidence, self.phrase = supplier, customer, evidence, phrase
        self.status, self.date = status, date
        self.judged, self.decision, self.scope = judged or status, decision, scope
        self.reversed = reversed_by_extractor


class Extractor(StubLLM):
    def __init__(self, said):
        names = sorted({name for item in said for name in (item.supplier, item.customer)})
        ends = [(item.customer, item.supplier) if item.reversed else (item.supplier, item.customer)
                for item in said]
        super().__init__(
            extraction=json.dumps({
                "nodes": [{"id": name, "label": "Company", "properties": {"name": name}} for name in names],
                "relationships": [{
                    "type": "suppliesTo", "start_node_id": start, "end_node_id": end,
                    "properties": {"status": item.status, "event_date": item.date,
                                   "event_phrase": item.phrase, "evidence": item.evidence},
                } for item, (start, end) in zip(said, ends)],
            }),
            disambiguation='{"groups": []}',
        )


class Judge(StubLLM):
    model_name = "judge"

    def __init__(self, said):
        super().__init__()
        self.said = said
        self.candidates = []

    def _answer(self, prompt):
        self.prompts.append(prompt)
        if "Proposed subject" in prompt:
            item = next(item for item in self.said if item.evidence in prompt)
            return json.dumps({"supported": True, "status": "resolved",
                               "supplier": item.supplier, "customer": item.customer})
        asked = [json.loads(line) for line in prompt.split("Candidates:")[1].splitlines()
                 if line.startswith("{") and '"candidate_fact_id": "..."' not in line]
        self.candidates += asked
        answers = []
        for candidate in asked:
            item = next(item for item in self.said if item.phrase == candidate["event_hint"])
            answers.append({"candidate_fact_id": candidate["candidate_fact_id"],
                            "decision": item.decision, "status": item.judged,
                            "scope": item.scope, "event_date": item.date})
        return json.dumps({"results": answers})


@pytest.fixture
def run(ingest_config):
    ingest_config["temporal"]["as_of"] = "2026-12-24"
    connection = state.connect(storage_path(ingest_config, "state_db"))

    def run(text, *said, published=None):
        judge = Judge(said)
        process_document(make_document(text, published_at=published), ingest_config, connection,
                         Extractor(said), load_ontology(), judge_llm=judge)
        run.judge = judge
        run.facts = pd.read_parquet(storage_path(ingest_config, "extracted_facts"))
        run.rejected = pd.read_parquet(storage_path(ingest_config, "rejected_facts")) if (
            storage_path(ingest_config, "rejected_facts").exists()) else pd.DataFrame()
        support = pd.read_parquet(storage_path(ingest_config, "edge_support")).astype(object)
        support = support.where(support.notna(), None)
        return {(row["subject_name"], row["object_name"]): row for row in support.to_dict("records")}

    run.config = ingest_config
    yield run
    connection.close()


NORTHVOLT = ("Northvolt was selected as a supplier to BMW in 2020.",
             "In 2024 BMW cancelled the battery cell order, and Northvolt no longer supplies BMW.")
SWITCHED = ("Ford has replaced Firestone with Michelin as its tire supplier.",
            "Firestone previously supplied tires to Ford.")
LG = "LG Chem signed an agreement to supply battery cells to Faraday Future."

EXAMPLES = {
    "ongoing": (
        "Bosch supplies braking systems to BMW for its electric vehicle plants in Germany.", "2026-11-02",
        [("Bosch", "BMW", None, "supplies", "active")],
        {("Bosch", "BMW"): ("active", None, "2026-11-02")}),
    "renewed": (
        "BMW renewed its contract with Valeo in 2026, and Valeo continues to supply lighting modules to BMW.",
        "2026-11-02", [("Valeo", "BMW", None, "renewed its contract", "renewed", "2026")],
        {("Valeo", "BMW"): ("active", None, "2026-11-02")}),
    "selected, then cancelled": (
        " ".join(NORTHVOLT), "2024-06-20",
        [("Northvolt", "BMW", NORTHVOLT[0], "was selected", "planned_start", "2020"),
         ("Northvolt", "BMW", NORTHVOLT[1], "cancelled", "ended", "2024")],
        {("Northvolt", "BMW"): ("ended", "2024", None)}),
    "former": (
        "Takata, a former supplier to Honda, supplied airbag inflators to Honda until 2015.", "2017-06-26",
        [("Takata", "Honda", None, "supplied until", "past_only", "2015")],
        {("Takata", "Honda"): ("ended", "2015", None)}),
    "past period": (
        "Between 2010 and 2014, Panasonic supplied battery cells to Fisker.", None,
        [("Panasonic", "Fisker", None, "supplied", "past_only", "2014")],
        {("Panasonic", "Fisker"): ("ended", "2014", None)}),
    "ends next month": (
        "Samsung SDI will stop supplying battery cells to Rivian at the end of next month.", "2026-12-10",
        [("Samsung SDI", "Rivian", None, "will stop supplying", "planned_end", "the end of next month")],
        {("Samsung SDI", "Rivian"): ("ending", "2027-01", None)}),
    "bankrupt": (
        "Britishvolt supplied battery cells to Lotus before it went bankrupt and closed its factory.",
        "2023-01-17", [("Britishvolt", "Lotus", None, "supplied before", "past_only")],
        {("Britishvolt", "Lotus"): ("ended", None, None)}),
    "replaced": (
        " ".join(SWITCHED), "2026-11-02",
        [("Michelin", "Ford", SWITCHED[0], "replaced with", "active"),
         ("Firestone", "Ford", SWITCHED[1], "previously supplied", "past_only")],
        {("Michelin", "Ford"): ("active", None, "2026-11-02"), ("Firestone", "Ford"): ("ended", None, None)}),
    "old announcement": (
        f"Published 12 March 2016. {LG}", "2016-03-12",
        [("LG Chem", "Faraday Future", LG, "signed an agreement", "planned_start")],
        {("LG Chem", "Faraday Future"): ("planned", None, None)}),
    "ended by the customer": (
        "Tesla ended its supply agreement with Mobileye after a dispute over the Autopilot system.",
        "2016-07-26", [("Mobileye", "Tesla", None, "ended its supply agreement", "ended")],
        {("Mobileye", "Tesla"): ("ended", None, None)}),
}


def said(text, supplier, customer, evidence, phrase, status, date="", **options):
    return Said(supplier, customer, evidence or text, phrase, status, date, **options)


@pytest.mark.parametrize("name", EXAMPLES)
def test_agreed_examples(run, name):
    text, published, relations, expected = EXAMPLES[name]
    edges = run(text, *(said(text, *relation) for relation in relations), published=published)
    assert {key: (row["supply_state"], row["end_date"], row["last_confirmed"])
            for key, row in edges.items()} == expected


def test_a_reversed_ending_is_stored_with_the_right_direction(run):
    text = EXAMPLES["ended by the customer"][0]
    edges = run(text, said(text, "Mobileye", "Tesla", None, "ended its supply agreement", "ended",
                           reversed_by_extractor=True))
    assert edges[("Mobileye", "Tesla")]["supply_state"] == "ended"
    assert ("Tesla", "Mobileye") not in edges


def test_an_old_agreement_asks_for_review(run):
    text, published, relations, _ = EXAMPLES["old announcement"]
    [edge] = run(text, *(said(text, *item) for item in relations), published=published).values()
    assert edge["needs_review"]


def test_the_judge_sees_hint_context_and_date_but_not_the_extractors_status(run):
    text, published, relations, _ = EXAMPLES["selected, then cancelled"]
    run(text, *(said(text, *item) for item in relations), published=published)
    ending = next(item for item in run.judge.candidates if item["event_hint"] == "cancelled")
    assert (ending["context"], ending["published"]) == (text, "2024-06-20")
    assert not {"status", "extracted_status", "event_date"} & set(ending)


SOLD = "Alpha no longer supplies castings to Beta."


@pytest.mark.parametrize("options, status, fact_state", [
    # The judge must see the ending too.
    ({"judged": "active"}, "uncertain", "uncertain"),
    # "No longer supplies" read as a denial still tells that something ended.
    ({"decision": "contradicts"}, "uncertain", "uncertain"),
    # One product or contract does not close the relation.
    ({"scope": "part"}, "ended", "uncertain"),
    ({"judged": "nonsense"}, "uncertain", "uncertain"),
])
def test_an_ending_needs_both_models_and_the_whole_relation(run, options, status, fact_state):
    [edge] = run(SOLD, Said("Alpha", "Beta", SOLD, "no longer", "ended", **options)).values()
    assert run.facts.supply_status.tolist() == [status]
    assert (edge["supply_state"], bool(edge["frontier_eligible"])) == (fact_state, False)


def test_a_real_denial_and_an_unclear_ending_are_kept_in_the_rejected_table(run):
    denied = Said("Alpha", "Beta", SOLD, "no longer", "active", decision="contradicts")
    assert run(SOLD, denied) == {}
    unclear = "Gamma ended talks to supply castings to Beta."
    run(unclear, Said("Gamma", "Beta", unclear, "ended talks", "ended", decision="unclear"))
    reasons = dict(zip(run.rejected.subject_name, run.rejected.rejection_reason))
    assert reasons == {"Alpha": "evidence_contradicts", "Gamma": "evidence_not_entailed"}
    assert set(run.rejected.extracted_status) == {"active", "ended"}


def test_news_of_several_documents_is_combined_in_any_order(run):
    text = "Alpha supplies castings to Beta."
    supplies = Said("Alpha", "Beta", text, "supplies", "active")
    ended = Said("Alpha", "Beta", SOLD, "no longer", "ended")
    run(SOLD, ended, published="2025-05-01")
    [edge] = run(text, supplies, published="2021-05-01").values()
    assert (edge["supply_state"], edge["last_confirmed"], edge["fact_count"]) == ("ended", "2021-05-01", 2)


def test_the_exported_graph_carries_state_and_dated_evidence(run):
    text, published, relations, _ = EXAMPLES["former"]
    run(text, *(said(text, *item) for item in relations), published=published)
    bundle = build_graph_bundle(run.config)
    [edge] = bundle["edges"]
    assert edge["source"] == canonical_id("Company", "Takata")
    assert edge["temporal"]["supply_state"] == "ended" and edge["temporal"]["end_date"] == "2015"
    [evidence] = edge["evidence"]
    assert (evidence["supply_status"], evidence["event_date"], evidence["published_at"]) == (
        "past_only", "2015", "2017-06-26")
    assert bundle["metadata"]["as_of"] == "2026-12-24"
    assert bundle["statistics"]["supply_states"] == {"ended": 1}
    json.dumps(bundle, allow_nan=False)
