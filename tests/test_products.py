"""Products, pauses and reductions next to the state of the whole relation."""
import json
from datetime import date

import pandas as pd
import pytest

from schain.kg.products import _group_items, relation_state, settle_item
from schain.kg.validate import EVIDENCE_BATCH_PROMPT, SUPPLY_DETAILS_PROMPT, validate_facts_frame
from schain.kg.writer import write_relation_states
from schain.ontology import SupplyChainERTemplate, SupplyDetailsTemplate, build_graph_schema

AS_OF = date(2026, 12, 1)


def said(published, status="active", item=None, scope="relation", change=None, doc=None, **more):
    return {"doc_id": doc or f"{published}{item}{status}", "published_at": published,
            "supply_status": status, "supplied_item": item, "judged_scope": scope,
            "change": change, **more}


def state(*rows):
    result = relation_state(rows, AS_OF)
    products = {row["product"]: row["state"] for row in json.loads(result["products"] or "[]")}
    return result["supply_state"], products, result["change"]


def test_the_end_of_one_product_leaves_the_other():
    rows = [said("2026-01-05", item="seats"), said("2026-01-05", item="belts"),
            said("2026-05-01", "ended", "seats", "product")]
    assert state(*rows) == ("active", {"belts": "active", "seats": "ended"}, None)


def test_when_all_known_products_ended_the_relation_is_uncertain_until_newer_news():
    rows = [said("2026-01-05", item="seats"), said("2026-05-01", "ended", "seats", "product")]
    result = relation_state(rows, AS_OF)
    assert (result["supply_state"], result["state_reason"]) == ("uncertain", "all_known_products_ended")
    assert result["needs_review"] and result["start_date"] is None
    # Supply reported later keeps the relation, but does not reopen the ended product.
    assert state(*rows, said("2026-07-01")) == ("active", {"seats": "ended"}, None)
    # Seen from the day before the ending, nothing had ended.
    assert relation_state(rows, date(2026, 4, 30))["supply_state"] == "active"


def test_the_end_at_one_plant_does_not_end_the_product():
    rows = [said("2026-01-05", item="climate controls"),
            said("2026-05-01", "ended", "climate controls", "part")]
    assert state(*rows)[:2] == ("active", {"climate controls": "active"})


def test_the_end_of_the_relation_ends_every_product():
    rows = [said("2026-01-05", item="seats"), said("2026-05-01", "ended")]
    assert state(*rows) == ("ended", {"seats": "ended"}, None)


def test_a_pause_holds_until_normal_supply_is_reported():
    paused = [said("2026-01-05"), said("2026-05-01", change="paused", change_date="2026-04")]
    result = relation_state(paused, AS_OF)
    assert (result["supply_state"], result["change"], result["change_date"]) == ("active", "paused", "2026-04")
    assert state(*paused, said("2026-06-01"))[2] is None
    assert state(*paused, said("2026-05-01", "renewed"))[2] is None
    # One paused product or plant is not a paused relation.
    assert state(said("2026-01-05"), said("2026-05-01", item="seats", scope="product", change="paused"),
                 said("2026-05-01", item="belts"))[2] is None
    assert state(said("2026-01-05"), said("2026-05-01", scope="part", change="paused"))[2] is None


def test_the_change_that_began_last_counts():
    """The pause was reported first but begins later than the reduction."""
    rows = [{**said("2026-01-05"), "doc_id": "d0"},
            said("2026-02-01", change="paused", doc="d1", change_date="2026-05-01"),
            said("2026-03-01", change="reduced", doc="d2", change_date="2026-04-01")]
    changes = [relation_state(rows, day)["change"] for day in (
        date(2026, 3, 15), date(2026, 4, 2), date(2026, 5, 2))]
    assert changes == [None, "reduced", "paused"]
    # A newer report of the same kind moves the day.
    moved = said("2026-03-10", change="paused", doc="d3", change_date="2026-04-10")
    assert relation_state([*rows, moved], date(2026, 6, 1))["change_date"] == "2026-04-10"


def test_names_of_one_product():
    assert _group_items(["steel", "battery cells", "the battery cell"]) == {
        "steel": "steel", "battery cells": "battery cells", "the battery cell": "battery cells"}
    assert set(_group_items(["battery", "batteries"]).values()) == {"battery"}
    # The end of a special kind says nothing about the rest.
    rows = [said("2026-01-05", item="steel"), said("2026-05-01", "ended", "stainless steel", "product")]
    assert state(*rows) == ("active", {"steel": "active", "stainless steel": "ended"}, None)


def test_an_announced_pause_counts_from_its_first_day():
    rows = [said("2026-01-01"), said("2026-01-02", change="paused", change_date="2026-03"),
            said("2026-02-01")]
    changes = {day: relation_state(rows, date.fromisoformat(day))["change"]
               for day in ("2026-01-10", "2026-02-28", "2026-03-01")}
    assert changes == {"2026-01-10": None, "2026-02-28": None, "2026-03-01": "paused"}
    assert relation_state([*rows, said("2026-04-01")], date(2026, 5, 1))["change"] is None


@pytest.mark.parametrize("extracted, judged, expected", [
    ("battery cells", "cells", "battery cells"), ("cells", "battery cells", "battery cells"),
    ("cells", "", None), ("cells", "modules", None), ("cathodes", "cathodes", None)])
def test_a_product_needs_both_models_and_the_sentence(extracted, judged, expected):
    assert settle_item(extracted, judged, "Alpha supplies battery cells and modules to Beta.") == expected


class Judge:
    model_name = "judge"

    def __init__(self, **answer):
        self.answer, self.prompts = answer, []

    def invoke(self, prompt, *args, **kwargs):
        self.prompts.append(prompt)
        ids = [json.loads(line)["candidate_fact_id"] for line in prompt.splitlines()
               if line.startswith('{"candidate_fact_id"')]
        content = json.dumps({"results": [
            {"candidate_fact_id": key, "decision": "supports", **self.answer} for key in ids]})
        return type("Answer", (), {"content": content})()


@pytest.mark.parametrize("switched_on", [True, False])
def test_the_longer_prompt_is_used_only_when_switched_on(ingest_config, ontology, switched_on):
    config = ingest_config
    config.setdefault("temporal", {})["read_products_and_changes"] = switched_on
    sentence = "Alpha Metals, which supplies steel coils to Beta Motors, suspended deliveries in March 2026."
    fact = {
        "doc_id": "d", "chunk_index": 0, "relation": "suppliesTo", "evidence": sentence,
        "subject_id": "company:alpha", "subject_type": "Company", "subject_name": "Alpha Metals",
        "subject_mention": "Alpha Metals", "object_id": "company:beta", "object_type": "Company",
        "object_name": "Beta Motors", "object_mention": "Beta Motors",
        "published_at": "2026-03-20", "extracted_status": "active", "event_phrase": "suspended deliveries",
        "extracted_item": "steel coils", "extracted_change": "paused", "extracted_change_date": "March 2026"}
    judge = Judge(status="active", scope="product", event_date="", supplied_item="coils",
                  change="paused", change_date="March 2026")
    accepted, rejected = validate_facts_frame(
        pd.DataFrame([fact]), config=config, ontology=ontology, llm=judge, document_text=sentence)
    assert rejected.empty, rejected.rejection_reason.tolist()
    row = accepted.iloc[0]
    assert ('"product" if it' in judge.prompts[0]) is switched_on
    assert row.judged_scope == ("product" if switched_on else "unknown")
    assert (row.supplied_item, row.change, row.change_date) == ("steel coils", "paused", "2026-03")


def test_the_prompts_without_the_switch_are_unchanged(ontology):
    for text in (SupplyChainERTemplate.DEFAULT_TEMPLATE, EVIDENCE_BATCH_PROMPT):
        assert "supplied_item" not in text and "withdrawn" not in text
    for text in (SupplyDetailsTemplate.DEFAULT_TEMPLATE, SUPPLY_DETAILS_PROMPT):
        assert "supplied_item" in text and "a decision to end it was withdrawn" in text

    def names(details):
        schema = build_graph_schema(ontology, details)
        return {p.name for r in schema.relationship_types if r.label == "suppliesTo" for p in r.properties}
    assert names(True) - names(False) == {"supplied_item", "change", "change_date"}
    assert SupplyDetailsTemplate().format(text="x", schema={}, examples="y")


def test_the_final_state_is_written_to_the_graph():
    calls = []
    driver = type("Driver", (), {"execute_query": lambda self, query, **more: calls.append((query, more))})()
    edges = [{"relation": "suppliesTo", "subject_id": "a", "object_id": "b", "supply_state": "ended",
              "end_date": "2026-05", "needs_review": False, "change": float("nan")},
             {"relation": "owns", "subject_id": "a", "object_id": "b"}]
    assert write_relation_states(driver, "neo4j", edges, "2026-12-01") == 1
    (query, more), = calls
    written = more["rows"][0]["state"]
    assert "SET r += row.state" in query and written["supply_state"] == "ended"
    assert written["change"] is None and written["state_as_of"] == "2026-12-01"
