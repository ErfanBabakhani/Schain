"""When a company makes a product, read from the evidence sentence by rules."""
from datetime import date

import pandas as pd
import pytest

from schain.kg.production import production_state, production_status
from schain.kg.support import aggregate_edge_support


@pytest.mark.parametrize("sentence, product, expected", [
    ("BMW will build the Neue Klasse battery in Debrecen from 2028.", "Neue Klasse battery", "planned_start"),
    ("Production of the Model Q is set to start in 2028.", "Model Q", "planned_start"),
    ("The EX60 will be built in Sweden.", "EX60", "planned_start"),
    ("ACME plans to open a new plant in Ohio to make cells.", "cells", "planned_start"),
    ("It has not yet started production of cells.", "cells", "planned_start"),
    ("Volvo stopped producing the S60 in 2024 and now builds the EX90.", "S60", "ended"),
    ("Volvo stopped producing the S60 in 2024 and now builds the EX90.", "EX90", "active"),
    ("Production of the i3 ended in 2022.", "i3", "ended"),
    ("ACME no longer makes tyres.", "tyres", "ended"),
    ("ACME will discontinue the Polo.", "Polo", "planned_end"),
    ("ACME began series production of cells in May 2025.", "cells", "started"),
    ("ACME, which makes brakes, will start producing motors in 2027.", "brakes", "active"),
    ("ACME makes brakes and will start producing motors in 2027.", "motors", "planned_start"),
    ("ACME ended the year with record sales of seats.", "seats", "active"),
    ("ACME, whose strike ended in May, makes brakes.", "brakes", "active"),
    ("ACME makes seats.", "bumpers", "active")])
def test_the_sentence_says_whether_a_product_is_made_now(sentence, product, expected):
    assert production_status(sentence, [product]) == expected


def fact(evidence, published, **more):
    return {"fact_id": evidence, "doc_id": published, "subject_id": "company:a", "subject_name": "ACME",
            "subject_type": "Company", "relation": "produces", "object_id": "product:cells",
            "object_name": "cells", "object_type": "Product", "evidence": evidence,
            "published_at": published, "ontology_valid": True, "evidence_validated": True, **more}


def test_a_plan_is_not_production_until_a_source_says_so():
    plan = fact("ACME will build cells from 2028.", "2026-05-01")
    made = fact("ACME started production of cells in March 2028.", "2028-04-01")
    assert production_state([plan], date(2026, 12, 1))["supply_state"] == "planned"
    late = production_state([plan], date(2028, 6, 1))
    assert late["supply_state"] == "planned" and late["needs_review"]
    assert production_state([plan, made], date(2028, 6, 1))["supply_state"] == "active"


def test_production_states_are_part_of_the_graph_and_can_be_left_out():
    facts = pd.DataFrame([fact("ACME will build cells from 2028.", "2026-05-01")])
    settings = {"temporal": {"as_of": "2026-12-01"}}
    assert aggregate_edge_support(facts, config=settings).iloc[0]["supply_state"] == "planned"
    settings["temporal"]["production_states"] = False
    assert aggregate_edge_support(facts, config=settings).iloc[0]["supply_state"] is None


@pytest.mark.parametrize("published, day, limit, expected", [
    ("2026-01-10", "2026-12-01", 365, False), ("2025-01-10", "2026-12-01", 365, True),
    ("2025-01-10", "2026-12-01", None, None)])
def test_an_old_confirmation_is_a_label_and_changes_no_state(published, day, limit, expected):
    facts = pd.DataFrame([fact("ACME supplies BMW.", published, relation="suppliesTo",
                               object_id="company:bmw", object_name="BMW", object_type="Company",
                               supply_status="active")])
    row = aggregate_edge_support(
        facts, config={"temporal": {"as_of": day, "stale_after_days": limit}}).iloc[0]
    assert (row["supply_state"], row["confirmation_is_old"]) == ("active", expected)
