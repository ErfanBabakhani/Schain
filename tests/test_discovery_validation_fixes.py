"""Regressions: Prompt 7 reachability, supplier-list facts, direction flips, judge replies."""

from __future__ import annotations

import json
import re

import pandas as pd
import pytest
from neo4j_graphrag.llm import LLMResponse

from schain.documents import make_document
from schain.expansion.escalation import build_escalation_queries
from schain.kg.facts import FACT_COLUMNS, upsert_facts_parquet
from schain.kg.list_extract import extract_supplier_list_facts
from schain.kg.validate import validate_facts_frame
from schain.llm.adjudication import adjudicate_supply_direction, second_pass_evidence
from schain.pipeline import process_document

from .conftest import StubLLM


class JudgeLLM(StubLLM):
    """Fixed direction and second-pass answers; by default endorses the proposed edge."""

    def __init__(self, direction=None, second=None, batch="supports", **kwargs):
        super().__init__(**kwargs)
        self.direction, self.second, self.batch = direction, second, batch

    def _answer(self, prompt: str) -> str:
        if prompt.startswith("Decide whether the evidence"):
            supplier, customer = self.direction or (
                re.search(r"claimed supplier\): (.*)", prompt)[1],
                re.search(r"claimed customer\): (.*)", prompt)[1],
            )
            return json.dumps({"supported": True, "status": "resolved",
                               "supplier": supplier, "customer": customer})
        if prompt.startswith("Does this exact evidence"):
            return json.dumps(self.second)
        return super()._answer(prompt).replace('"supports"', f'"{self.batch}"')


class PlannerLLM(StubLLM):
    def __init__(self, fail_first=False):
        super().__init__()
        self.fail_first, self.calls = fail_first, 0

    def invoke(self, input, message_history=None, system_instruction=None):
        self.calls += 1
        if self.fail_first and self.calls == 1:
            raise RuntimeError("model unavailable")
        return LLMResponse(content=json.dumps(
            {"upstream_categories": ["cathodes"], "queries": ['"BMW" planned-by-model']}))


def _fact(subject, subject_type, obj, obj_type, evidence, **extra):
    row = dict.fromkeys(FACT_COLUMNS)
    row.update(
        fact_id="before", doc_id="d1", chunk_index=0, relation="suppliesTo", evidence=evidence,
        subject_id=f"{subject_type}:{subject}".lower(), subject_type=subject_type,
        subject_name=subject, subject_mention=subject,
        object_id=f"{obj_type}:{obj}".lower(), object_type=obj_type,
        object_name=obj, object_mention=obj, **extra,
    )
    return row


def _validate(row, config, ontology, llm):
    return validate_facts_frame(
        pd.DataFrame([row]), config=config, ontology=ontology, llm=llm,
        document_text=row["evidence"],
    )


# --- Prompt 7 ----------------------------------------------------------------------


def test_llm_plan_is_requested_after_the_rescue_stage(expand_config):
    llm = PlannerLLM()
    rescue = ["directional", "broad", "component"]
    build_escalation_queries(expand_config, "BMW", 0, llm=llm, stages=rescue)
    assert llm.calls == 0
    for _ in range(2):  # the second build must reuse the cached model plan
        specs = build_escalation_queries(
            expand_config, "BMW", 0, llm=llm, stages=[*rescue, "llm_planned"])
        assert any("planned-by-model" in spec["query"] for spec in specs)
    assert llm.calls == 1


def test_failed_planner_call_is_retried_by_the_next_stage(expand_config):
    llm = PlannerLLM(fail_first=True)
    first = build_escalation_queries(expand_config, "BMW", 0, llm=llm, stages=["llm_planned"])
    assert first  # heuristic fallback
    second = build_escalation_queries(expand_config, "BMW", 0, llm=llm, stages=["llm_planned"])
    assert any("planned-by-model" in spec["query"] for spec in second)


# --- supplier lists ----------------------------------------------------------------


def _process_list(text, config, connection, ontology):
    config["source_reputation"]["enabled"] = False
    document = make_document(text, source_url="https://example.com/a", provider="general_web")
    document["origin_entity_name"] = "BMW"
    llm = JudgeLLM(extraction='{"nodes": [], "relationships": []}')
    process_document(document, config, connection, llm, ontology, None,
                     origin_entity="company:bmw", tier=0)
    path = config["storage"]["extracted_facts"]
    return pd.read_parquet(path)


def test_list_facts_survive_storage_with_ids_and_provenance(
    expand_config, connection, ontology
):
    facts = _process_list("Bayerische Motoren Werke AG key suppliers\n- Bosch\n- Valeo\n- Brembo\n",
                          expand_config, connection, ontology)
    assert sorted(facts.subject_name) == ["Bosch", "Brembo", "Valeo"]
    assert facts.fact_id.notna().all() and facts.fact_id.is_unique
    assert set(facts.object_id) == {"company:bmw"} and set(facts.object_name) == {"BMW"}
    assert set(facts.object_mention) == {"Bayerische Motoren Werke AG"}
    assert set(facts.origin_entity) == {"company:bmw"} and set(facts.provider) == {"general_web"}
    assert facts.expansion_relevant.all() and facts.extracted_at.notna().all()


def test_another_companys_supplier_list_is_not_given_to_the_origin(
    expand_config, connection, ontology
):
    facts = _process_list(
        "BMW buys cells from CATL.\n\nKey suppliers of CATL:\n- Tianqi Lithium\n- Capchem\n",
        expand_config, connection, ontology)
    assert facts.empty


@pytest.mark.parametrize("text", [
    "Key suppliers of CATL:\n- Tianqi Lithium, which also serves BMW\n",
    "Key suppliers, BMWorks catalogue\n- Bosch\n",
])
def test_customer_must_be_named_by_the_list(text):
    assert extract_supplier_list_facts(
        text, doc_id="d1", origin_name="BMW", origin_id="company:bmw") == []


# --- direction ---------------------------------------------------------------------


def test_flip_cannot_create_an_inadmissible_edge(expand_config, ontology):
    row = _fact("Escondida mine", "Mine", "BHP", "Company",
                "Escondida mine and BHP signed a supply agreement.")
    accepted, rejected = _validate(row, expand_config, ontology,
                                   JudgeLLM(direction=("BHP", "Escondida mine")))
    assert accepted.empty
    assert rejected.rejection_reason.tolist() == ["flipped_direction_ontology_invalid"]
    assert rejected.subject_name.tolist() == ["Escondida mine"]


def test_flip_refreshes_identity_and_origin_relevance(expand_config, ontology):
    row = _fact("Arbor", "Company", "Northstar", "Company",
                "Northstar and Arbor signed a supply agreement.",
                origin_entity="company:arbor", expansion_relevant=False)
    accepted, _ = _validate(row, expand_config, ontology,
                            JudgeLLM(direction=("Northstar", "Arbor")))
    fact = accepted.iloc[0]
    assert (fact.subject_id, fact.object_id) == ("company:northstar", "company:arbor")
    assert fact.fact_id != "before" and bool(fact.expansion_relevant) is True


@pytest.mark.parametrize("answer, count", [
    (("Northstar", "Arbor"), 1),
    (("Northstar Cells", "Arbor"), 1),
    (("Northstar", "Someone Else"), 0),
])
def test_judge_may_use_the_names_in_the_quote(answer, count, expand_config, ontology):
    row = _fact("Northstar Cells", "Company", "Arbor Mobility", "Company",
                "Northstar and Arbor signed a supply agreement.")
    row.update(subject_mention="Northstar", object_mention="Arbor")
    accepted, _ = _validate(row, expand_config, ontology, JudgeLLM(direction=answer))
    assert len(accepted) == count
    if count:
        assert accepted.iloc[0].subject_name == "Northstar Cells"


# --- judge replies -----------------------------------------------------------------


@pytest.mark.parametrize("reply, expected", [
    ({"decision": "YES", "supported": True, "correct_relation": "suppliesTo",
      "correct_direction": True}, "YES"),
    ({"decision": "YES", "supported": True, "correct_direction": None}, "YES"),
    ({"decision": "YES", "supported": False}, "AMBIGUOUS"),
    ({"decision": "YES", "correct_direction": False}, "AMBIGUOUS"),
    ({"decision": "YES", "correct_relation": "owns"}, "AMBIGUOUS"),
])
def test_contradictory_second_pass_is_not_a_yes(reply, expected, expand_config):
    expand_config["expansion"]["retrieval"]["evidence_second_pass"] = True  # off by default
    row = _fact("Bosch", "Company", "BMW", "Company", "Bosch supplies brakes to BMW.")
    for _ in range(2):  # fresh, then cached
        assert second_pass_evidence(JudgeLLM(second=reply), expand_config, row) == expected


@pytest.mark.parametrize("setting, accepted_count", [(None, 0), (False, 0), (True, 1)])
def test_second_pass_runs_only_when_enabled(setting, accepted_count, expand_config, ontology):
    retrieval = expand_config["expansion"]["retrieval"]
    assert retrieval["evidence_second_pass"] is False  # shipped configuration
    if setting is None:  # an ingest config has no such key
        del retrieval["evidence_second_pass"]
    else:
        retrieval["evidence_second_pass"] = setting
    row = _fact("Bosch", "Company", "BMW", "Company", "Bosch supplies brakes to BMW.")
    llm = JudgeLLM(batch="unclear", second={"decision": "YES", "supported": True})
    accepted, rejected = _validate(row, expand_config, ontology, llm)
    assert len(accepted) == accepted_count
    # An unclear fact stays on file, apart from the contradicted ones.
    assert rejected.get("rejection_reason", pd.Series(dtype=str)).tolist() == (
        [] if accepted_count else ["evidence_not_entailed"])


@pytest.mark.parametrize("broken", [RuntimeError("timeout"), "null"])
def test_failed_judge_calls_are_not_remembered(broken, expand_config):
    class Broken(StubLLM):
        def invoke(self, input, message_history=None, system_instruction=None):
            if isinstance(broken, Exception):
                raise broken
            return LLMResponse(content=broken)

    expand_config["expansion"]["retrieval"]["evidence_second_pass"] = True  # off by default
    row = _fact("Bosch", "Company", "BMW", "Company", "Bosch supplies brakes to BMW.")
    edge = dict(subject="Bosch", obj="BMW", evidence=row["evidence"])
    good = JudgeLLM(second={"decision": "YES", "supported": True})
    assert adjudicate_supply_direction(Broken(), expand_config, **edge)["status"] == "ambiguous"
    assert adjudicate_supply_direction(good, expand_config, **edge)["status"] == "resolved"
    assert second_pass_evidence(Broken(), expand_config, row) == "AMBIGUOUS"
    assert second_pass_evidence(good, expand_config, row) == "YES"
