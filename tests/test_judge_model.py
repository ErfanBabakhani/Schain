"""A separate judge model validates what the main model extracted."""
import pandas as pd
import pytest

from schain.config import storage_path
from schain.documents import make_document
from schain.ingest import run_ingest
from schain.llm.adjudication import adjudicate_supply_direction
from schain.llm.provider import build_judge_llm, build_llm
from schain.ontology import load_ontology
from schain.pipeline import process_document
from schain.run_config import _identity
from schain import state

from .conftest import DOCUMENT_TEXT, StubLLM


class Named(StubLLM):
    def __init__(self, name):
        super().__init__()
        self.model_name = name


@pytest.fixture
def connection(ingest_config):
    connection = state.connect(storage_path(ingest_config, "state_db"))
    yield connection
    connection.close()


def is_validation(prompt):
    return "Candidates:" in prompt


def test_the_judge_validates_and_the_main_model_extracts(ingest_config, connection):
    extractor, judge = Named("extractor"), Named("judge")
    summary = process_document(make_document(DOCUMENT_TEXT), ingest_config, connection, extractor,
                               load_ontology(), judge_llm=judge)
    assert extractor.extraction_calls and extractor.disambiguation_calls
    assert not any(map(is_validation, extractor.prompts))
    assert judge.prompts and all(map(is_validation, judge.prompts))
    # Both models count towards the document's calls, under the right stage.
    assert summary["llm_calls"] == len(extractor.prompts) + len(judge.prompts)
    assert summary["llm_calls_by_stage"]["validation"] == len(judge.prompts)
    facts = pd.read_parquet(storage_path(ingest_config, "extracted_facts"))
    assert set(facts.judge_model) == {"judge"}


def test_without_a_judge_the_main_model_does_both(ingest_config, connection):
    llm = Named("only")
    process_document(make_document(DOCUMENT_TEXT), ingest_config, connection, llm, load_ontology())
    assert any(map(is_validation, llm.prompts))
    facts = pd.read_parquet(storage_path(ingest_config, "extracted_facts"))
    assert set(facts.judge_model) == {"only"}


def test_ingest_passes_the_judge_on(ingest_config, connection, tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "a.txt").write_text(DOCUMENT_TEXT, encoding="utf-8")
    judge = Named("judge")
    run_ingest(ingest_config, connection, StubLLM(), load_ontology(), None, tmp_path / "in",
               judge_llm=judge)
    assert any(map(is_validation, judge.prompts))


def test_the_judge_block_states_only_what_differs():
    llm = {"model": "a", "base_url": "http://x/v1", "temperature": 0.0, "max_tokens": 50}
    assert build_judge_llm({"llm": llm}) is None
    assert build_judge_llm({"llm": llm, "judge_llm": None}) is None
    judge = build_judge_llm({"llm": llm, "judge_llm": {
        "model": "b", "base_url": "http://y/v1", "chat_template_kwargs": {"reasoning_effort": "low"}}})
    assert (judge.model_name, str(judge.client.base_url)) == ("b", "http://y/v1/")
    assert judge.model_params["max_tokens"] == 50
    assert judge.model_params["extra_body"] == {
        "chat_template_kwargs": {"reasoning_effort": "low", "enable_thinking": False}}
    assert build_llm({"llm": llm}).model_params["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}}


def test_a_cached_direction_is_not_reused_for_another_judge(ingest_config):
    class Direction(Named):
        def _answer(self, prompt):
            self.prompts.append(prompt)
            return '{"supported": true, "status": "resolved", "supplier": "A", "customer": "B"}'

    first, second = Direction("one"), Direction("two")
    for llm in (first, first, second):
        adjudicate_supply_direction(llm, ingest_config, subject="A", obj="B", evidence="A sold to B.")
    assert (len(first.prompts), len(second.prompts)) == (1, 1)


def test_the_judge_is_part_of_the_experiment_identity():
    llm = {"model": "a"}
    alone = _identity({"llm": llm}, None)
    assert "judge_llm" not in alone and alone == _identity({"llm": llm, "judge_llm": None}, None)
    judged = _identity({"llm": llm, "judge_llm": {"model": "b", "base_url": "http://y"}}, None)
    assert judged["judge_llm"] == {"model": "b"}
