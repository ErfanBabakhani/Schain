"""What validation stores about time: full sentences, event dates and separate events."""
import pandas as pd
import pytest

from schain.documents import load_document, make_document
from schain.kg.facts import FACT_COLUMNS, candidate_fact_id, event_key, fact_id, row_fact_id
from schain.kg.validate import _source_passages, validate_facts_frame
from schain.ontology import load_ontology
from schain.sources.base import SearchResult
from schain.sources.retrieve import document_kwargs_from_result

NO_MODEL = {"validation": {"evidence": {"enabled": False}}}


def candidate(evidence, subject="Takata", obj="Honda", **values):
    row = dict.fromkeys(FACT_COLUMNS)
    row.update(
        doc_id="doc", chunk_index=0, relation="suppliesTo", evidence=evidence,
        subject_id=f"company:{subject.lower()}", subject_name=subject, subject_mention=subject,
        subject_type="Company", object_id=f"company:{obj.lower()}", object_name=obj,
        object_mention=obj, object_type="Company", published_at="2016-03-01",
    )
    row.update(values)
    row["fact_id"] = row_fact_id(row)
    return row


@pytest.fixture(autouse=True)
def direction_judge(monkeypatch):
    """Agree with the proposed direction; endings are worded in ways no template covers."""
    monkeypatch.setattr(
        "schain.llm.adjudication.adjudicate_supply_direction",
        lambda llm, config, *, subject, obj, **_: {
            "supported": True, "status": "resolved", "supplier": subject, "customer": obj},
    )


def validated(text, *rows):
    accepted, rejected = validate_facts_frame(
        pd.DataFrame(rows, columns=FACT_COLUMNS), config=NO_MODEL, ontology=load_ontology(),
        document_text=text, llm=object(),
    )
    return accepted.to_dict("records"), rejected.to_dict("records")


TAKATA = "A short intro. Takata supplied airbags to Honda until 2015. Honda builds cars."


def test_a_shortened_quote_is_replaced_by_the_whole_source_sentence():
    row = candidate("Takata supplied airbags to Honda", extracted_status="past_only")
    [fact], _ = validated(TAKATA, row)
    assert fact["evidence"] == "Takata supplied airbags to Honda until 2015."
    assert fact["original_evidence"] == "Takata supplied airbags to Honda"
    assert fact["fact_id"] == row_fact_id(fact) != row["fact_id"]


def test_a_complete_quote_is_left_alone():
    row = candidate("Takata supplied airbags to Honda until 2015.")
    [fact], _ = validated(TAKATA, row)
    assert (fact["evidence"], fact["fact_id"]) == (row["evidence"], row["fact_id"])


def test_text_without_sentences_does_not_become_one_giant_quote():
    quote = "Takata supplied airbags to Honda"
    [fact], _ = validated(quote + " and more words" * 80, candidate(quote))
    assert fact["evidence"] == quote


@pytest.mark.parametrize("text, expected", [
    ("CATL Co. Limited supplies BMW. BMW sells cars.",
     ["CATL Co. Limited supplies BMW.", "BMW sells cars."]),
    ("Tesla Inc. buys cells. Dr. Smith agreed.", ["Tesla Inc. buys cells.", "Dr. Smith agreed."]),
    ("Bosch supplies Ford Motor Co. The deal is new.",
     ["Bosch supplies Ford Motor Co.", "The deal is new."]),
    # A PDF line break in mid-sentence, a heading and a list.
    ("CATL will stop supplying BMW\nafter 2015. Done.",
     ["CATL will stop supplying BMW\nafter 2015.", "Done."]),
    ("Suppliers of BMW:\nbosch\nValeo", ["Suppliers of BMW:", "bosch", "Valeo"]),
    ("A headline\n\nbody text", ["A headline", "body text"]),
    ("", []),
])
def test_sentence_boundaries(text, expected):
    assert _source_passages(text) == expected


def test_the_event_date_is_stored_as_written_and_as_a_period():
    row = candidate(TAKATA.split(". ")[1] + ".", extracted_status="past_only", event_date="2015",
                    event_phrase="supplied until")
    [fact], _ = validated(TAKATA, row)
    assert (fact["event_date"], fact["event_start"], fact["event_end"]) == (
        "2015", "2015-01-01", "2015-12-31")
    # Without a judge an ending is not certain.
    assert fact["supply_status"] == "uncertain"


def test_a_relative_date_uses_the_publication_date():
    text = "Samsung SDI will stop supplying Rivian at the end of next month."
    row = candidate(text, "Samsung SDI", "Rivian", extracted_status="planned_end",
                    event_date="the end of next month", published_at="2026-12-10")
    [fact], _ = validated(text, row)
    assert (fact["event_start"], fact["event_end"]) == ("2027-01-01", "2027-01-31")


@pytest.mark.parametrize("invented", ["2013", "June 2013", "last summer"])
def test_a_date_that_is_not_in_the_text_is_dropped(invented):
    [fact], _ = validated(TAKATA, candidate("Takata supplied airbags to Honda until 2015.",
                                            extracted_status="ended", event_date=invented))
    assert (fact["event_date"], fact["event_end"]) == (None, None)


@pytest.mark.parametrize("sentence, stored", [
    ("Takata ended its supply of airbags to Honda.", None),
    ("On 1 March 2016 Takata ended its supply of airbags to Honda.", "1 March 2016"),
])
def test_the_publication_day_is_not_taken_for_the_event_date(sentence, stored):
    row = candidate(sentence, extracted_status="ended", event_date="1 March 2016")
    [fact], _ = validated(f"Published 1 March 2016\n\n{sentence}", row)
    assert fact["event_date"] == stored


def test_two_events_in_one_sentence_are_two_facts():
    text = "ZF stopped supplying axles to Porsche in 2020 but still supplies gearboxes to Porsche."
    rows = [candidate(text, "ZF", "Porsche", extracted_status=status, event_phrase=phrase)
            for status, phrase in (("ended", "stopped supplying"), ("active", "still supplies"))]
    facts, _ = validated(text, *rows)
    assert len({fact["fact_id"] for fact in facts}) == 2


def test_identities_of_facts_without_a_status_did_not_change():
    assert event_key(candidate("x")) == "" == event_key({"extracted_status": float("nan")})
    assert event_key({"relation": "owns", "extracted_status": "ended"}) == ""
    assert fact_id("d", "s", "r", "o", "e", 1, "") == fact_id("d", "s", "r", "o", "e", 1)
    assert candidate_fact_id("d", "s", "r", "o", "e", "") == candidate_fact_id("d", "s", "r", "o", "e")


def test_an_ending_sentence_can_be_recovered_but_a_denial_still_cannot():
    text = "As of 2015, Takata no longer supplies airbags to Honda."
    paraphrase = "Takata no longer supplies Honda"
    [fact], _ = validated(text, candidate(paraphrase, extracted_status="ended"))
    assert fact["evidence_repair_status"] == "succeeded" and fact["evidence"] == text
    _, [rejected] = validated(text, candidate(paraphrase, extracted_status="active"))
    assert rejected["rejection_reason"] == "evidence_not_in_source"
    assert rejected["extracted_status"] == "active"


def test_the_publication_date_reaches_the_document(tmp_path):
    result = SearchResult(provider="p", query="q", title="T", url="https://x.test/a",
                          published="Wed, 04 Mar 2026 10:00:00 GMT")
    assert document_kwargs_from_result(result)["published_at"] == "2026-03-04"
    assert make_document("CATL supplies BMW.")["published_at"] is None
    path = tmp_path / "news.txt"
    path.write_text("Published 4 March 2026\nCATL supplies BMW.", encoding="utf-8")
    assert load_document(path)["published_at"] == "2026-03-04"
