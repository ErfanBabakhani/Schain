"""The scores against hand labels, on cases small enough to count by hand."""
import copy
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from schain.validation.labelled import evaluate_labels, load_labels

LABELS = {
    "status": "provisional",
    "entities": {"a": {"name": "Alpha", "aliases": ["Alpha Metals"]}, "b": {"name": "Beta"},
                 "z": {"name": "Zeta"}, "e": {"name": "Alpha Energy"}},
    "documents": [
        {"doc_id": "d1", "event_group": "g1", "category": "ending", "published_at": "2026-03-02", "relations": [
            {"supplier": "a", "customer": "z", "state": "ended", "events": [
                {"status": "started", "date": "2019", "evidence": ["Alpha has supplied Zeta since 2019."]},
                {"status": "ended", "date": "2026-03-01", "scope": "whole",
                 "evidence": ["Alpha stopped on 1 March 2026.", "Deliveries by Alpha are over."]}]}]},
        {"doc_id": "d2", "event_group": "g2", "category": "simple", "published_at": "2026-04-01", "relations": [
            {"supplier": "b", "customer": "z", "state": "active", "events": [
                {"status": "active", "evidence": ["Beta supplies Zeta."]}]}]},
        {"doc_id": "d3", "event_group": "g3", "category": "none", "relations": []}]}


def fact(doc, supplier, customer, status, evidence, start=None, end=None, **more):
    return {"doc_id": doc, "relation": "suppliesTo", "subject_name": supplier, "subject_id": f"c:{supplier}",
            "object_name": customer, "object_id": f"c:{customer}", "supply_status": status,
            "evidence": evidence, "event_start": start, "event_end": end or start, **more}


RIGHT = [
    fact("d1", "Alpha", "Zeta", "started", "Alpha has supplied Zeta since 2019.", "2019-01-01", "2019-12-31"),
    fact("d1", "Alpha Metals", "Zeta", "ended", "Deliveries by Alpha are over.", "2026-03-01"),
    fact("d2", "Beta", "Zeta", "active", "Beta supplies Zeta.")]


def test_a_perfect_run_scores_one():
    result = evaluate_labels(LABELS, pd.DataFrame(RIGHT), repeats=50)
    assert result["relations"]["f1"] == result["events"]["status"]["f1"] == result["events"]["macro_f1"] == 1
    parts = result["conditional"]
    assert parts["listed_sentence_if_paired"] == 1 and result["to_check"] == []
    assert (parts["date_same_if_compared"], parts["mean_days_off"], result["dates"]["recall"]) == (1, 0, 1)
    # One company under two ids is a split, not a wrong merge.
    assert result["names"]["precision"] == 1 and result["names"]["recall"] < 1
    assert result["warning"] and result["intervals_95"]["relation_f1"] == [1, 1]


@pytest.mark.parametrize("customer", ["Zeta", "Gamma"])
@pytest.mark.parametrize("status", ["uncertain", None])
def test_an_undecided_event_counts_as_found(customer, status):
    """In a labelled relation and in an invented one."""
    extra = fact("d2", "Beta", customer, status, "Beta may deliver more.")
    result = evaluate_labels(LABELS, [*RIGHT, extra], repeats=0)
    assert result["events"]["status"]["precision"] == 0.75 and result["events"]["status"]["recall"] == 1
    assert result["events"]["found_as_uncertain"] == 1
    assert result["conditional"]["status_f1_without_uncertain"] == 1


def test_each_mistake_is_counted_in_its_own_place():
    found = [
        fact("d1", "Zeta", "Alpha", "active", "Alpha has supplied Zeta since 2019."),
        fact("d1", "Alpha", "Zeta", "past_only", "Alpha stopped on 1 March 2026.", "2026-03-04"),
        fact("d1", "Alpha Energy", "Zeta", "active", "Alpha Energy is new."),
        fact("d3", "Beta", "Zeta", "active", "Beta may supply Zeta.")]
    result = evaluate_labels(LABELS, found, repeats=0)
    relations = result["relations"]
    assert (relations["right"], relations["found"], relations["wanted"], relations["reversed"]) == (1, 4, 2, 1)
    # The past reading is paired with the ending by its sentence, although "started" is unmatched too.
    assert result["events"]["confusions"] == {"ended>past_only": 1}
    assert result["conditional"]["mean_days_off"] == 3 and result["dates"]["recall"] == 0
    assert result["events"]["per_status"]["ended"]["recall"] == 0
    kinds = sorted(point["kind"] for point in result["to_check"])
    assert kinds == ["extra relation"] * 3 + ["missed relation"]
    assert result["per_category"]["none"]["found"] == 1


def test_a_relation_that_was_not_found_lowers_the_final_recall():
    labels = copy.deepcopy(LABELS)
    labels["documents"][1]["relations"][0].update(state="ended")
    edges = [{"relation": "suppliesTo", "subject_name": "Alpha", "object_name": "Zeta", "supply_state": "ended"}]
    states = evaluate_labels(labels, RIGHT, edges, repeats=0)["states"]
    assert (states["ending_recall"], states["ending_recall_if_found"]) == (0.5, 1)
    assert (states["accuracy"], states["accuracy_if_found"], states["coverage"]) == (0.5, 1, 0.5)


def test_documents_that_disagree_need_a_timeline():
    labels = copy.deepcopy(LABELS)
    labels["documents"][2]["relations"] = [{"supplier": "b", "customer": "z", "state": "ended", "events": [
        {"status": "ended", "evidence": ["Beta stopped."]}]}]
    edges = [{"relation": "suppliesTo", "subject_name": "Beta", "object_name": "Zeta", "supply_state": "contested"}]
    states = evaluate_labels(labels, RIGHT, edges, repeats=0)["states"]
    assert (states["relations_wanted"], states["left_out_doubtful_or_documents_disagree"]) == (1, 1)
    labels["timelines"] = [{"supplier": "b", "customer": "z", "state": "contested"}]
    assert evaluate_labels(labels, RIGHT, edges, repeats=0)["states"]["relations_wanted"] == 2
    labels["timelines"][0]["state"] = "over"
    with pytest.raises(ValueError, match="timeline"):
        load_labels(labels)


def test_an_invented_ending_lowers_the_ending_precision():
    invented = fact("d2", "Alpha", "Beta", "ended", "Alpha left Beta.")
    edges = [{**{key: row[key] for key in ("relation", "subject_id", "object_id")}, "supply_state": state}
             for row, state in ((RIGHT[0], "ended"), (RIGHT[2], "active"), (invented, "ended"))]
    states = evaluate_labels(LABELS, [*RIGHT, invented], edges, repeats=0)["states"]
    assert (states["ending_precision"], states["ending_recall"], states["relations_invented"]) == (0.5, 1, 1)


def test_an_edge_means_the_company_of_its_document():
    """"Alpha" is Alpha Energy in the second document and Alpha in the first."""
    labels = copy.deepcopy(LABELS)
    labels["documents"][1]["names"] = {"Alpha": "e"}
    labels["documents"][1]["relations"][0]["supplier"] = "e"
    found = [RIGHT[0], {**fact("d2", "Alpha", "Zeta", "active", "Beta supplies Zeta."), "subject_id": "c:energy"}]
    edges = [{**found[0], "supply_state": "ended"}, {**found[1], "supply_state": "active"}]
    states = evaluate_labels(labels, found, edges, repeats=0)["states"]
    assert (states["accuracy"], states["relations_invented"]) == (1, 0)
    # An edge that belongs to documents outside the evaluated part is not an invention.
    labels["documents"][0]["split"] = "tune"
    states = evaluate_labels(labels, found, edges, split="test", repeats=0)["states"]
    assert (states["relations_wanted"], states["accuracy"], states["relations_invented"]) == (1, 1, 0)


def test_a_missed_relation_and_a_wrong_status_lower_the_status_score():
    missed = evaluate_labels(LABELS, RIGHT[:2], repeats=0)
    assert missed["conditional"]["status_accuracy_if_relation_found"] == 1
    assert (missed["events"]["status"]["precision"], missed["events"]["status"]["recall"]) == (1, 2 / 3)
    wrong = fact("d2", "Beta", "Zeta", "planned_end", "Something else.")
    result = evaluate_labels(LABELS, [*RIGHT[:2], wrong], repeats=0)
    assert result["conditional"]["status_accuracy_if_relation_found"] == result["events"]["status"]["f1"] == 2 / 3
    # Started and ended are right, active is missed, and planned_end is found but never labelled.
    assert result["events"]["macro_f1"] == 2 / 4


def test_events_are_paired_as_a_whole():
    """The first found ending fits both labels, the second one only the first label."""
    labels = copy.deepcopy(LABELS)
    labels["documents"] = [{"doc_id": "d1", "relations": [{"supplier": "a", "customer": "z", "state": "ended", "events": [
        {"status": "ended", "evidence": ["Alpha stopped the seats for Zeta.", "Alpha stopped twice this year."]},
        {"status": "ended", "evidence": ["Alpha stopped twice this year."]}]}]}]
    both = fact("d1", "Alpha", "Zeta", "ended", "Alpha stopped twice this year.")
    seats = fact("d1", "Alpha", "Zeta", "ended", "Alpha stopped the seats for Zeta.", supplied_item="seats")
    for found in ([both, seats], [seats, both]):
        assert evaluate_labels(labels, found, repeats=0)["events"]["status"]["right"] == 2


def test_the_same_status_in_another_sentence_is_left_to_a_person():
    other = fact("d2", "Beta", "Zeta", "active", "Zeta builds cars with parts from Beta.")
    result = evaluate_labels(LABELS, [*RIGHT[:2], other], repeats=0)
    assert result["events"]["status"]["right"] == 2
    assert result["events"]["same_status_in_another_sentence"] == 1
    assert [point["kind"] for point in result["to_check"]] == ["right status in another sentence"]


def test_the_end_of_another_contract_is_another_event():
    other = fact("d1", "Alpha", "Zeta", "ended", "The order for plant Y was cancelled last year.", "2025-05-01")
    result = evaluate_labels(LABELS, [RIGHT[0], other], repeats=0)["events"]["per_status"]["ended"]
    assert (result["right"], result["found"], result["wanted"]) == (0, 1, 1)
    # Two sentences about one event are one event; another scope is another event.
    twice = {**RIGHT[1], "evidence": "Alpha stopped on 1 March 2026."}
    part = {**RIGHT[1], "evidence": "Seats ended too.", "judged_scope": "part"}
    counted = [evaluate_labels(LABELS, [*RIGHT, extra], repeats=0)["events"]["per_status"]["ended"]["found"]
               for extra in (twice, part)]
    assert counted == [1, 2]


def test_scope_product_and_change_have_their_own_score():
    labels = copy.deepcopy(LABELS)
    labels["documents"][1]["relations"][0]["events"][0].update(
        product="brake discs", change="paused", evidence=["Beta supplies Zeta.", "The brake discs of Beta fit."])
    found = [{**RIGHT[1], "judged_scope": "part"}, {**RIGHT[2], "supplied_item": "discs", "change": None}]
    result = evaluate_labels(labels, found, repeats=0)
    assert result["scope"] == {"labelled": 1, "recall": 0, "called_whole_by_mistake": 0}
    # "Discs" is less than the text says, as "steel" is not "stainless steel".
    assert (result["product"]["right"], result["product"]["too_general"], result["product"]["found"]) == (0, 1, 1)
    assert (result["change"]["wanted"], result["change"]["right"]) == (1, 0)
    found[1].update(supplied_item="the front brake discs", change="paused")
    result = evaluate_labels(labels, found, repeats=0)
    assert result["product"]["f1"] == result["change"]["f1"] == 1
    # Sentences about one event may word the product differently.
    labels["documents"][1]["relations"][0]["events"][0].update(product=["brake discs", "seats"])
    with pytest.raises(ValueError, match="in none of the sentences"):
        load_labels(labels)
    labels["documents"][1]["relations"][0]["events"][0]["evidence"].append("Zeta fits seats by Beta.")
    found[1].update(supplied_item="seats")
    assert evaluate_labels(labels, found, repeats=0)["product"]["right"] == 1
    # Without a product in the label an answer is neither right nor wrong.
    del labels["documents"][1]["relations"][0]["events"][0]["product"]
    product = evaluate_labels(labels, found, repeats=0)["product"]
    assert (product["found"], product["found_but_not_labelled"]) == (0, 1)
    labels["documents"][1]["relations"][0]["events"][0]["product"] = "brake discs"
    # A product of a relation that was not found is a missed product.
    assert evaluate_labels(labels, found[:1], repeats=0)["product"]["recall"] == 0


def test_a_year_is_not_compared_by_the_day():
    found = [fact("d1", "Alpha", "Zeta", "started", "Alpha has supplied Zeta since 2019.", "2019-06-03")]
    dates = evaluate_labels(LABELS, found, repeats=0)["conditional"]
    assert (dates["date_agrees_if_compared"], dates["date_same_if_compared"]) == (1, 0)
    assert (dates["exact_days_compared"], dates["mean_days_off"]) == (0, None)


def test_silence_is_reported_next_to_accuracy():
    edges = [{"relation": "suppliesTo", "subject_name": "Alpha", "object_name": "Zeta", "supply_state": "uncertain"},
             {"relation": "suppliesTo", "subject_name": "Beta", "object_name": "Zeta", "supply_state": "ended"}]
    states = evaluate_labels(LABELS, RIGHT, edges, repeats=0)["states"]
    assert (states["accuracy"], states["coverage"], states["accuracy_when_decided"]) == (0, 0.5, 0)
    assert (states["false_ending_rate"], states["ending_recall"], states["ending_precision"]) == (1, 0, 0)


@pytest.mark.parametrize("change, message", [
    (lambda x: x["documents"][1].update(doc_id="d1"), "used twice"),
    (lambda x: x["documents"][1].update(event_group="g1", split="tune"), "both splits"),
    (lambda x: x["documents"][1]["relations"][0].update(supplier="q"), "unknown entity"),
    (lambda x: x["documents"][1]["relations"][0].update(state="gone"), "unknown state"),
    (lambda x: x["documents"][1]["relations"][0]["events"][0].update(date="soon"), "unreadable date"),
    (lambda x: x["documents"][1].update(text="Other text."), "evidence not in the text"),
    (lambda x: x["entities"]["b"].update(aliases=["alpha"]), "belongs to"),
    (lambda x: x["documents"].clear(), "no documents"),
])
def test_a_mistake_in_the_labels_is_an_error(change, message):
    labels = copy.deepcopy(LABELS)
    change(labels)
    with pytest.raises(ValueError, match=message):
        load_labels(labels)


def test_the_command_picks_the_right_scorer(tmp_path, monkeypatch, capsys):
    from schain import __main__ as cli

    paths = {"extracted_facts": tmp_path / "facts.parquet", "edge_support": tmp_path / "edges.parquet"}
    pd.DataFrame(RIGHT).to_parquet(paths["extracted_facts"])
    monkeypatch.setattr(cli, "storage_path", lambda config, name: paths[name])
    (tmp_path / "labels.json").write_text(json.dumps(LABELS), encoding="utf-8")
    assert cli.main(["evaluate", "--gold", str(tmp_path / "labels.json"), "--split", "test"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["evaluation"] == "labelled_documents" and "states" not in printed


def test_a_month_a_local_name_and_a_doubt():
    labels = copy.deepcopy(LABELS)
    labels["documents"][1]["names"] = {"Alpha": "e"}
    relation = labels["documents"][1]["relations"][0]
    relation.update(supplier="e")
    relation["events"][0]["date"] = "2026-03"
    found = [fact("d2", "Alpha", "Zeta", "active", "Beta supplies Zeta.", "2026-04-02")]
    result = evaluate_labels(labels, found, repeats=0)
    assert result["relations"]["right"] == 1 and result["dates"]["recall"] == 0
    found[0].update(event_start="2026-03-01", event_end="2026-03-31")
    assert evaluate_labels(labels, found, repeats=0)["conditional"]["date_same_if_compared"] == 1

    relation["doubt"] = True
    relations = evaluate_labels(labels, found, repeats=0)["relations"]
    assert (relations["found"], relations["wanted"]) == (0, 1)
    assert (relations["doubtful_left_out"], relations["doubtful_found"]) == (1, 1)


def test_the_split_is_fixed():
    """Fixed on 2026-12-25, before any model was compared. Moving a text now would spoil the test part."""
    rows = json.loads((Path(__file__).parents[1] / "examples/labels/labels.json").read_text(encoding="utf-8"))["documents"]
    split = "\n".join(sorted(f"{row['label']} {row['split']}" for row in rows))
    assert hashlib.sha256(split.encode()).hexdigest()[:16] == "9efec3091b0a7f5f"


def test_the_provisional_labels_are_well_formed():
    labels = load_labels(Path(__file__).parents[1] / "examples" / "labels" / "labels.json")
    assert labels["status"] == "provisional" and len(labels["documents"]) == 60
    assert not any("text" in document for document in labels["documents"])
