"""Supply relations over time: dates, statuses and the state rules (DYNAMIC design)."""
import random
from datetime import date

import pandas as pd
import pytest

from schain.kg.facts import FACT_COLUMNS
from schain.kg.support import aggregate_edge_support, frontier_supplier_records
from schain.kg.temporal import (
    UNCERTAIN, as_of_date, clean_status, event_date_in_sentence, format_period, parse_event_date,
    publication_date, publication_date_in_text, settle_status, supply_state,
)

TODAY = date(2026, 12, 24)


def said(status, published=None, event=None, doc="d1", scope=None, extracted="2026-12-24", text=""):
    """One accepted fact, dated the way validation stores it."""
    period = parse_event_date(event, date.fromisoformat(published) if published else None)
    return {
        "doc_id": doc, "supply_status": status, "published_at": published,
        "event_start": period[0].isoformat() if period else None,
        "event_end": period[1].isoformat() if period else None,
        "judged_scope": scope, "extracted_at": extracted, "event_date": event, "evidence": text,
    }


def state_of(*rows, as_of=TODAY):
    return supply_state(rows, as_of)["supply_state"]


@pytest.mark.parametrize("text, published, expected", [
    ("2024", None, "2024"),
    ("March 2024", None, "2024-03"),
    ("March of 2024", None, "2024-03"),
    ("Sept. 2023", None, "2023-09"),
    ("31 March 2024", None, "2024-03-31"),
    ("March 31, 2024", None, "2024-03-31"),
    ("2024-03-31", None, "2024-03-31"),
    ("30/04/2026", None, "2026-04-30"),
    ("30.4.2026", None, "2026-04-30"),
    ("04/05/2026", None, "2026"),
    ("Q3 2025", None, "2025-07-01/2025-09-30"),
    ("the third quarter of 2025", None, "2025-07-01/2025-09-30"),
    ("second half of 2025", None, "2025-07-01/2025-12-31"),
    ("H1 2025", None, "2025-01-01/2025-06-30"),
    ("from 2010 to 2014", None, "2014"),
    ("between March 2010 and June 2014", None, "2014-06"),
    ("next month", "2026-12-10", "2027-01"),
    ("the end of next month", "2026-01-31", "2026-02"),
    ("last year", "2026-12-10", "2025"),
    ("this week", "2026-12-10", "2026-12-07/2026-12-13"),
    ("last March", "2026-02-10", "2025-03"),
    ("next spring", "2026-12-10", "2027-03-01/2027-05-31"),
])
def test_dates_are_read_as_the_period_they_can_mean(text, published, expected):
    anchor = date.fromisoformat(published) if published else None
    assert format_period(parse_event_date(text, anchor)) == expected


@pytest.mark.parametrize("text", [None, "", float("nan"), "soon", "next month", "31 February 2024",
                                  "model 3000", "in the coming years"])
def test_a_date_that_cannot_be_read_is_never_guessed(text):
    period = parse_event_date(text)
    # "31 February 2024" still names a year.
    assert period is None or (text == "31 February 2024" and period[0].year == 2024)


@pytest.mark.parametrize("value, retrieved, expected", [
    ("2026-03-04T10:00:00Z", None, "2026-03-04"),
    ("20260304T101500Z", None, "2026-03-04"),
    ("Wed, 04 Mar 2026 10:00:00 GMT", None, "2026-03-04"),
    ("March 4, 2026", None, "2026-03-04"),
    ("3 days ago", "2026-03-07T08:00:00+00:00", "2026-03-04"),
    ("an hour ago", "2026-03-04T08:00:00+00:00", "2026-03-04"),
    ("3 days ago", None, None),
    ("March 2026", None, None),
    ("yesterday-ish", None, None),
    (None, None, None),
])
def test_publication_date_formats_of_the_providers(value, retrieved, expected):
    assert publication_date(value, retrieved) == expected


@pytest.mark.parametrize("text, expected", [
    ("Published 4 March 2026\nCATL supplies BMW.", "2026-03-04"),
    ("Date: 2026-03-04\n\nCATL supplies BMW.", "2026-03-04"),
    ("Published the 30/04/2026\n- BMW Group has awarded Lhyfe a contract.", "2026-04-30"),
    ("Published 12 March 2016. LG Chem signed an agreement.", "2016-03-12"),
    ("MUNICH, March 4, 2026 - CATL supplies BMW.", "2026-03-04"),
    ("CATL supplied BMW until 4 March 2026.", None),
    ("CATL supplies BMW.", None),
])
def test_publication_date_of_a_file_comes_only_from_a_date_line(text, expected):
    assert publication_date_in_text(text) == expected


@pytest.mark.parametrize("extracted, judged, expected", [
    ("active", "active", "active"),
    ("started", "active", "active"),
    ("ended", "ended", "ended"),
    ("ended", "past_only", "past_only"),
    ("planned_start", "active", "planned_start"),
    ("planned_end", "planned_end", "planned_end"),
    ("planned_end", "ended", "planned_end"),
    # An ending seen by one model only never closes a relation.
    ("ended", "active", UNCERTAIN),
    ("active", "ended", UNCERTAIN),
    ("planned_end", "active", UNCERTAIN),
    ("active", "planned_end", UNCERTAIN),
    ("ended", "planned_start", UNCERTAIN),
    ("ended", None, UNCERTAIN),
    (None, "past_only", UNCERTAIN),
    ("planned_end", None, UNCERTAIN),
    # Older facts and supplier lists carry no status.
    (None, None, "active"),
    ("active", None, "active"),
    (None, "renewed", "renewed"),
])
def test_two_readings_of_one_sentence_are_combined(extracted, judged, expected):
    assert settle_status(extracted, judged) == expected


def test_only_the_closed_status_list_is_accepted():
    assert clean_status(" Ended ") == "ended"
    assert [clean_status(value) for value in ("terminated", "", None, float("nan"), 3)] == [None] * 5


def test_silence_never_ends_a_relation():
    result = supply_state([said("active", "2015-01-10")], TODAY)
    assert result["supply_state"] == "active"
    assert result["last_confirmed"] == "2015-01-10"


def test_an_undated_document_leaves_the_last_confirmation_unknown():
    result = supply_state([said("active")], TODAY)
    assert (result["supply_state"], result["last_confirmed"]) == ("active", None)


def test_old_news_found_today_does_not_revive_an_ended_relation():
    rows = [said("ended", "2024-06-20", "June 2024"), said("active", "2020-07-16", doc="d2")]
    assert state_of(*rows) == state_of(*reversed(rows)) == "ended"


def test_the_ending_date_is_kept_with_its_precision():
    result = supply_state([said("ended", "2016-05-01", "2015")], TODAY)
    assert (result["supply_state"], result["end_date"]) == ("ended", "2015")
    assert supply_state([said("ended", "2023-01-17")], TODAY)["end_date"] is None


def test_the_end_of_one_product_does_not_end_the_relation():
    assert state_of(said("ended", "2025-01-01", scope="part"),
                    said("active", "2024-01-01", doc="d2")) == "active"
    alone = supply_state([said("ended", "2025-01-01", scope="part")], TODAY)
    assert (alone["supply_state"], alone["state_reason"]) == ("uncertain", "only_part_ended")


def test_a_planned_end_is_active_until_then_and_uncertain_afterwards():
    plan = said("planned_end", "2026-12-10", "next month")
    assert state_of(plan) == "ending"
    assert state_of(plan, as_of=date(2027, 1, 31)) == "ending"
    after = supply_state([plan], date(2027, 2, 1))
    assert (after["supply_state"], after["needs_review"]) == ("uncertain", True)
    confirmed = said("active", "2027-02-10", doc="d2")
    assert state_of(plan, confirmed, as_of=date(2027, 3, 1)) == "active"
    ended = said("ended", "2027-02-10", doc="d2")
    assert state_of(plan, ended, as_of=date(2027, 3, 1)) == "ended"


def test_an_announced_end_without_a_date_becomes_uncertain_after_a_while():
    rows = [said("active", "2026-01-01"), said("planned_end", "2026-02-01", doc="d2")]
    states = {day: supply_state(rows, date.fromisoformat(day))["supply_state"]
              for day in ("2026-02-02", "2026-05-02", "2026-05-03")}
    assert states == {"2026-02-02": "ending", "2026-05-02": "ending", "2026-05-03": "uncertain"}
    assert supply_state(rows, date(2030, 1, 1), None)["supply_state"] == "ending"
    # Newer news of supply does not cancel the plan, but an extension does.
    assert supply_state([*rows, said("renewed", "2026-04-01", doc="d3")],
                        date(2026, 6, 1))["supply_state"] == "active"


def test_supply_that_resumes_later_is_not_running_yet():
    resumes = said("renewed", "2025-01-01", "January 2026", text="A will resume supplying B in January 2026.")
    extended = said("renewed", "2025-01-01", "January 2026", text="B extended the contract from January 2026.")
    assert supply_state([resumes], date(2025, 1, 10))["supply_state"] == "planned"
    # A contract can be extended before anything was delivered, so this alone proves no supply.
    alone = supply_state([extended], date(2025, 1, 10))
    assert (alone["supply_state"], alone["state_reason"], alone["needs_review"]) == (
        "uncertain", "renewed_from_a_later_day", True)
    before = said("active", "2024-06-01", doc="d0")
    assert supply_state([before, extended], date(2025, 1, 10))["supply_state"] == "active"
    # That the day has passed is no news of a delivery, as with a planned start.
    begun = supply_state([extended], date(2026, 3, 1))
    assert (begun["supply_state"], begun["state_reason"], begun["needs_review"]) == (
        "uncertain", "renewal_date_passed", True)
    assert state_of(extended, said("active", "2026-02-10", doc="d2"), as_of=date(2026, 3, 1)) == "active"


def test_a_due_end_of_unknown_scope_leaves_nothing_certain():
    before = said("active", "2024-01-01")
    plan = said("planned_end", "2025-01-01", "February 2025", doc="d2", scope="unknown")
    early = supply_state([before, plan], date(2025, 2, 10))
    assert (early["supply_state"], early["needs_review"]) == ("active", True)
    late = supply_state([before, plan], date(2025, 3, 1))
    assert (late["supply_state"], late["state_reason"]) == ("uncertain", "ending_scope_unknown")
    for news in (said("active", "2025-02-28", doc="d3"), said("active", "2025-03-01", doc="d3"),
                 said("renewed", "2025-01-20", doc="d3")):
        expected = "uncertain" if news["published_at"] == "2025-02-28" else "active"
        assert state_of(before, plan, news, as_of=date(2025, 3, 1)) == expected
    undated = said("planned_end", "2025-01-01", doc="d2", scope="unknown")
    assert [state_of(before, undated, as_of=day) for day in (date(2025, 3, 1), date(2025, 6, 1))] == [
        "active", "uncertain"]


def test_a_renewal_after_a_gap_does_not_fill_the_gap():
    rows = [said("active", "2025-12-01", doc="1"),
            said("planned_end", "2026-01-01", "February 2026", doc="2", scope="unknown"),
            said("renewed", "2026-01-15", "April 2026", doc="3")]
    assert [state_of(*rows, as_of=date(2026, *day)) for day in ((1, 20), (3, 1), (5, 1))] == [
        "active", "uncertain", "uncertain"]
    assert state_of(*rows, said("active", "2026-04-20", doc="4"), as_of=date(2026, 5, 1)) == "active"
    # Without a gap the renewal withdraws the plan.
    at_once = said("renewed", "2026-01-15", "March 2026", doc="3")
    assert state_of(*rows[:2], at_once, as_of=date(2026, 3, 10)) == "active"


def test_a_planned_end_of_one_product_leaves_the_relation_active():
    assert state_of(said("planned_end", "2026-12-10", "2027", scope="part")) == "active"


def test_an_announced_end_or_start_asks_for_review_once_it_is_due():
    def review(row, day):
        return supply_state([row], day)["needs_review"]

    for status in ("planned_end", "planned_start"):
        assert not review(said(status, "2026-12-10", "2028"), TODAY)
        assert review(said(status, "2026-12-10", "2028"), date(2028, 6, 1))
        assert review(said(status, "2026-12-10"), TODAY)


def test_a_renewal_is_not_the_start_of_the_relation():
    renewed = supply_state([said("renewed", "2026-12-10", "2026")], TODAY)
    assert (renewed["supply_state"], renewed["start_date"]) == ("active", None)
    assert supply_state([said("active", "2026-12-10", "2020")], TODAY)["start_date"] == "2020"


def test_a_renewal_cancels_an_earlier_planned_end():
    assert state_of(said("planned_end", "2026-01-10", "December 2027"),
                    said("renewed", "2026-06-10", doc="d2")) == "active"


def test_an_ending_announced_for_a_later_day_is_only_a_plan():
    assert state_of(said("ended", "2026-12-10", "March 2027")) == "ending"
    assert state_of(said("started", "2026-12-10", "2028")) == "planned"


def test_a_planned_start_is_not_current_supply():
    result = supply_state([said("planned_start", "2016-02-01")], TODAY)
    assert (result["supply_state"], result["last_confirmed"]) == ("planned", None)
    assert state_of(said("planned_start", "2016-02-01"),
                    said("started", "2017-02-01", doc="d2")) == "active"


def test_a_restart_or_renewal_after_the_ending_reopens_the_relation():
    ended = said("ended", "2020-01-10", "2019")
    assert state_of(ended, said("started", "2022-01-10", doc="d2")) == "active"
    assert state_of(ended, said("renewed", "2022-01-10", doc="d2")) == "active"
    assert state_of(ended, said("started", "2018-01-10", doc="d2")) == "ended"
    # One text may report both, and call the second one simply "active".
    assert state_of(said("ended", "2025-01-10", "2021"), said("active", "2025-01-10", "2024")) == "active"
    assert state_of(said("ended", None, "2021"), said("active", None, "2024")) == "active"
    assert state_of(said("ended", "2025-01-10", "2021"), said("active", "2025-01-10", "2015")) == "contested"
    restarted = supply_state([ended, said("started", "2022-01-10", "2021", doc="d2"),
                              said("started", "2011-01-10", "2010", doc="d3")], TODAY)
    assert (restarted["start_date"], restarted["end_date"]) == ("2021", None)


def test_sources_that_disagree_after_the_ending():
    ended = said("ended", "2024-01-10", "2023")
    one = supply_state([ended, said("active", "2024-06-01", doc="d2")], TODAY)
    assert (one["supply_state"], one["needs_review"]) == ("contested", True)
    # However many pages repeat "A supplies B", none of them says that supply started again.
    assert state_of(ended, said("active", "2024-06-01", doc="d2"),
                    said("active", "2025-06-01", doc="d3")) == "contested"
    assert state_of(ended, said("active", "2024-06-01", doc="d2"),
                    said("active", "2024-06-01", doc="d2")) == "contested"


def test_disagreeing_models_do_not_close_a_relation_but_ask_for_review():
    result = supply_state([said("active", "2024-01-10"),
                           said(UNCERTAIN, "2025-01-10", doc="d2")], TODAY)
    assert (result["supply_state"], result["needs_review"]) == ("active", True)
    older = supply_state([said("active", "2025-01-10"),
                          said(UNCERTAIN, "2024-01-10", doc="d2")], TODAY)
    assert older["needs_review"] is False
    assert state_of(said(UNCERTAIN, "2025-01-10")) == "uncertain"


def test_a_past_snapshot_does_not_see_later_news():
    rows = [said("active", "2020-07-16"), said("ended", "2024-06-20", "June 2024", doc="d2")]
    assert state_of(*rows, as_of=date(2022, 1, 1)) == "active"
    assert state_of(*rows, as_of=date(2025, 1, 1)) == "ended"
    assert state_of(*rows, as_of=date(2019, 1, 1)) == "uncertain"


def test_facts_from_older_runs_are_active():
    old = {"doc_id": "d1", "relation": "suppliesTo"}
    assert state_of(old) == "active"
    assert state_of({**old, "supply_status": float("nan"), "published_at": pd.NA}) == "active"


def test_as_of_is_read_from_the_configuration():
    assert as_of_date({"temporal": {"as_of": "2026-11-05"}}) == date(2026, 11, 5)
    assert as_of_date({"temporal": {"as_of": date(2026, 11, 5)}}) == date(2026, 11, 5)
    with pytest.raises(ValueError):
        as_of_date({"temporal": {"as_of": "last week"}})


# --- edge table ------------------------------------------------------------------------


def edge_support(*rows, temporal=None):
    base = dict.fromkeys(FACT_COLUMNS)
    base.update(
        subject_id="company:s", subject_type="Company", subject_name="Alpha",
        relation="suppliesTo", object_id="company:c", object_type="Company", object_name="Beta",
        ontology_valid=True, evidence_validated=True, expansion_relevant=True,
        direction_explicit=True, evidence_quote_grounded=True,
    )
    facts = pd.DataFrame([{**base, "fact_id": str(i), **row} for i, row in enumerate(rows)])
    return aggregate_edge_support(facts, config={"temporal": {"as_of": "2026-12-24", **(temporal or {})}})


@pytest.mark.parametrize("status, state, expands", [
    ("active", "active", True), ("planned_end", "ending", True), ("planned_start", "planned", True),
    ("ended", "ended", False), (UNCERTAIN, "uncertain", False),
])
def test_only_suppliers_that_may_still_supply_are_expanded(status, state, expands):
    support = edge_support(said(status, "2026-12-01"))
    row = support.iloc[0]
    assert (row.supply_state, row.frontier_eligible) == (state, expands)
    assert bool(frontier_supplier_records(support, {"company:c"}, ["suppliesTo"])) is expands
    assert row.frontier_rejection_reason == (None if expands else f"supply_{state}")


def test_expandable_states_are_configurable():
    support = edge_support(said("planned_start", "2026-12-01"), temporal={"expandable_states": ["active"]})
    assert not support.iloc[0].frontier_eligible


def test_other_relations_have_no_supply_state():
    support = edge_support({"relation": "owns"})
    assert support.iloc[0].supply_state is None


# --- a relation that ends and starts again -------------------------------------------

LIFE = [
    said("started", "2023-01-10", "2023-01-10", doc="1"),
    said("ended", "2024-06-10", "2024-06-10", doc="2"),
    said("planned_start", "2024-10-10", "January 2025", doc="3"),
    said("active", "2025-02-10", doc="4"),
    said("planned_end", "2025-04-10", "December 2025", doc="5"),
    said("ended", "2026-02-10", "2026-02-10", doc="6"),
]


@pytest.mark.parametrize("day, expected", [
    ("2023-02-01", "active"), ("2024-07-01", "ended"), ("2024-11-01", "planned"),
    ("2025-03-01", "active"), ("2025-05-01", "ending"), ("2026-01-15", "uncertain"),
    ("2026-03-01", "ended"),
])
def test_every_period_of_a_relation_follows_the_same_rules(day, expected):
    assert state_of(*LIFE, as_of=date.fromisoformat(day)) == expected


def test_a_plan_to_end_counts_after_a_restart_too():
    rows = [
        said("ended", "2023-01-10", "2023-01-05", doc="1"),
        said("started", "2024-01-10", "2024-01-05", doc="2"),
        said("planned_end", "2024-06-10", "December 2024", doc="3"),
    ]
    assert state_of(*rows, as_of=date(2024, 7, 1)) == "ending"
    assert state_of(*rows, as_of=date(2025, 7, 1)) == "uncertain"


def test_a_renewal_that_takes_effect_later_is_not_supply_yet():
    rows = [
        said("ended", "2023-06-10", "2023-06-01", doc="1"),
        said("renewed", "2024-02-01", "January 2026", doc="2"),
    ]
    assert state_of(*rows, as_of=date(2024, 6, 1)) == "planned"
    # Without an ending in between, supply that was seen before simply goes on.
    seen = said("active", "2023-01-01", doc="0")
    assert state_of(seen, rows[1], as_of=date(2024, 6, 1)) == "active"


def test_two_reports_of_the_same_day_that_disagree_are_contested():
    assert state_of(said("ended", "2024-05-01", "2024-05-01", doc="1"),
                    said("active", "2024-05-01", doc="2")) == "contested"


@pytest.mark.parametrize("extracted, judged, state, review", [
    ("past_only", "past_only", "uncertain", False),
    ("past_only", "ended", "uncertain", True),
    ("ended", "past_only", "uncertain", True),
    ("ended", "ended", "ended", False),
])
def test_only_an_ending_that_both_models_read_closes_a_relation(extracted, judged, state, review):
    fact = {**said(settle_status(extracted, judged), "2024-05-01", "2020"),
            "extracted_status": extracted, "judged_status": judged}
    result = supply_state([fact], TODAY)
    assert (result["supply_state"], result["needs_review"]) == (state, review)


def test_a_past_period_does_not_end_a_relation_that_is_reported():
    past = said("past_only", "2024-05-01", "2020", doc="1")
    assert state_of(said("active", "2023-05-01", doc="2"), past) == "active"
    undated = supply_state([said("active", "2023-05-01", doc="2"),
                            said("past_only", "2024-05-01", doc="1")], TODAY)
    assert (undated["supply_state"], undated["needs_review"]) == ("active", True)


def test_an_ending_of_unknown_scope_does_not_close_the_relation():
    ending = said("ended", "2024-05-01", "2024-04-01", doc="1", scope="unknown")
    with_supply = supply_state([said("active", "2023-05-01", doc="2"), ending], TODAY)
    # The last news is an ending, of all or of a part, and nothing was seen since.
    assert (with_supply["supply_state"], with_supply["needs_review"]) == ("uncertain", True)
    assert state_of(ending) == "uncertain"
    same_day = said("active", "2024-05-01", doc="1")
    assert state_of(said("active", "2023-05-01", doc="2"), ending, same_day) == "active"


def test_the_order_of_the_facts_never_changes_the_result():
    pick = random.Random(1)
    statuses = ["active", "started", "renewed", "planned_start", "planned_end",
                "ended", "past_only", "uncertain"]
    days = ["2023-01-01", "2023-06-01", "2024-01-01", "2024-06-01", "2025-01-01"]
    for _ in range(1500):
        rows = [
            said(pick.choice(statuses), pick.choice([*days, None]), pick.choice([*days, None, None]),
                 doc=str(pick.randint(1, 4)), scope=pick.choice(["relation", "part", "unknown"]))
            for _ in range(pick.randint(2, 5))
        ]
        expected = supply_state(rows, date(2025, 3, 1))
        for _ in range(4):
            pick.shuffle(rows)
            assert supply_state(rows, date(2025, 3, 1)) == expected, rows


def test_a_renewal_for_next_year_leaves_a_gap_after_the_announced_end():
    rows = [
        said("active", "2023-11-01", doc="1"),
        said("planned_end", "2024-01-10", "March 2024", doc="2"),
        said("renewed", "2024-02-10", "January 2025", doc="3"),
    ]
    states = [state_of(*rows, as_of=date(*day)) for day in (
        (2024, 2, 15), (2024, 6, 1), (2025, 6, 1))]
    assert states == ["ending", "uncertain", "uncertain"]
    assert state_of(*rows, said("active", "2025-02-01", doc="4"), as_of=date(2025, 6, 1)) == "active"
    assert supply_state(rows, date(2025, 6, 1))["needs_review"]
    # Announced only after the end had passed: still nothing for the time in between.
    late = [*rows[:2], said("renewed", "2024-04-10", "January 2025", doc="3")]
    assert state_of(*late, as_of=date(2024, 6, 1)) == "uncertain"
    for event in (None, "April 2024"):
        assert state_of(*rows[:2], said("renewed", "2024-02-10", event, doc="3"),
                        as_of=date(2024, 6, 1)) == "active"


@pytest.mark.parametrize("text, expected", [
    ("The contract was extended until the end of 2028.", "active"),
    ("The renewed contract starts in 2028.", "planned"),
])
def test_extended_until_a_day_is_not_effective_from_that_day(text, expected):
    renewed = said("renewed", "2024-05-01", "2028", doc="2", text=text)
    assert state_of(said("ended", "2023-05-01", "2023-05-01", doc="1"), renewed,
                    as_of=date(2024, 6, 1)) == expected


def test_one_text_can_report_the_end_and_the_next_start():
    end = said("ended", "2024-02-01", "1 February 2024")
    resumed = said("planned_start", "2024-02-01", "1 January 2025",
                   text="The companies agreed to resume supply on 1 January 2025.")
    assert state_of(end, resumed, as_of=date(2024, 6, 1)) == "planned"
    # The same dates also fit an order that was cancelled before it began.
    cancelled = said("planned_start", "2024-02-01", "1 January 2025",
                     text="A was selected in 2023 to supply B from 1 January 2025.")
    result = supply_state([end, cancelled], date(2024, 6, 1))
    assert (result["supply_state"], result["needs_review"]) == ("ended", True)


def test_an_agreement_without_a_date_does_not_show_that_supply_started():
    assert state_of(
        said("ended", "2024-02-10", "February 2024", doc="1"),
        said("planned_start", "2024-03-10", doc="2"),
        said("active", "2024-04-10", doc="3"), as_of=date(2024, 6, 1)) == "contested"


def test_supplied_since_an_earlier_year_still_disagrees_with_an_ending():
    """The date of an active claim says since when, not when the claim was true."""
    assert state_of(
        said("ended", "2022-02-10", "February 2022", doc="1"),
        said("active", "2024-05-10", "2019", doc="2", text="A has supplied B since 2019."),
    ) == "contested"


@pytest.mark.parametrize("scope", ["part", "unknown"])
def test_a_planned_end_that_may_be_partial_shows_supply_only_until_then(scope):
    row = said("planned_end", "2024-02-10", "December 2024", scope=scope)
    before = supply_state([row], date(2024, 6, 1))
    assert (before["supply_state"], before["needs_review"]) == ("active", scope == "unknown")
    assert state_of(row, as_of=date(2025, 6, 1)) == "uncertain"


# --- dates come from the sentence about the event --------------------------------------

@pytest.mark.parametrize("extracted, judged, expected", [
    ("20 June 2025", "20 June 2025", "20 June 2025"),
    # Another event's date, an invented day, and the same mistake made by both models.
    ("15 March 2024", "20 June 2025", "20 June 2025"),
    ("21 June 2025", None, None),
    ("15 March 2024", "15 March 2024", None),
    ("June 2025", "20 June 2025", "20 June 2025"),
    (None, None, None),
])
def test_a_date_counts_only_when_the_sentence_states_it(extracted, judged, expected):
    sentence = "The agreement ended on 20 June 2025."
    assert event_date_in_sentence((extracted, judged), sentence)[0] == expected


@pytest.mark.parametrize("text, sentence, expected", [
    ("March 2024", "A supplied B in March 2023.", None),
    ("May 2024", "A may supply B under the new contract.", None),
    ("May", "A may supply B under the new contract.", None),
    ("March 2024", "A will march on and supply B.", None),
    ("March 2024", "A supplied B in March.", "2024-03"),
    ("March 2025", "A will supply B from March.", "2025-03"),
    ("March 2023", "A supplied B in March.", None),
    ("15 March 2024", "A stopped supplying B on 15 March.", "2024-03-15"),
    ("March 15, 2024", "A stopped supplying B on March 15.", "2024-03-15"),
    ("2024", "A stopped supplying B on 15 March 2024.", "2024"),
    ("15 March 2024", "A stopped supplying B in March 2024.", None),
])
def test_a_date_is_never_more_or_other_than_the_sentence_says(text, sentence, expected):
    label, period = event_date_in_sentence((text, None), sentence, date(2024, 7, 1))
    assert (format_period(period), label is not None) == (expected, expected is not None)


def test_two_dates_of_one_sentence_are_not_chosen_between():
    sentence = "Supply began in March 2020 and ended in June 2025."
    assert event_date_in_sentence(("March 2020", "June 2025"), sentence) == (None, None)


def test_a_relative_date_needs_the_words_and_the_publication_day():
    published = date(2024, 5, 10)
    sentence = "Supply will end next month."
    assert event_date_in_sentence(("next month", None), sentence, published)[1] == (
        date(2024, 6, 1), date(2024, 6, 30))
    assert event_date_in_sentence(("last month", None), sentence, published) == (None, None)
