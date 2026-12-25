"""Weekly grain graphs: the USDA tables, the checks on news events, and the report."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from schain.grain import events, insights, tables
from tests.conftest import REPO_ROOT

EXAMPLES = REPO_ROOT / "examples/grain"
PLACES = {"MISSISSIPPI R.", "COLUMBIA R.", "PANAMA", "CHINA", "CORN", "SOYBEANS"}
ITEM = {
    "title": "Coast Guard Restricts Traffic", "news_date": "2026-11-18T00:00:00.000",
    "gtr_publish_date": "2026-11-19T00:00:00.000",
    "description": "On November 18, the Coast Guard restricted vessel traffic near New Orleans until "
                   "January 11. About 30 vessels wait. Ships still use the Panama Canal."}
SENTENCE = ("On November 18, the Coast Guard restricted vessel traffic near New Orleans until "
            "January 11.")


@pytest.fixture(scope="module")
def flows():
    return tables.load(EXAMPLES / "grain_weekly.csv")


def answer(**changes):
    return {"events": [{
        "event_type": "disruption", "affected": ["MISSISSIPPI R."], "other_affected": ["Coast Guard", "Baton Rouge"],
        "direction": "hurts", "timing": "in_effect", "start_date": "November 18",
        "end_date": "January 11", "numbers": ["30 vessels"], "evidence": SENTENCE, **changes}]}


def test_the_published_totals_and_concentration(flows):
    season = insights.report(flows)["seasons"]
    assert {year: round(row["weight"] / 1e6, 2) for year, row in season.items()} == {
        "2024": 27.52, "2025": 25.25, "2026": 23.33}
    assert season["2026"]["hhi"] == pytest.approx(0.297, abs=5e-4)
    assert season["2026"]["hhi_without_interior"] == pytest.approx(0.393, abs=5e-4)
    assert season["2026"]["pair_hhi_weighted"] == pytest.approx(0.589, abs=5e-4)


def test_the_drop_in_the_northwest_is_found(flows):
    result = insights.report(flows)
    week = {row["week"]: row for row in result["weekly"]["2026"]}["2026-11-26"]
    assert week["hhi"] == pytest.approx(0.448, abs=5e-4)
    drop = result["changes_by_region"][0]
    assert (drop["week"], drop["origin"]) == ("2026-11-26", "COLUMBIA R.") and drop["change"] < -0.6
    assert "INTERIOR" not in [row["origin"] for row in result["region_failure"]]


def test_a_week_graph_holds_that_week_only(flows):
    graph = tables.week_graph(flows, "2026-11-26")
    tons = sum(edge["tons"] for edge in graph["edges"])
    assert tons == pytest.approx(flows.loc[flows.week == "2026-11-26", "weight"].sum())
    ids = {node["id"] for node in graph["nodes"]}
    assert all(edge["source"] in ids and edge["target"] in ids for edge in graph["edges"])
    assert all(sum(edge["carriers"].values()) == pytest.approx(edge["tons"]) for edge in graph["edges"])


@pytest.mark.parametrize("change", [{"weight": "-5"}, {"weight": "x"}, {"destination": " "}, {"week": "soon"}])
def test_a_bad_row_is_an_error(change):
    row = {"week": "2026-10-29", "origin": "A", "product": "CORN", "destination": "B",
           "carrier": "SHIP", "weight": "5"}
    assert len(tables.checked(pd.DataFrame([row, row]))) == 1
    with pytest.raises(ValueError):
        tables.checked(pd.DataFrame([row, {**row, **change}]))


def test_an_event_keeps_only_what_the_text_supports():
    (event,), rejected = events.check(
        answer(affected=["MISSISSIPPI R.", "COLUMBIA R.", "PANAMA", "ATLANTIS"]), ITEM, PLACES)
    assert not rejected and event["affected"] == ["MISSISSIPPI R."]
    # The Panama Canal is not the country; Portland is never mentioned.
    assert event["links_dropped"] == ["ATLANTIS", "COLUMBIA R.", "PANAMA"]
    assert event["other_affected"] == ["Coast Guard"]
    assert event["numbers"] == []       # it stands in another sentence
    assert (event["start"], event["end"], event["timing"]) == ("2026-11-18", "2027-01-11", "in_effect")


@pytest.mark.parametrize("change, reason", [
    ({"evidence": "The river is closed to all traffic."}, "evidence_not_in_text"),
    ({"evidence": ""}, "evidence_not_in_text"), ({"event_type": "war"}, "unknown_event_type")])
def test_an_event_without_support_is_rejected(change, reason):
    accepted, rejected = events.check(answer(**change), ITEM, PLACES)
    assert not accepted and rejected[0]["reason"] == reason
    assert events.check({"events": "none"}, ITEM, PLACES) == events.check([], ITEM, PLACES) == ([], [])


def test_a_start_after_publication_is_only_announced():
    item = {**ITEM, "description": ITEM["description"].replace("November 18", "December 1")}
    changed = answer(start_date="December 1", evidence=SENTENCE.replace("November 18", "December 1"))
    assert events.check(changed, item, PLACES)[0][0]["timing"] == "announced"
    assert events.check(answer(start_date="May 2030"), ITEM, PLACES)[0][0]["start"] is None


@pytest.mark.parametrize("named, text, regions", [
    ({"affected": ["PNW"]}, "Pacific Northwest (PNW) terminals", ["COLUMBIA R.", "PUGET SOUND"]),
    ({"affected": ["EAST GULF"], "other_affected": ["Port of Houston"]},
     "the Port of Houston, TX, in the U.S. Gulf region", ["N. TEXAS"]),
    ({"affected": ["S. TEXAS"]}, "In Freeport on the Texas Gulf", ["S. TEXAS"]),
    ({"affected": ["N. TEXAS"]}, "an elevator in Dalhart, TX, in north-west Texas", []),
    ({"affected": [], "other_affected": ["Louisiana"]}, "truck parking in Louisiana", [])])
def test_a_port_counts_for_its_official_region(named, text, regions):
    item = {**ITEM, "title": "News", "description": f"Traffic was restricted at {text}."}
    reply = answer(**{"affected": [], "other_affected": [], **named, "evidence": item["description"]})
    (event,), _ = events.check(reply, item, set(events.MENTIONS))
    assert event["affected"] == regions


@pytest.mark.parametrize("start, end, timing, expected", [
    ("January", "August", "announced", ("2027-01-01", "2027-08-31")),
    ("March", "February", "in_effect", ("2026-03-01", "2027-02-28")),
    ("December 1", "", "in_effect", ("2026-12-01", None)),
    ("November 18", "August 2026", "in_effect", ("2026-11-18", None))])
def test_an_event_never_ends_before_it_starts(start, end, timing, expected):
    item = {**ITEM, "description": f"{ITEM['description']} It ran from {start} to {end}."}
    (event,), _ = events.check(answer(start_date=start, end_date=end, timing=timing), item, PLACES)
    assert (event["start"], event["end"]) == expected


def test_a_place_belongs_to_the_event_that_names_it():
    item = {**ITEM, "title": "Port grants", "description": (
        "Grants go to ten ports. In Freeport, a loader for rice will be replaced. It was built in 2001. "
        "Other grants improve the ports near New Orleans. Railroads moved oats from Canada in October.")}
    named = {"affected": ["S. TEXAS", "MISSISSIPPI R.", "CANADA"], "start_date": "", "end_date": ""}

    def read(evidence, **more):
        accepted, _ = events.check(answer(**{**named, "evidence": evidence, **more}), item,
                                   {*events.MENTIONS, "CANADA"})
        return (accepted[0]["affected"], accepted[0]["named_elsewhere"]) if accepted else ([], [])
    assert read("In Freeport, a loader for rice will be replaced.") == (["S. TEXAS"], ["MISSISSIPPI R."])
    assert read("It was built in 2001, for rice from Texas.") == ([], [])        # not in the text
    assert read("Other grants improve the ports near New Orleans.") == (["MISSISSIPPI R."], ["S. TEXAS"])
    # Canada sends the oats, and the tables know it only as a destination.
    assert "CANADA" not in read("Railroads moved oats from Canada in October.")[0]


@pytest.mark.parametrize("sentence, timing, expected", [
    ("A tight barge supply near New Orleans could raise freight rates.", "announced", "forecast"),
    ("At those rates, the fleet will shrink to 16,240 barges.", "in_effect", "forecast"),
    ("The agency has proposed a longer suspension of the fees.", "announced", "forecast"),
    ("China also announced that its fees would likewise be suspended.", "announced", "announced"),
    ("The agency has two projects scheduled in May near New Orleans.", "announced", "announced"),
    ("On November 18, traffic was restricted, which could last for weeks.", "in_effect", "in_effect"),
    ("On November 18, the agency announced the suspension of its fees.", "announced", "in_effect"),
    ("On November 18, the railroad announced it will end its service.", "announced", "announced")])
def test_what_may_happen_is_a_forecast(sentence, timing, expected):
    start = "November 18" if "November 18" in sentence else ""
    (event,), _ = events.check(
        answer(evidence=sentence, timing=timing, start_date=start, end_date=""),
        {**ITEM, "description": sentence}, PLACES)
    assert event["timing"] == expected


def test_a_date_is_not_taken_from_another_event():
    first, second = "On November 18, the river was closed near New Orleans.", "A grain elevator opened in Ohio."
    reply = {"events": [answer(evidence=first, end_date="")["events"][0],
                        answer(evidence=second, event_type="capacity", end_date="")["events"][0]]}
    item = {**ITEM, "description": f"{first} {second}"}
    closed, opened = events.check(reply, item, PLACES)[0]
    assert (closed["start"], opened["start"]) == ("2026-11-18", None)


def test_a_date_is_not_a_figure():
    sentence = "Since September 7, 2026, about 30 vessels a day wait near New Orleans, up 5 percent from 2025."
    (event,), _ = events.check(
        answer(evidence=sentence, numbers=["September 7", "2025", "30 vessels", "5 percent"]),
        {**ITEM, "description": sentence}, PLACES)
    assert event["numbers"] == ["30 vessels", "5 percent"]


def test_a_figure_inside_another_figure_is_not_in_the_sentence():
    sentence = "Grain exports from New Orleans rose to 12,000 tons, up 2.5 percent, in 2026."
    (event,), _ = events.check(
        answer(evidence=sentence, numbers=["2,000", "12,000 tons", "12,000", "5 percent", "2.5 percent", "2,000 tons"]),
        {**ITEM, "description": sentence}, PLACES)
    assert event["numbers"] == ["12,000 tons", "12,000", "2.5 percent"]


def test_the_date_of_another_place_is_not_taken():
    """The model returned one event only, so nothing but the place shows whose date it is."""
    item = {**ITEM, "title": "Port news", "description": (
        "The Port of Houston is closed today. New grain capacity opened in Seattle in 2024.")}
    reply = answer(affected=[], other_affected=["Port of Houston"], start_date="2024", end_date="",
                   evidence="The Port of Houston is closed today.")
    (event,), _ = events.check(reply, item, set(events.MENTIONS))
    assert event["affected"] == ["N. TEXAS"] and event["start"] is None


def test_a_grant_that_will_be_used_is_only_announced():
    sentence = "In New Orleans, a grant will be used to replace a loader."
    (event,), _ = events.check(answer(evidence=sentence, start_date="", end_date="", event_type="capacity"),
                               {**ITEM, "description": sentence}, PLACES)
    assert event["timing"] == "announced"


def test_a_lasting_event_stays_until_its_end_is_known():
    def event(kind, published, **more):
        return {"title": kind, "event_type": kind, "published": published, "timing": "in_effect",
                "affected": ["MISSISSIPPI R."], "start": None, "end": None, "evidence": "text", **more}

    def status(news, week, last):
        return [(row["title"], row["status"]) for row in events.events_of_week(news, week, last)]
    closed = event("disruption", "2026-11-05")
    assert status([closed], "2026-11-12", "2026-11-05") == [("disruption", "no_end_given")]
    assert status([closed], "2027-02-11", "2027-02-04") == []           # 90 days are over
    opened = event("recovery", "2026-11-19")
    assert status([closed, opened], "2026-11-12", "2026-11-05") == [("disruption", "no_end_given")]
    # Another terminal of the region may have reopened, so the first event is not simply dropped.
    assert status([closed, opened], "2026-11-19", "2026-11-12") == [
        ("disruption", "perhaps_over"), ("recovery", "new")]
    fee, price = (event("cost", "2026-11-05", evidence=text) for text in (
        "The port raised its fees.", "Diesel fell to $5."))
    assert status([fee, price, event("demand", "2026-11-05")], "2026-11-12", "2026-11-05") == [
        ("cost", "no_end_given")]
    later = event("cost", "2026-10-29", start="2026-11-10", timing="announced", evidence="new tariffs")
    assert [status([later], week, last) for week, last in (
        ("2026-11-05", "2026-10-29"), ("2026-11-12", "2026-11-05"))] == [
            [("cost", "planned")], [("cost", "no_end_given")]]
    works = event("capacity", "2026-10-29", start="2026-11-10", end="2026-11-20", timing="announced")
    assert [status([works], week, last) for week, last in (
        ("2026-11-05", "2026-10-29"), ("2026-11-12", "2026-11-05"), ("2026-11-26", "2026-11-19"))] == [
            [("capacity", "planned")], [("capacity", "in_effect")], []]
    guess = event("disruption", "2026-11-05", timing="forecast")
    assert status([guess], "2026-11-05", None) == []


def test_a_graph_never_knows_later_news():
    news = [{"title": day, "event_type": "demand", "published": day, "end": end} for day, end in (
        ("2026-11-05", None), ("2026-11-05", "2026-12-01"), ("2026-11-19", None), ("2026-11-26", None))]
    known = events.events_of_week(news, "2026-11-19", "2026-11-12")
    assert [(event["published"], event["end"]) for event in known] == [
        ("2026-11-05", "2026-12-01"), ("2026-11-19", None)]
    planned = {"title": "rates", "event_type": "cost", "published": "2026-11-05", "start": "2027-01-01", "end": "2027-08-31"}
    assert [bool(events.events_of_week([planned], week, last)) for week, last in (
        ("2026-11-05", None), ("2026-11-12", "2026-11-05"), ("2027-01-07", "2026-12-31"))] == [
        True, True, True]       # between the two it is a plan


class Reader:
    model_name = "test"

    def __init__(self, reply):
        self.reply, self.asked = reply, 0

    def invoke(self, prompt):
        self.asked += 1
        assert "{" + "places}" not in prompt and '{"events": []}' in prompt
        return SimpleNamespace(content=self.reply)


def test_the_whole_run_links_news_to_the_graphs(flows, tmp_path):
    good = Reader(json.dumps(answer()))
    found = events.read_news(good, [ITEM], PLACES, tmp_path / "answers")
    assert events.read_news(good, [ITEM], PLACES, tmp_path / "answers") == found and good.asked == 1
    broken = events.read_news(Reader('{"answer": 1}'), [ITEM], PLACES, tmp_path / "other")
    assert broken["failed"] and not list((tmp_path / "other").glob("*"))
    result = insights.write(flows, tmp_path / "out", found)
    graph = json.loads((tmp_path / "out/graphs/2026-11-19.json").read_text(encoding="utf-8"))
    link = next(edge for edge in graph["edges"] if edge["relation"] == "affects")
    assert link["target"] == "ExportRegion:MISSISSIPPI R." and link["evidence"] == SENTENCE
    earlier = json.loads((tmp_path / "out/graphs/2026-11-12.json").read_text(encoding="utf-8"))
    assert all(edge["relation"] != "affects" for edge in earlier["edges"])
    row = next(row for row in result["changes_by_region"]
               if row["origin"] == "MISSISSIPPI R." and row["week"] == "2026-11-12")
    assert row["news"] == [] and row["news_a_week_later"] == [ITEM["title"]]
    assert "Coast Guard Restricts Traffic" in (tmp_path / "out/insights.md").read_text(encoding="utf-8")
