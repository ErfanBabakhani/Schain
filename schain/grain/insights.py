"""What the weekly grain graphs show: concentration, exposure and change, with the news beside it.

News and numbers of the same week stand next to each other. No sentence says that one
caused the other: the data cannot show that.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from ..analysis import charts
from ..analysis.flows import pair_concentration, removal_curve, single_losses, summary
from ..checkpoint import atomic_write_json
from .events import events_of_week
from .tables import NOT_A_PLACE, seasons, similarity, week_graph


def _change(now: float, before: Optional[float]) -> Optional[float]:
    return now / before - 1 if before else None


def weekly(flows: pd.DataFrame, weeks: list[str]) -> list[dict[str, Any]]:
    rows, before, previous = [], None, None
    for week in weeks:
        part = flows[flows["week"] == week]
        total = summary(part)
        places = summary(part[~part["origin"].isin(NOT_A_PLACE)])
        rows.append({
            "week": week, "tons": total["weight"], "change": _change(total["weight"], before),
            "hhi": total["hhi"], "hhi_without_interior": places["hhi"],
            "pair_hhi_weighted": total["pair_hhi_weighted"],
            "largest_origin": total["largest_origin"], "largest_share": total["largest_share"],
            "links": len(part.groupby(["origin", "destination", "product"])),
            "links_shared_with_last_week": similarity(flows, week, previous)})
        before, previous = total["weight"], week
    return rows


def largest_changes(
    flows: pd.DataFrame, by: str, events: list[dict[str, Any]], years: dict[str, list[str]],
    top: int = 8,
) -> list[dict[str, Any]]:
    """The largest weekly changes in tonnes, with the same week of the earlier years and
    the news that names the region, grain or country: public by then, or a week later."""
    *earlier, year = years
    weeks = years[year]
    table = flows.pivot_table(index="week", columns=by, values="weight", aggfunc="sum", fill_value=0)
    rows = []
    for position in range(1, len(weeks)):
        week, last = weeks[position], weeks[position - 1]
        for name in table.columns:
            now, before = float(table.at[week, name]), float(table.at[last, name])
            usual = [float(table.at[years[old][position], name]) for old in earlier
                     if position < len(years[old])]
            if now == before:
                continue
            rows.append({
                "week": week, by: name, "tons": now, "tons_before": before,
                "difference": now - before, "change": _change(now, before),
                "same_week_in_earlier_years": sum(usual) / len(usual) if usual else None,
                "news": list(dict.fromkeys(
                    event["title"] for event in events_of_week(events, week, last)
                    if name in event["affected"] and event["status"] in ("new", "in_effect"))),
                # Not known in that week's graph; USDA often explains a change afterwards.
                "news_a_week_later": list(dict.fromkeys(
                    event["title"] for event in events
                    if name in event["affected"] and event.get("timing") != "forecast"
                    and 0 < (date.fromisoformat(event["published"])
                             - date.fromisoformat(week)).days <= 7))})
    return sorted(rows, key=lambda row: (-abs(row["difference"]), row["week"], row[by]))[:top]


def report(
    flows: pd.DataFrame, events: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    events = events or []
    years = seasons(flows)
    year = max(years)
    now = flows[flows["week"].isin(years[year])]
    pairs = pair_concentration(now)
    alone = pairs[pairs["origins"] == 1]
    return {
        "season": year, "weeks": years[year],
        "seasons": {name: {"weeks": len(weeks), **summary(flows[flows["week"].isin(weeks)]),
                           "hhi_without_interior": summary(flows[
                               flows["week"].isin(weeks) & ~flows["origin"].isin(NOT_A_PLACE)])["hhi"]}
                    for name, weeks in years.items()},
        "weekly": {name: weekly(flows, weeks) for name, weeks in years.items()},
        "region_failure": single_losses(now, NOT_A_PLACE).to_dict("records"),
        "removal_curve": removal_curve(now, NOT_A_PLACE).to_dict("records"),
        "pairs_with_one_origin": alone.head(15).drop(columns=["hhi", "effective_origins"]).to_dict("records"),
        "changes_by_region": largest_changes(flows, "origin", events, years),
        "changes_by_destination": largest_changes(flows, "destination", events, years),
        "changes_by_grain": largest_changes(flows, "product", events, years),
        "news": _news(events, years[year]),
    }


def _news(events: list[dict[str, Any]], weeks: list[str]) -> dict[str, Any]:
    """How many events could enter the graphs, and which older ones still matter in the last week."""
    known = [event for event in events if event["published"] <= weeks[-1]]
    used = [event for event in known if event.get("timing") != "forecast"]
    lasting = [event for event in events_of_week(events, weeks[-1], weeks[-2] if weeks[1:] else None)
               if event["status"] != "new"]
    return {
        "events": len(events), "in_the_graphs": len(used), "forecasts": len(known) - len(used),
        "after_the_last_week": len(events) - len(known),
        "items_in_the_graphs": len({(event["published"], event["title"]) for event in used}),
        # One item often tells the same thing in several sentences.
        "older_events": list({
            (event["title"], event["event_type"], event.get("start"), event.get("end")): {
                key: event.get(key) for key in (
                    "title", "event_type", "affected", "published", "start", "end", "status")}
            for event in reversed(lasting)}.values())[::-1]}


def _percent(value: Optional[float], sign: bool = False) -> str:
    return "-" if value is None else f"{value:+.1%}" if sign else f"{value:.1%}"


def _kt(value: Optional[float]) -> str:
    return "-" if value is None else f"{value / 1000:,.0f}"


def _table(head: list[str], rows: list[list[Any]]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
                      *("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)])


def render(result: dict[str, Any]) -> str:
    """The report as Markdown; tonnages are in thousand metric tons (kt)."""
    year = result["season"]
    first, second = (result["region_failure"] + [None, None])[:2]
    small = max((row for row in result["region_failure"][1:]),
                key=lambda row: (row["pairs_without_any_origin"], -row["lost_share"]), default=None)
    findings = []
    if first:
        findings.append(
            f"{first['origin']} carries {_percent(first['lost_share'])} of all inspected tonnes. "
            f"Without it, {first['pairs_without_any_origin']} of {first['pairs']} destination-grain "
            "pairs have no observed route left.")
    if small and second and small["pairs_without_any_origin"]:
        findings.append(
            f"Size and dependence differ: {small['origin']} carries only "
            f"{_percent(small['lost_share'])} of the tonnes, but {small['pairs_without_any_origin']} "
            "pairs use no other region.")
    season = result["seasons"][year]
    findings.append(
        f"{season['pairs_with_one_origin']} of {season['pairs']} pairs were served by one region only, "
        f"with {_percent(season['weight_share_with_one_origin'])} of the tonnes. The HHI is "
        f"{season['hhi']:.3f} over all flows and {season['pair_hhi_weighted']:.3f} for the typical "
        "tonne's own destination and grain.")
    parts = [
        f"# U.S. grain exports, {len(result['weeks'])} weeks of {year}",
        f"Weeks ending {result['weeks'][0]} to {result['weeks'][-1]}. Source: USDA grain inspections "
        "and Grain Transportation Report news.",
        "\n".join(f"- {line}" for line in findings), "## The same weeks in each year",
        _table(["year", "kt", "HHI", "HHI without INTERIOR", "HHI per pair", "pairs", "with one region",
                "largest region", "share"],
               [[name, _kt(row["weight"]), f"{row['hhi']:.3f}", f"{row['hhi_without_interior']:.3f}",
                 f"{row['pair_hhi_weighted']:.3f}", row["pairs"], row["pairs_with_one_origin"],
                 row["largest_origin"], _percent(row["largest_share"])]
                for name, row in result["seasons"].items()]),
        f"## Week by week, {year}",
        _table(["week", "kt", "change", "HHI", "largest region", "share", "links", "shared with last week"],
               [[row["week"], _kt(row["tons"]), _percent(row["change"], True), f"{row['hhi']:.3f}",
                 row["largest_origin"], _percent(row["largest_share"]), row["links"],
                 _percent(row["links_shared_with_last_week"])] for row in result["weekly"][year]]),
        "## If one region fails",
        _table(["region", "tonnes lost", "pairs left with no route", "pairs still served",
                "of the loss, replaced if the pair's other regions ship 25% more"],
               [[row["origin"], _percent(row["lost_share"]), row["pairs_without_any_origin"],
                 _percent(row["pair_coverage"]), _percent(row["replaceable"])]
                for row in result["region_failure"]]),
        "## Largest destinations that used one region only",
        _table(["destination", "grain", "kt", "region"],
               [[row["destination"], row["product"], _kt(row["weight"]), row["largest_origin"]]
                for row in result["pairs_with_one_origin"]]),
    ]
    for key, title in (("origin", "region"), ("destination", "destination"), ("product", "grain")):
        rows = result[{"origin": "changes_by_region", "destination": "changes_by_destination",
                       "product": "changes_by_grain"}[key]]
        parts += [f"## Largest weekly changes by {title}", _table(
            ["week", title, "kt before", "kt", "change", "same week, earlier years",
             "news that names it, public by then", "news a week later"],
            [[row["week"], row[key], _kt(row["tons_before"]), _kt(row["tons"]),
              _percent(row["change"], True), _kt(row["same_week_in_earlier_years"]),
              "; ".join(row["news"]) or "-", "; ".join(row["news_a_week_later"]) or "-"]
             for row in rows])]
    news = result["news"]
    if news["events"]:
        parts += ["## News in the graphs", (
            f"{news['in_the_graphs']} events from {news['items_in_the_graphs']} news items. Not in the "
            f"graphs: {news['forecasts']} forecasts, estimates or proposals, and "
            f"{news['after_the_last_week']} events published after the last week. Older events that "
            "still matter in the last week:"),
            _table(["event", "type", "names", "since", "until", "in the last week"],
                   [[row["title"], row["event_type"], ", ".join(row["affected"]) or "-",
                     row["start"] or row["published"], row["end"] or "no end given",
                     {"planned": "starts later", "perhaps_over": "perhaps over, a recovery was reported"}.get(
                         row["status"], "lasts")]
                    for row in news["older_events"]])]
    parts += ["## Limits", """\
- The table shows inspected exports, not what a country consumes or buys elsewhere.
- A region that already ships to a country may lack the capacity to replace another one.
- INTERIOR is cargo inspected inland. It is not one place, so it never "fails".
- A missing link means no shipment in that week, not the end of a trade relation.
- News and changes stand side by side. That does not show that one caused the other.
- An event without a stated end is shown for 90 days at most. It may have ended earlier."""]
    return "\n\n".join(parts) + "\n"


def write(
    flows: pd.DataFrame, folder: Path, events: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """All weekly graphs of the latest season, the report and its charts."""
    found = (events or {}).get("events") or []
    result = report(flows, found)
    folder.mkdir(parents=True, exist_ok=True)
    previous = None
    for week in result["weeks"]:
        atomic_write_json(folder / "graphs" / f"{week}.json",
                          week_graph(flows, week, events_of_week(found, week, previous)))
        previous = week
    if events is not None:
        atomic_write_json(folder / "events.json", events)
    atomic_write_json(folder / "insights.json", json.loads(json.dumps(result, default=float)))
    (folder / "insights.md").write_text(render(result), encoding="utf-8")
    weeks = range(1, 1 + max(len(rows) for rows in result["weekly"].values()))
    charts.lines(
        {name: (list(weeks)[:len(rows)], [row["hhi"] for row in rows])
         for name, rows in list(result["weekly"].items())[-4:]},
        folder / "concentration", title="Concentration of U.S. grain exports over regions",
        x_label=f"week of the season (1 = week ending {result['weeks'][0]} in {result['season']})",
        y_label="HHI")
    table = result["region_failure"]
    charts.bars([row["origin"] for row in table], [row["lost_share"] for row in table],
                folder / "region_tonnes", title="Tonnes lost if one region fails",
                x_label=f"share of inspected tonnes, {result['season']}", percent=True)
    charts.bars([row["origin"] for row in table], [row["pairs_without_any_origin"] for row in table],
                folder / "region_pairs", title="Destination-grain pairs left with no observed route",
                x_label=f"pairs, of {table[0]['pairs'] if table else 0}")
    return result
