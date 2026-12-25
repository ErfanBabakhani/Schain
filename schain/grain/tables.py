"""USDA grain tables: download, checks, and one graph per week.

The inspections table says how much of which grain left which export region for which
country in a week. That a pair is missing in a week means that nothing was shipped then,
not that a relation ended, so these edges never go through the state rules for suppliers.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd

SERVICE = "https://agtransport.usda.gov/resource"
INSPECTIONS, NEWS = "sruw-w49i", "yqrm-f7hp"
# Rail, truck and container cargo inspected inland: a way out, not one place that can fail.
NOT_A_PLACE = ("INTERIOR",)
COLUMNS = ["week", "origin", "product", "destination", "carrier", "weight"]
_NAMES = {
    "week_ending": "week", "date": "week", "port": "origin", "grain": "product",
    "carrier_type": "carrier", "type_carrier_text": "carrier", "metric_tons": "weight", "mt": "weight"}


def _query(dataset: str, **parameters: str) -> list[dict[str, Any]]:
    import httpx

    limit = 50_000
    response = httpx.get(
        f"{SERVICE}/{dataset}.json", timeout=60,
        params={**{f"${key}": value for key, value in parameters.items()}, "$limit": str(limit)})
    response.raise_for_status()
    rows = response.json()
    if len(rows) >= limit:
        raise ValueError("the answer was cut off; ask for fewer weeks")
    return rows


def _between(column: str, first: str, last: str) -> str:
    return f"{column} between '{first}T00:00:00' and '{last}T00:00:00'"


def download(seasons: Iterable[tuple[str, str]], folder: Path) -> tuple[Path, Path]:
    """Fetch the weekly tables and the news of each period (first and last week ending)."""
    folder.mkdir(parents=True, exist_ok=True)
    keys = "date,port,grain,destination,type_carrier_text"
    table: list[dict[str, Any]] = []
    news: list[dict[str, Any]] = []
    for first, last in seasons:
        table += _query(INSPECTIONS, select=f"{keys},sum(mt) as mt", group=keys, order=keys,
                        where=_between("date", first, last))
        news += _query(NEWS, order="gtr_publish_date,news_date",
                       where=_between("gtr_publish_date", first, last))
    flows = checked(pd.DataFrame(table))
    paths = folder / "grain_weekly.csv", folder / "grain_news.json"
    flows.to_csv(paths[0], index=False, lineterminator="\n")
    paths[1].write_text(json.dumps(news, indent=1, ensure_ascii=False), encoding="utf-8")
    return paths


def checked(table: pd.DataFrame) -> pd.DataFrame:
    """The table with SChain's column names, one row per flow; bad rows are an error."""
    table = table.rename(columns=_NAMES)
    missing = set(COLUMNS) - set(table.columns)
    if missing:
        raise ValueError(f"grain table without column(s): {', '.join(sorted(missing))}")
    table = table[COLUMNS].copy()
    table["week"] = pd.to_datetime(table["week"], errors="coerce").dt.strftime("%Y-%m-%d")
    table["weight"] = pd.to_numeric(table["weight"], errors="coerce")
    for column in ("origin", "product", "destination", "carrier"):
        table[column] = table[column].astype("string").str.strip()
    bad = table.isna().any(axis=1) | (table["weight"] < 0) | (table[COLUMNS[1:5]] == "").any(axis=1)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} grain row(s) without a week, a name or a usable weight, "
                         f"first at row {int(bad.idxmax()) + 2}")
    return (table[table["weight"] > 0].groupby(COLUMNS[:5], as_index=False)["weight"].sum())


def load(path: Path) -> pd.DataFrame:
    return checked(pd.read_csv(path, dtype=str))


def seasons(flows: pd.DataFrame) -> dict[str, list[str]]:
    """The weeks of each year, oldest year first."""
    years: dict[str, list[str]] = {}
    for week in sorted(flows["week"].unique()):
        years.setdefault(week[:4], []).append(week)
    return years


def _node(kind: str, name: str, **more: Any) -> dict[str, Any]:
    return {"id": f"{kind}:{name}", "type": kind, "name": name, **more}


def week_graph(
    flows: pd.DataFrame, week: str, events: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    """The graph of one week: regions, countries, the flows between them, and the news.

    Every grain is an edge of its own. An event is linked to the regions, grains and
    countries that its text names, with the sentence as evidence.
    """
    rows = flows[flows["week"] == week]
    nodes = {node["id"]: node for node in (
        *(_node("ExportRegion", name, one_place=name not in NOT_A_PLACE)
          for name in rows["origin"].unique()),
        *(_node("Country", name) for name in rows["destination"].unique()),
        *(_node("Grain", name) for name in rows["product"].unique()))}
    edges = [
        {"source": f"ExportRegion:{origin}", "target": f"Country:{destination}",
         "relation": "exportsTo", "grain": product, "tons": float(group["weight"].sum()),
         "carriers": {carrier: float(tons) for carrier, tons in
                      group.groupby("carrier")["weight"].sum().items()},
         "source_document": INSPECTIONS}
        for (origin, destination, product), group in rows.groupby(["origin", "destination", "product"])]
    kinds = {name: kind for kind, column in (
        ("Country", "destination"), ("Grain", "product"), ("ExportRegion", "origin"))
        for name in flows[column].unique()}
    for event in events:
        key = f"Event:{event['id']}"
        nodes[key] = {"id": key, "type": "Event", "name": event["title"], **{
            field: event.get(field) for field in (
                "event_type", "direction", "timing", "status", "published", "start", "end",
                "numbers")}}
        for name in event.get("affected") or []:
            if name in kinds:
                target = f"{kinds[name]}:{name}"
                nodes.setdefault(target, _node(kinds[name], name, shipped_this_week=False))
                edges.append({"source": key, "target": target, "relation": "affects",
                              "evidence": event["evidence"], "source_document": NEWS})
    return {"week": week, "nodes": sorted(nodes.values(), key=lambda node: node["id"]), "edges": edges}


def similarity(flows: pd.DataFrame, week: str, other: Optional[str]) -> Optional[float]:
    """Share of region-country-grain links that two weeks have in common."""
    if other is None:
        return None
    one, two = (
        set(flows.loc[flows["week"] == day, ["origin", "destination", "product"]]
            .itertuples(index=False, name=None)) for day in (week, other))
    return len(one & two) / len(one | two) if one | two else None
