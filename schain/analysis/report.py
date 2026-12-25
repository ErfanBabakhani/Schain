"""The resilience report of one exported graph: JSON, tables, charts and a readable page."""
from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path
from typing import Any, Optional

from ..checkpoint import atomic_write_json
from . import charts
from .disruption import ranking_stability, region_losses, removal_curves
from .metrics import SCENARIOS, structure, supply_graph

LIMITS = """\
- The graph holds the relations that sources report. A missing route may exist and be unknown.
- A broken path does not mean that production stops. Stock and contracts are not in the graph.
- Ended and planned relations are left out. "uncertain" and "contested" ones count only in the
  scenarios that name them, so their effect can be seen.
- Density and mean degree grow with the number of texts that were read. They describe coverage,
  not resilience."""


def _regions(bundle: dict[str, Any]) -> dict[str, set[str]]:
    names = {node["id"]: node.get("name") or node["id"] for node in bundle.get("nodes") or []}
    regions: dict[str, set[str]] = {}
    for edge in bundle.get("edges") or []:
        if edge.get("relation") == "locatedIn":
            regions.setdefault(names.get(edge["target"], edge["target"]), set()).add(edge["source"])
    return regions


def _as_of(bundle: dict[str, Any], as_of: Optional[date]) -> date:
    metadata = bundle.get("metadata") or {}
    stated = metadata.get("as_of") or metadata.get("generated_at")
    return as_of or (date.fromisoformat(str(stated)[:10]) if stated else date.today())


def analyze(
    bundle: dict[str, Any], *, as_of: Optional[date] = None, recent_days: int = 365,
    repeats: int = 200, seed: int = 0,
) -> dict[str, Any]:
    """Structure in every scenario; disruption and stability on the main one.

    If the sources disagree about some relations, the disruption is also given with them, apart.
    """
    day = _as_of(bundle, as_of)
    graphs = {name: supply_graph(bundle, name, as_of=day, recent_days=recent_days)
              for name in SCENARIOS}
    main = graphs["main"]
    disputed = graphs["with_contested"]
    described = {name: structure(graph) for name, graph in graphs.items()}
    return {
        "as_of": day.isoformat(), "recent_days": recent_days, "random_seed": seed,
        "scenarios": {name: {**result["summary"], "coverage": result["coverage"]}
                      for name, result in described.items()},
        "companies": described["main"]["companies"],
        "cut_relations": described["main"]["cut_relations"],
        "removal": removal_curves(main, repeats=repeats, seed=seed),
        "regions": region_losses(main, _regions(bundle)),
        "with_contested": {
            "removal": removal_curves(disputed, repeats=repeats, seed=seed),
            "regions": region_losses(disputed, _regions(bundle)),
        } if disputed.number_of_edges() > main.number_of_edges() else None,
        "ranking_stability": ranking_stability(main, repeats=max(10, repeats // 4), seed=seed),
    }


def _number(value: Any) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def _table(rows: list[dict[str, Any]], columns: dict[str, str]) -> str:
    lines = ["| " + " | ".join(columns.values()) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(_number(row.get(key)).replace("|", "/") for key in columns) + " |"
              for row in rows]
    return "\n".join(lines)


def render(result: dict[str, Any], top: int = 10) -> str:
    """The report as Markdown. Every number is taken from ``result``."""
    main = result["scenarios"]["main"]
    critical = [row for row in result["companies"] if row["cuts_off"] and not row["seed"]][:top]
    parts = [
        "# Resilience of the supply graph", f"State on {result['as_of']}.",
        f"{main['suppliers_with_a_path']} of {main['companies'] - main['seeds']} companies have a "
        f"known supply path to a seed. {main['companies_that_cut_others_off']} of them are the only "
        "known link for at least one other supplier.",
        "## Scenarios",
        _table([{"name": name, **row} for name, row in result["scenarios"].items()], {
            "name": "scenario", "companies": "companies", "relations": "relations",
            "suppliers_with_a_path": "suppliers with a path", "mean_path_length": "mean path",
            "max_path_length": "longest path", "largest_component": "largest connected part",
            "companies_that_cut_others_off": "critical companies",
            "centralization": "centralization",
            "centralization_without_seeds": "without seeds"}),
        "## Companies whose failure cuts others off",
        _table(critical, {"name": "company", "tier": "tier", "cuts_off": "suppliers cut off",
                          "betweenness": "betweenness", "suppliers": "suppliers",
                          "customers": "customers"}) if critical else
        "None: every supplier has a second known route or supplies a seed directly.",
        "## Relations whose loss cuts suppliers off",
        "They should be checked first, those with an old confirmation before the others.",
        _table(result["cut_relations"][:top], {
            "supplier": "supplier", "customer": "customer", "cuts_off": "suppliers cut off",
            "state": "state", "last_confirmed": "last confirmed"}),
        "## Failure of a growing share of the suppliers",
        '"reachable" is the share of the original suppliers that still has a path; a failed '
        'supplier counts as lost. "cut off" is the share of the suppliers that did not fail '
        "but lost every path.",
        _table([row for row in result["removal"] if round(row["removed_share"] * 100) % 10 == 0], {
            "strategy": "failure", "removed_share": "removed", "reachable": "reachable",
            "low": "5%", "high": "95%", "cut_off": "cut off",
            "largest_component": "largest connected part"}),
    ]
    if result["regions"]:
        parts += ["## Failure of a whole region", _table(result["regions"][:top], {
            "region": "region", "companies": "companies", "reachable": "reachable",
            "cut_off": "cut off"})]
    if other := result["with_contested"]:
        rows = {(row["strategy"], row["removed_share"]): row for row in other["removal"]}
        parts += [
            "## The same failures if contested relations count as well",
            "The numbers above leave out relations about which the sources disagree. Both readings "
            "are given, because neither is certain.",
            _table([{**row, "other": rows[row["strategy"], row["removed_share"]]["reachable"],
                     "other_cut_off": rows[row["strategy"], row["removed_share"]]["cut_off"]}
                    for row in result["removal"] if round(row["removed_share"] * 100) % 10 == 0
                    and (row["strategy"], row["removed_share"]) in rows], {
                "strategy": "failure", "removed_share": "removed", "reachable": "reachable, without them",
                "other": "reachable, with them", "cut_off": "cut off, without them",
                "other_cut_off": "cut off, with them"})]
    if result["ranking_stability"]:
        parts += [
            "## Would errors in the graph change the ranking?",
            "Share of the first places that stays when relations are missing or false.",
            _table(result["ranking_stability"], {
                "measure": "ranking", "error": "error", "share": "relations changed",
                "places": "places", "kept": "kept", "low": "5%"})]
    return "\n\n".join([*parts, "## Limits", LIMITS]) + "\n"


def write_report(bundle: dict[str, Any], folder: Path, **options: Any) -> dict[str, Any]:
    result = analyze(bundle, **options)
    folder.mkdir(parents=True, exist_ok=True)
    atomic_write_json(folder / "resilience.json", result)
    (folder / "resilience.md").write_text(render(result), encoding="utf-8")
    if result["companies"]:
        with (folder / "companies.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(result["companies"][0]))
            writer.writeheader()
            writer.writerows(result["companies"])
    if result["scenarios"]["main"]["suppliers_with_a_path"]:
        labels = {"random": "random", "degree": "most connected first", "betweenness": "highest betweenness first"}
        curves = {
            label: [{"removed_share": 0.0, "reachable": 1.0, "low": 1.0, "high": 1.0}]
            + [row for row in result["removal"] if row["strategy"] == name]
            for name, label in labels.items()}
        charts.lines(
            {label: ([row["removed_share"] for row in rows], [row["reachable"] for row in rows])
             for label, rows in curves.items()},
            folder / "removal", title="Suppliers that still reach a seed company",
            x_label="suppliers that failed", y_label="suppliers with a path",
            percent_x=True, percent_y=True,
            band=("random", [row["low"] for row in curves["random"]],
                  [row["high"] for row in curves["random"]]))
    return result


def _percent(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.1%}"


def render_flows(result: dict[str, Any], top: int = 10) -> str:
    whole = result["summary"]
    parts = [
        "# Resilience of a supply table",
        f"{whole['origins']} suppliers, {whole['pairs']} customer-product pairs. "
        f"{whole['pairs_with_one_origin']} pairs have one supplier, with "
        f"{_percent(whole['weight_share_with_one_origin'])} of the volume. The HHI over all "
        f"suppliers is {_number(whole['hhi'])}; for a typical unit's own customer and product "
        f"it is {_number(whole['pair_hhi_weighted'])}."]
    for name, rows in result["failures"].items():
        parts += [f"## If one {name} fails", _table(
            [{**row, "lost_share": _percent(row["lost_share"]),
              "replaceable": _percent(row["replaceable"]),
              "pair_coverage": _percent(row["pair_coverage"])} for row in rows[:top]],
            {"name": name, "lost_share": "volume lost",
             "replaceable": "of it, replaced if the customer's other suppliers deliver 25% more",
             "pairs_without_any_origin": "pairs left with nothing", "pair_coverage": "pairs still served"})]
    if case := result.get("scenario"):
        parts += [
            "## Scenario: " + ", ".join(
                f"{column.removeprefix('group:').replace('origin', 'supplier')} {name}"
                for column, names in case["failing"].items() for name in names) + " fail together",
            f"{_percent(case['lost_share'])} of the volume is lost. {case['pairs_without_any_origin']} "
            f"of {case['pairs']} customer-product pairs are left with nothing.",
            _table([{key: _percent(value) for key, value in row.items()} for row in case["replacement"]], {
                "more": "the others deliver more", "by_present_origins": "replaced by the customer's own other suppliers",
                "by_any_origin": "replaced by any supplier of the product"}),
            _table([{**row, "lost_share": _percent(row["lost_share"])} for row in case["pairs_hit"][:top]], {
                "destination": "customer", "product": "product", "lost": "lost volume",
                "lost_share": "of its volume"})]
    return "\n\n".join([*parts, "## Limits", """\
- The table is one layer: it does not show who supplies the suppliers.
- "Replaced" assumes that every other supplier can deliver that much more. The table states no
  spare capacity, and contracts, price and time are ignored.
- Without quantities in the table, every row counts the same."""]) + "\n"


def _failing(values: list[str], groups: list[str]) -> dict[str, list[str]]:
    """``["port=A", "supplier=B"]`` as columns of the flow table with the names that fail."""
    columns = {"supplier": "origin", **{group.removeprefix("group:"): group for group in groups}}
    failing: dict[str, list[str]] = {}
    for value in values:
        kind, found, name = value.partition("=")
        if not found or kind not in columns:
            raise ValueError(f"--fail {value!r}: write one of {', '.join(columns)}, then = and the name")
        failing.setdefault(columns[kind], []).append(name)
    return failing


def run_table(path: Path, folder: Path, fail: Optional[list[str]] = None) -> int:
    """The report of a weighted table with one layer. It stays on this machine."""
    from ..tabular import flows as read_flows
    from .flows import pair_concentration, removal_curve, scenario, single_losses, summary

    table, groups = read_flows(path)
    failures = {}
    for column in ("origin", *groups):
        name = "supplier" if column == "origin" else column.removeprefix("group:")
        failures[name] = single_losses(table, column=column).rename(columns={column: "name"}).to_dict("records")
    result = {"summary": summary(table), "failures": failures,
              "pairs": pair_concentration(table).to_dict("records"),
              "removal_curve": removal_curve(table).to_dict("records")}
    if fail:
        result["scenario"] = scenario(table, _failing(fail, groups))
    folder.mkdir(parents=True, exist_ok=True)
    atomic_write_json(folder / "flows.json", json.loads(json.dumps(result, default=float)))
    (folder / "flows.md").write_text(render_flows(result), encoding="utf-8")
    curve = result["removal_curve"]
    charts.lines(
        {"volume": ([row["removed"] for row in curve], [row["remaining_share"] for row in curve]),
         "customer-product pairs": ([row["removed"] for row in curve],
                                    [row["pair_coverage"] for row in curve])},
        folder / "removal", title="What is left as the largest suppliers fail",
        x_label="suppliers that failed, largest first", y_label="share left", percent_y=True)
    print(json.dumps({"report": str(folder / "flows.md")}, indent=2))
    return 0


def run(input_path: Path, folder: Path, **options: Any) -> int:
    bundle = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(bundle, dict) or not isinstance(bundle.get("edges"), list):
        raise ValueError(f"{input_path} is not an exported SChain graph")
    result = write_report(bundle, folder, **options)
    print(json.dumps({"report": str(folder / "resilience.md"),
                      "main": result["scenarios"]["main"]}, indent=2))
    return 0
