"""The folder of one week: the graph, its metrics and what changed since the week before."""
from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any, Optional

from ..checkpoint import atomic_write_json
from ..graph_export import export_graph, json_safe
from ..kg.support import load_edge_support
from ..kg.temporal import text_of

logger = logging.getLogger(__name__)
FIELDS = ("supply_state", "state_reason", "start_date", "end_date", "last_confirmed",
          "needs_review", "change", "change_date", "document_count", "evidence_origin",
          "confirmation_is_old")
# A change of one of these is news; a new confirmation date alone is not.
WATCHED = ("supply_state", "end_date", "change")
RESILIENCE = ("companies", "relations", "suppliers_with_a_path", "companies_that_cut_others_off",
              "mean_path_length", "max_betweenness", "centralization")


def relation_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    """The supply relations known on the as-of day."""
    support = load_edge_support(config)
    if support.empty:
        return []
    rows = support[(support.relation == "suppliesTo")
                   & (support.state_reason != "no_visible_evidence")]
    return [json_safe(row) for row in rows.to_dict("records")]


def _compact(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {}
    for row in rows:
        products = json.loads(text_of(row.get("products")) or "[]")
        result[row["edge_key"]] = {
            "supplier": row["subject_name"], "customer": row["object_name"],
            **{field: row.get(field) for field in FIELDS},
            "products": {item["product"]: item["state"] for item in products}}
    return result


def previous_week(root: Path, day: date) -> Optional[Path]:
    """The last finished week before ``day``."""
    weeks = []
    for folder in root.iterdir() if root.exists() else []:
        try:
            when = date.fromisoformat(folder.name)
        except ValueError:
            continue
        if when < day and (folder / "relations.json").exists():
            weeks.append(folder)
    return max(weeks, key=lambda folder: folder.name, default=None)


def compare(before: dict[str, dict[str, Any]], now: dict[str, dict[str, Any]]) -> dict[str, Any]:
    def named(key: str, **more: Any) -> dict[str, Any]:
        row = now.get(key) or before[key]
        return {"supplier": row["supplier"], "customer": row["customer"], **more}

    changed, products = [], []
    for key in sorted(set(before) & set(now)):
        old, new = before[key], now[key]
        moved = {field: [old.get(field), new.get(field)] for field in WATCHED
                 if old.get(field) != new.get(field)}
        if moved:
            changed.append(named(key, reason=new["state_reason"], **moved))
        for product in sorted(set(old["products"]) | set(new["products"])):
            pair = [old["products"].get(product), new["products"].get(product)]
            if pair[0] != pair[1]:
                products.append(named(key, product=product, state=pair))
    return {
        "new_relations": [named(key, state=now[key]["supply_state"]) for key in sorted(set(now) - set(before))],
        # Only possible when a name was merged or a date was corrected.
        "relations_no_longer_shown": [named(key) for key in sorted(set(before) - set(now))],
        "changed_relations": changed,
        "changed_products": products,
        "old_confirmations": sorted(
            (named(key, last_confirmed=row.get("last_confirmed")) for key, row in now.items()
             if row.get("confirmation_is_old")), key=lambda row: text_of(row["last_confirmed"])),
        "confirmed_again": sum(
            text_of(now[key].get("last_confirmed")) > text_of(before[key].get("last_confirmed"))
            for key in set(before) & set(now)),
    }


def write_week(
    config: dict[str, Any], folder: Path, day: date, details: dict[str, Any],
) -> dict[str, Any]:
    folder.mkdir(parents=True, exist_ok=True)
    graph = export_graph(config, output=folder / "graph.json", mode="update")
    now = _compact(relation_rows(config))
    last = previous_week(folder.parent, day)
    before = json.loads((last / "relations.json").read_text(encoding="utf-8")) if last else {}
    changes = {"as_of": day.isoformat(), "compared_with": last.name if last else None,
               **compare(before, now), **details}
    changes["resilience"] = _resilience(graph, folder, day, last)
    atomic_write_json(folder / "changes.json", changes)
    (folder / "changes.md").write_text(render(changes), encoding="utf-8")
    # Written last: it marks the week as finished.
    atomic_write_json(folder / "relations.json", now)
    return changes


def _resilience(graph: Path, folder: Path, day: date, last: Optional[Path]) -> Optional[dict[str, Any]]:
    try:
        from ..analysis.report import write_report
    except ImportError as error:
        logger.warning('no resilience report: %s. Install it with pip install "schain[analysis]"', error)
        return None
    result = write_report(json.loads(graph.read_text(encoding="utf-8")), folder / "resilience", as_of=day)
    path = last / "resilience" / "resilience.json" if last else None
    earlier = json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else {}
    before, now = (report.get("scenarios", {}).get("main", {}) for report in (earlier, result))
    changes = {field: [before.get(field), now.get(field)] for field in RESILIENCE}
    if earlier:
        # A supplier whose only relation ended leaves the graph, and with it the numbers above.
        # So last week's suppliers are followed as a fixed group.
        then, still = (_with_a_path(report) for report in (earlier, result))
        changes["last_weeks_suppliers_with_a_path"] = [len(then), len(then & still)]
    return changes


def _with_a_path(report: dict[str, Any]) -> set[str]:
    return {row["id"] for row in report.get("companies") or [] if not row["seed"] and row["tier"] is not None}


def render(changes: dict[str, Any]) -> str:
    def pair(item: dict[str, Any]) -> str:
        return f"{item['supplier']} -> {item['customer']}"

    def step(values: list[Any]) -> str:
        return " -> ".join("none" if value is None else
                           f"{value:.3f}" if isinstance(value, float) else str(value) for value in values)

    lines = [f"# Week of {changes['as_of']}", ""]
    lines += [f"Compared with {changes['compared_with']}." if changes["compared_with"]
              else "The first week, so every relation is new.", ""]
    blocks = [
        ("Changed relations", [
            f"{pair(row)}: " + "; ".join(
                f"{name} {step(row[field])}" for field, name in
                (("supply_state", "state"), ("end_date", "end date"), ("change", "supply")) if field in row)
            + f" ({row['reason']})" for row in changes["changed_relations"]]),
        ("Changed products", [
            f"{pair(row)}, {row['product']}: {step(row['state'])}" for row in changes["changed_products"]]),
        ("New relations", [f"{pair(row)}: {row['state']}" for row in changes["new_relations"]]),
        ("No longer shown", [pair(row) for row in changes["relations_no_longer_shown"]]),
        ("Missing from a new version of a list", [
            f"{pair(row)} ({row['list']}): " + (
                "uncertain, the list is complete" if row["list_is_complete"]
                else "reported only, a missing name is not an ending")
            for row in changes.get("missing_from_lists", [])]),
        ("Pages that changed without a new sentence, so nothing was read", [
            f"{row['source']}: {len(row['sentences_removed'])} sentence(s) removed"
            + (", the order changed" if row["order_changed"] else "")
            for row in changes.get("pages_without_new_text", [])]),
        ("Running, but not confirmed for a long time (oldest first)", [
            f"{pair(row)}: {row['last_confirmed'] or 'no dated source'}"
            for row in changes.get("old_confirmations", [])[:20]]),
        ("Searched again", [
            f"{pair(row)}: {row['new_documents']} new document(s)" for row in changes.get("searched", [])]),
        ("Not searched, because only your documents name them", [
            pair(row) for row in changes.get("not_searched_private", [])]),
        ("Resilience, before -> now", [
            f"{name.replace('_', ' ')}: {step(values)}"
            for name, values in (changes.get("resilience") or {}).items() if values != [None, None]]),
    ]
    for title, items in blocks:
        if items:
            lines += [f"## {title}", "", *(f"- {item}" for item in items), ""]
    lines.append(f"{changes['confirmed_again']} relation(s) were confirmed again. "
                 "A week without news about a relation does not change it.")
    return "\n".join(lines) + "\n"
