"""Supply relations from Excel and CSV files, read by code instead of a model.

A small file next to the table, ``<table>.columns.yaml``, says which column plays which
role. Columns are never guessed: a wrong guess would turn suppliers into customers.

    sheet: Orders                  # Excel only; default: the first sheet
    header_row: 1
    supplier: Supplier             # required
    customer: Customer             # required; or customer_name: "ACME" for one fixed customer
    product: Item                  # the rest is optional
    quantity: Tons
    unit: t
    date: Order date
    date_format: "%d.%m.%Y"
    groups: {port: Loading port}   # for failure scenarios in the analysis
    complete: true                 # weekly lists: a pair that is gone becomes uncertain

A column can be looked up in another sheet of the same workbook:

    supplier: {column: SupplierID, sheet: Suppliers, key: ID, value: Name}
"""
from __future__ import annotations

import logging
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd
import yaml

from .kg.temporal import parse_event_date

logger = logging.getLogger(__name__)

TABLE_SUFFIXES = (".xlsx", ".csv")
ROLES = ("supplier", "customer", "product", "quantity", "date")
_KEYS = {*ROLES, "sheet", "header_row", "customer_name", "unit", "date_format", "groups", "complete"}
_NUMBER = re.compile(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?")


def is_table(path: Path) -> bool:
    return path.suffix.lower() in TABLE_SUFFIXES


def mapping_path(path: Path) -> Path:
    return path.with_name(path.name + ".columns.yaml")


def _sheet(path: Path, sheet: Optional[str], header_row: int = 1) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        if sheet:
            raise ValueError(f"{path.name}: a CSV file has no sheets")
        frame = pd.read_csv(path, header=header_row - 1, dtype=str, keep_default_na=False,
                            encoding="utf-8-sig", skip_blank_lines=False)
    else:
        try:
            frame = pd.read_excel(path, sheet_name=sheet or 0, header=header_row - 1, dtype=object,
                                  engine="openpyxl")
        except ImportError as error:
            raise ValueError('reading Excel needs openpyxl: pip install "schain[tables]"') from error
    frame.columns = [_text(column) for column in frame.columns]
    return frame


def describe(path: Path) -> dict[str, list[str]]:
    """Sheet names and column names, without any cell of the data."""
    if path.suffix.lower() == ".csv":
        return {path.name: list(_sheet(path, None).columns)}
    try:
        sheets = pd.read_excel(path, sheet_name=None, nrows=0, engine="openpyxl")
    except ImportError as error:
        raise ValueError('reading Excel needs openpyxl: pip install "schain[tables]"') from error
    return {str(name): [_text(column) for column in frame.columns] for name, frame in sheets.items()}


def load_mapping(path: Path) -> dict[str, Any]:
    source = mapping_path(path)
    if not source.exists():
        raise ValueError(f"{path.name} needs {source.name}, which says what its columns mean "
                         "(see schain/tabular.py)")
    mapping = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    if not isinstance(mapping, dict):
        raise ValueError(f"{source.name} must hold 'role: column' lines")
    if unknown := set(mapping) - _KEYS:
        raise ValueError(f"{source.name}: unknown key(s) {', '.join(sorted(map(str, unknown)))}")
    if not mapping.get("supplier") or bool(mapping.get("customer")) == bool(mapping.get("customer_name")):
        raise ValueError(f"{source.name} needs 'supplier' and either 'customer' or 'customer_name'")
    return mapping


def _text(value: Any) -> str:
    """A cell as text; empty for a blank one. 7.0 from Excel is the code 7."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, datetime):
        value = value.date() if value.time() == datetime.min.time() else value
    return " ".join(str(value).split())


def _column(frame: pd.DataFrame, path: Path, wanted: Any, role: str) -> pd.Series:
    link = wanted if isinstance(wanted, dict) else {"column": wanted}
    name = _text(link.get("column"))
    if list(frame.columns).count(name) != 1:
        raise ValueError(f"{path.name}: column {name!r} for '{role}' was found "
                         f"{list(frame.columns).count(name)} times; columns: {', '.join(frame.columns)}")
    if "sheet" not in link:
        return frame[name]
    other = _sheet(path, link["sheet"], int(link.get("header_row", 1)))
    keys, values = (_column(other, path, link.get(part), role) for part in ("key", "value"))
    table: dict[str, Any] = {}
    for key, value in zip(keys.map(_text), values):
        if key and table.setdefault(key, value) != value:
            raise ValueError(f"{path.name}: {link['sheet']} gives {key!r} two different values")
    return frame[name].map(lambda cell: table.get(_text(cell)))


def _number(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return None if pd.isna(value) else float(value)
    text = _text(value)
    # "1.234,5" could be two different numbers, so it is not read at all.
    return float(text.replace(",", "")) if _NUMBER.fullmatch(text) else None


def _day(value: Any, layout: Optional[str]) -> Optional[str]:
    if isinstance(value, (datetime, date)) and not pd.isna(value):
        return value.strftime("%Y-%m-%d")
    text = _text(value)
    if layout and text:
        try:
            return datetime.strptime(text, layout).date().isoformat()
        except ValueError:
            return None
    period = parse_event_date(text) if text else None
    return period[0].isoformat() if period and period[0] == period[1] else None


def read_table(path: Path) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """The rows with SChain's column names, the mapping, and what could not be read.

    ``row`` is the row number a person sees in the file and ``line`` its cells as text.
    """
    path = Path(path)
    mapping = load_mapping(path)
    first = int(mapping.get("header_row", 1))
    frame = _sheet(path, mapping.get("sheet"), first)
    rows = pd.DataFrame({"row": range(first + 1, first + 1 + len(frame))}, index=frame.index)
    for role in ROLES:
        if mapping.get(role):
            rows[role] = _column(frame, path, mapping[role], role)
        else:
            rows[role] = mapping.get("customer_name") if role == "customer" else None
    groups = mapping.get("groups") or {}
    for name, column in groups.items():
        rows[f"group:{name}"] = _column(frame, path, column, name).map(_text)
    used = [role for role in ROLES if mapping.get(role)]
    where = f"{path.name}, {mapping['sheet']}" if mapping.get("sheet") else path.name
    rows["line"] = [
        f"{where}, row {row['row']}: " + "; ".join(
            f"{role} = {_text(row[role])}" for role in used if _text(row[role]))
        for row in rows.to_dict("records")]
    blank = rows[used].map(_text).eq("").all(axis=1)
    rows = rows[~blank].copy()
    for role in ("supplier", "customer", "product"):
        rows[role] = rows[role].map(_text)
    stated = {role: rows[role].map(_text).ne("") for role in ("quantity", "date")}
    rows["quantity"] = rows["quantity"].map(_number).astype("float64")
    rows["date"] = rows["date"].map(lambda value: _day(value, mapping.get("date_format"))).astype(object)
    problems = {
        "rows": len(rows),
        "rows_without_supplier_or_customer": [
            int(row) for row in rows.loc[(rows["supplier"] == "") | (rows["customer"] == ""), "row"]],
        "rows_with_unread_quantity": [
            int(row) for row in rows.loc[stated["quantity"] & rows["quantity"].isna(), "row"]],
        "rows_with_unread_date": [int(row) for row in rows.loc[stated["date"] & rows["date"].isna(), "row"]],
    }
    for name, found in problems.items():
        if name != "rows" and found:
            logger.warning("%s: %d %s, first %s", path.name, len(found), name.replace("_", " "), found[:5])
    return rows[(rows["supplier"] != "") & (rows["customer"] != "")].reset_index(drop=True), mapping, problems


def flows(path: Path) -> tuple[pd.DataFrame, list[str]]:
    """The table for ``schain.analysis.flows``, and the names of its groups.

    Without quantities every row weighs one, which then counts orders or relations.
    """
    rows, mapping, problems = read_table(path)
    if mapping.get("quantity"):
        if problems["rows_with_unread_quantity"] or rows["quantity"].isna().any():
            raise ValueError(f"{Path(path).name}: some rows have no usable quantity, see the messages above")
    else:
        rows["quantity"] = 1.0
    groups = [f"group:{name}" for name in mapping.get("groups") or {}]
    table = rows.rename(columns={"supplier": "origin", "customer": "destination", "quantity": "weight"})
    table["product"] = table["product"].replace("", "not stated")
    return table[["origin", "destination", "product", "weight", *groups]], groups


UNREAD_ROWS = "Rows without a supplier or a customer: "


def table_document(
    path: Path, rows: pd.DataFrame, default_date: Optional[str], unread: Iterable[int] = (),
) -> dict[str, Any]:
    """The table as a document, one line per row, so that a quote can be looked up.

    ``unread`` rows are part of the text, because the same names without such a gap say more:
    then the list is complete.
    """
    from .documents import make_document

    text = "\n".join(rows["line"]) or f"{path.name} is complete and names no supplier."
    if gaps := ", ".join(map(str, unread)):
        text += f"\n{UNREAD_ROWS}{gaps}"
    return make_document(text, title=path.stem, source_path=str(path),
                         published_at=max(rows["date"].dropna(), default=None) or default_date)


def table_facts(
    rows: pd.DataFrame, document: dict[str, Any], resolution: dict[str, dict[str, Any]],
    unit: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One fact per supplier, customer and product; its evidence is the latest row.

    ``resolution`` maps a name as written to its canonical entity.
    """
    from .kg.entity_types import is_country_or_region
    from .kg.facts import document_provenance, fact_id
    from .kg.validate import is_generic_company_phrase

    accepted, rejected = [], []
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = rows.assign(_day=rows["date"].fillna(""))
    rows["_supplier"], rows["_customer"] = (
        rows[role].map(lambda name: resolution[name]["canonical_id"]) for role in ("supplier", "customer"))
    for (supplier, customer, product), group in rows.groupby(
            ["_supplier", "_customer", "product"], sort=True):
        last = group.sort_values(["_day", "row"]).iloc[-1]
        amount = group["quantity"].sum() if group["quantity"].notna().all() else None
        fact = {
            **document_provenance(document), "doc_id": document["doc_id"], "chunk_index": -1,
            "fact_id": fact_id(document["doc_id"], supplier, "suppliesTo", customer,
                               evidence=last["line"], chunk_index=-1),
            "subject_id": supplier, "subject_type": "Company", "subject_mention": last["supplier"],
            "subject_name": resolution[last["supplier"]]["canonical_name"],
            "relation": "suppliesTo",
            "object_id": customer, "object_type": "Company", "object_mention": last["customer"],
            "object_name": resolution[last["customer"]]["canonical_name"],
            "evidence": last["line"], "model": "table", "extracted_at": now,
            "ontology_valid": True, "evidence_validated": True, "direction_explicit": True,
            "evidence_quote_grounded": True, "validation_status": "accepted",
            "expansion_relevant": customer == document.get("origin_entity"),
            # A row is a delivery or a contract, so the relation held on its day.
            "supply_status": "active", "published_at": last["date"] or document.get("published_at"),
            "supplied_item": product or None, "quantity": amount,
            "quantity_unit": unit if amount is not None else None, "table_rows": len(group),
        }
        reason = "same_company_on_both_sides" if supplier == customer else next((
            f"{role}_not_a_company" for role in ("supplier", "customer")
            if is_generic_company_phrase(last[role]) or is_country_or_region(last[role])), None)
        if reason:
            rejected.append({**fact, "validation_status": "rejected",
                             "rejection_stage": "table", "rejection_reason": reason})
        else:
            accepted.append(fact)
    return pd.DataFrame(accepted), pd.DataFrame(rejected)
