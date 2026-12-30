"""Read local supply tables using the column roles declared next to each file."""

import csv
import json
from itertools import islice
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd
import yaml
from neo4j_graphrag.components.types import Neo4jGraph, Neo4jNode, Neo4jRelationship

from .documents import make_document

TABLE_SUFFIXES = (".csv", ".xlsx")


def _mapping(path: Path) -> dict:
    source = path.with_name(path.name + ".columns.yaml")
    try:
        mapping = yaml.safe_load(source.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as error:
        raise ValueError(f"{path.name} requires {source.name} to identify the columns") from error
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {source.name}") from error
    if not isinstance(mapping, dict) or set(mapping) - {
        "supplier", "customer", "customer_name", "sheet", "header_row", "product", "quantity", "date"
    }:
        raise ValueError(f"{source.name}: invalid column mapping")
    if any(not isinstance(value, str) or not value.strip()
           for key, value in mapping.items() if key != "header_row"):
        raise ValueError(f"{source.name}: expected non-empty names")
    if "supplier" not in mapping or ("customer" in mapping) == ("customer_name" in mapping):
        raise ValueError(f"{source.name} requires supplier and exactly one of customer or customer_name")
    if "sheet" in mapping and path.suffix.lower() == ".csv":
        raise ValueError(f"{path.name}: CSV files have no sheets")
    first = mapping.get("header_row", 1)
    if type(first) is not int or first < 1:
        raise ValueError(f"{source.name}: header_row must be a positive integer")
    return mapping


def _rows(path: Path, mapping: dict):
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            try:
                yield from reader
            except csv.Error as error:
                raise ValueError(f"{path.name}: invalid CSV near line {reader.line_num}: {error}") from error
    else:
        try:
            frame = pd.read_excel(path, sheet_name=mapping.get("sheet", 0), header=None,
                                  dtype=object, keep_default_na=False, engine="openpyxl")
        except ImportError as error:
            raise ValueError("Excel input requires the optional schain[tables] dependency") from error
        except (BadZipFile, KeyError) as error:
            raise ValueError(f"{path.name} is not a readable Excel workbook") from error
        yield from frame.itertuples(index=False, name=None)


def _cell(value: object) -> str:
    return " ".join(str(value).split())


def read_table(path: Path) -> tuple[dict, Neo4jGraph]:
    """Keep row evidence and build candidates without sending the table to a model."""
    mapping = _mapping(path)
    first = mapping.get("header_row", 1)
    rows = iter(_rows(path, mapping))
    header_row = next(islice(rows, first - 1, None), None)
    if header_row is None:
        raise ValueError(f"{path.name}: missing header on row {first}")
    header = [_cell(value) for value in header_row]
    columns = {}
    for role in ("supplier", "customer", "product", "quantity", "date"):
        if role in mapping:
            name = _cell(mapping[role])
            if header.count(name) != 1:
                raise ValueError(f"{path.name}: expected exactly one column named {name!r}")
            columns[role] = header.index(name)
    if len(set(columns.values())) != len(columns):
        raise ValueError(f"{path.name}: each role requires a different column")

    nodes = {}
    relations = []
    lines = []
    for number, row in enumerate(rows, first + 1):
        if not any(_cell(value) for value in row):
            continue
        if len(row) != len(header):
            raise ValueError(f"{path.name}: wrong column count on row {number}")
        fields = {role: _cell(row[index]) for role, index in columns.items()}
        if "customer_name" in mapping:
            fields["customer"] = _cell(mapping["customer_name"])
        if not fields["supplier"] or not fields["customer"]:
            raise ValueError(f"{path.name}: missing supplier or customer on row {number}")
        line = f"{path.name}, row {number}: " + json.dumps(fields, ensure_ascii=False)
        lines.append(line)
        for name in (fields["supplier"], fields["customer"]):
            if name not in nodes:
                nodes[name] = Neo4jNode(id=f"table:{len(nodes)}", label="Company",
                                        properties={"name": name})
        relations.append(Neo4jRelationship(
            start_node_id=nodes[fields["supplier"]].id,
            end_node_id=nodes[fields["customer"]].id,
            type="suppliesTo", properties={"evidence": line},
        ))
    if not relations:
        raise ValueError(f"{path.name}: no supply rows")
    document = make_document("\n".join(lines), source_path=str(path))
    return document, Neo4jGraph(nodes=list(nodes.values()), relationships=relations)
