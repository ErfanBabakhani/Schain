"""Excel, CSV and Word input: rows become facts without a model."""
import json
import zipfile

import pandas as pd
import pytest
import yaml

from schain import state, tabular
from schain.__main__ import main
from schain.config import storage_path
from schain.documents import read_document_text
from schain.ingest import run_ingest

ROWS = [
    ["Supplier", "Customer", "Item", "Tons", "Date", "Port"],
    ["Alpha Metals", "Zeta Motors", "steel", "1,000", "2026-03-01", "North"],
    ["Alpha Metals Inc.", "Zeta Motors", "steel", "500", "2026-05-09", "North"],
    ["Alpha Metals", "Zeta Motors", "wire", "10", "2026-01-02", "South"],
    ["Beta Rubber", "Zeta Motors", "hoses", "90", "2026-02-02", "South"],
    ["", "", "", "", "", ""],
    ["Beta Rubber", "Yota Trucks", "steel", "400", "13.02.2026", "South"],
]
MAPPING = {"supplier": "Supplier", "customer": "Customer", "product": "Item", "quantity": "Tons",
           "unit": "t", "date": "Date", "groups": {"port": "Port"}}


def write(folder, rows=ROWS, mapping=MAPPING, name="orders.csv"):
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_text("\n".join(",".join(f'"{cell}"' for cell in row) for row in rows), encoding="utf-8")
    tabular.mapping_path(path).write_text(yaml.safe_dump(mapping), encoding="utf-8")
    return path


def test_rows_become_facts_without_a_model(tmp_path, ingest_config, ontology):
    write(tmp_path / "docs")
    connection = state.connect(storage_path(ingest_config, "state_db"))

    def ingest():
        return run_ingest(ingest_config, connection, None, ontology, input_path=tmp_path / "docs")

    first = ingest()
    assert (first["documents_failed"], first["accepted_facts"], first["llm_calls"]) == (0, 4, 0)
    facts = pd.read_parquet(storage_path(ingest_config, "extracted_facts"))
    steel = facts[(facts.supplied_item == "steel") & (facts.object_name == "Zeta Motors")].iloc[0]
    assert (steel.quantity, steel.quantity_unit, steel.table_rows, steel.published_at) == (
        1500, "t", 2, "2026-05-09")
    # The latest row is the evidence, with the number that the file shows.
    assert steel.evidence == ("orders.csv, row 3: supplier = Alpha Metals Inc.; customer = Zeta Motors; "
                              "product = steel; quantity = 500; date = 2026-05-09")
    edges = pd.read_parquet(storage_path(ingest_config, "edge_support"))
    alpha = edges[edges.subject_name.str.startswith("Alpha")]       # both spellings are one company
    assert list(alpha.supply_state) == ["active"] and list(alpha.last_confirmed) == ["2026-05-09"]
    assert set(edges.evidence_origin) == {"documents"}
    again = ingest()
    assert again["documents_skipped"] == 1 and again["accepted_facts"] == 0
    assert len(pd.read_parquet(storage_path(ingest_config, "extracted_facts"))) == 4
    connection.close()


def test_what_cannot_be_read_is_reported_with_its_row(tmp_path):
    rows = [*ROWS, ["Gamma", "", "bolts", "1.234,5", "04/05/2026", ""],
            ["Gamma", "Zeta Motors", "bolts", "many", "soon", ""]]
    table, _, problems = tabular.read_table(write(tmp_path / "t", rows))
    assert problems == {"rows": 7, "rows_without_supplier_or_customer": [8],
                        "rows_with_unread_quantity": [8, 9], "rows_with_unread_date": [8, 9]}
    assert len(table) == 6 and pd.isna(table.iloc[-1].quantity)
    with pytest.raises(ValueError, match="no usable quantity"):
        tabular.flows(tmp_path / "t" / "orders.csv")


@pytest.mark.parametrize("mapping, message", [
    ({"supplier": "Supplier"}, "needs 'supplier' and either"),
    ({"supplier": "Seller", "customer": "Customer"}, "'Seller' for 'supplier' was found 0 times"),
    ({"supplier": "Supplier", "customer": "Customer", "colour": "x"}, "unknown key"),
    ({"supplier": "Supplier", "customer": "Customer", "sheet": "A"}, "no sheets"),
])
def test_a_wrong_mapping_is_explained(tmp_path, mapping, message):
    with pytest.raises(ValueError, match=message):
        tabular.read_table(write(tmp_path / "t", mapping=mapping))


def test_a_table_without_mapping_is_not_guessed(tmp_path, ingest_config, ontology):
    path = write(tmp_path / "docs")
    tabular.mapping_path(path).unlink()
    connection = state.connect(storage_path(ingest_config, "state_db"))
    result = run_ingest(ingest_config, connection, None, ontology, input_path=tmp_path / "docs")
    assert result["documents_failed"] == 1 and result["accepted_facts"] == 0
    connection.close()


def test_countries_and_self_supply_are_rejected():
    rows = pd.DataFrame({"row": [2, 3], "supplier": ["Germany", "Zeta Motors"], "customer": "Zeta Motors",
                         "product": "", "quantity": [1.0, 1.0], "date": None, "line": ["a", "b"]})
    names = {name: {"canonical_id": f"company:{name}", "canonical_name": name}
             for name in ("Germany", "Zeta Motors")}
    accepted, rejected = tabular.table_facts(rows, {"doc_id": "d"}, names)
    assert accepted.empty and set(rejected.rejection_reason) == {
        "supplier_not_a_company", "same_company_on_both_sides"}


def test_excel_with_a_lookup_sheet(tmp_path):
    pytest.importorskip("openpyxl")
    path = tmp_path / "book.xlsx"
    with pd.ExcelWriter(path) as book:
        pd.DataFrame({"SID": [7, 8, 9], "Client": ["Zeta", "Zeta", "Yota"],
                      "When": pd.to_datetime(["2026-01-05", "2026-01-06", None])}).to_excel(
            book, sheet_name="Links", index=False)
        pd.DataFrame({"ID": [7, 8], "Name": ["Alpha", "Beta"]}).to_excel(
            book, sheet_name="Suppliers", index=False)
    assert tabular.describe(path) == {"Links": ["SID", "Client", "When"], "Suppliers": ["ID", "Name"]}
    tabular.mapping_path(path).write_text(yaml.safe_dump({
        "sheet": "Links", "customer": "Client", "date": "When",
        "supplier": {"column": "SID", "sheet": "Suppliers", "key": "ID", "value": "Name"}}), encoding="utf-8")
    table, _, problems = tabular.read_table(path)
    assert list(table.supplier) == ["Alpha", "Beta"] and list(table.date) == ["2026-01-05", "2026-01-06"]
    assert problems["rows_without_supplier_or_customer"] == [4]


def test_the_table_report_names_the_port_that_matters(tmp_path, capsys):
    pytest.importorskip("networkx")
    path = write(tmp_path / "t")
    assert main(["analyze", "--table", str(path), "--output", str(tmp_path / "out")]) == 0
    result = json.loads((tmp_path / "out/flows.json").read_text(encoding="utf-8"))
    north, south = result["failures"]["port"]
    assert (north["name"], north["lost_share"]) == ("North", pytest.approx(0.75))
    # Steel also leaves through the south; hoses, wire and the second customer do not come from the north.
    assert north["product_elsewhere_share"] == 1 and south["pairs_without_any_origin"] == 3
    assert south["product_elsewhere_share"] == pytest.approx(400 / 500)
    page = (tmp_path / "out/flows.md").read_text(encoding="utf-8")
    assert "Scenario" not in page
    assert main(["analyze", "--table", str(path), "--output", str(tmp_path / "out"),
                 "--fail", "port=North"]) == 0
    case = json.loads((tmp_path / "out/flows.json").read_text(encoding="utf-8"))["scenario"]
    assert case["lost_share"] == north["lost_share"] and case["failing"] == {"group:port": ["North"]}
    assert "## Scenario: port North fail together" in (tmp_path / "out/flows.md").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="supplier, port"):
        main(["analyze", "--table", str(path), "--output", str(tmp_path / "out"), "--fail", "harbour=North"])
    capsys.readouterr()
    assert main(["analyze", "--describe", str(path)]) == 0
    printed = capsys.readouterr().out
    assert "Supplier" in printed and "Alpha" not in printed


def test_word_text_keeps_order_and_tables(tmp_path):
    def paragraph(text):
        return f"<w:p><w:r><w:t>{text[:4]}</w:t></w:r><w:r><w:t>{text[4:]}</w:t></w:r></w:p>"
    body = (paragraph("Alpha supplies Zeta.")
            + "<w:p><w:del><w:r><w:delText>Old text</w:delText></w:r></w:del></w:p>"
            + "<w:tbl><w:tr>" + "".join(f"<w:tc>{paragraph(cell)}</w:tc>" for cell in ("Supplier", "Beta Rubber"))
            + "</w:tr></w:tbl>" + paragraph("The end."))
    path = tmp_path / "note.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/'
                         f'wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>')
    assert read_document_text(path) == "Alpha supplies Zeta.\n\nSupplier | Beta Rubber\n\nThe end."
    path.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="not a readable Word file"):
        read_document_text(path)
