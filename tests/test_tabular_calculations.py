import pytest
import io
from pathlib import Path
import pandas as pd

from app.ingestion.tabular import (
    CSVParser,
    EXCEL_FORMULA_POLICY,
    ExcelParser,
    LASParser,
)
from app.ingestion.registry import registry, ParserError
from app.contracts import ParsedDocument


def _unitless_las_bytes() -> bytes:
    """Load the committed LAS fixture whose source declares no depth unit."""
    return (Path(__file__).parent / "fixtures" / "i3_missing_depth_unit.las").read_bytes()


def _md_las_bytes() -> bytes:
    return b"""~Version Information
 VERS. 2.0 : CWLS LOG ASCII STANDARD
 WRAP. NO : ONE LINE PER DEPTH STEP
~Well Information
 STRT.M 100.0 : START DEPTH
 STOP.M 102.0 : STOP DEPTH
 STEP.M 1.0 : STEP
 NULL. -999.25 : NULL VALUE
~Curve Information
 MD.M : MEASURED DEPTH
 GR.API : GAMMA RAY
~ASCII
100.0 50.0
101.0 -999.25
102.0 70.0
"""


def test_i3_u01_csv_excel_row_limits():
    """
    Test ID: I3-U01
    Description: CSV/Excel row/type limits.
    Input: CSV/Excel at 5,000 and 5,001 rows.
    Expected: 5,000 accepted; 5,001 rejected with ParserError.
    """
    # 1. Test CSV under limit (5,000 rows)
    data_5k = {"id": list(range(5000)), "val": [x * 1.5 for x in range(5000)]}
    df_5k = pd.DataFrame(data_5k)
    csv_bytes_5k = df_5k.to_csv(index=False).encode('utf-8')

    parsed_csv_5k = registry.parse_file(csv_bytes_5k, "data_5000.csv")
    assert isinstance(parsed_csv_5k, ParsedDocument)
    assert len(parsed_csv_5k.source_units) == 1
    assert parsed_csv_5k.source_units[0].metadata["row_count"] == 5000
    assert parsed_csv_5k.table_metadata["default_sheet"]["table_id"].startswith("table_")

    # 2. Test CSV over limit (5,001 rows)
    data_5001 = {"id": list(range(5001)), "val": [x * 1.5 for x in range(5001)]}
    df_5001 = pd.DataFrame(data_5001)
    csv_bytes_5001 = df_5001.to_csv(index=False).encode('utf-8')

    with pytest.raises(ParserError) as exc_info:
        registry.parse_file(csv_bytes_5001, "data_5001.csv")
    assert "exceeds the limit of 5000 rows" in str(exc_info.value)

    # 3. Test Excel over limit (5,001 rows)
    excel_buffer_5001 = io.BytesIO()
    with pd.ExcelWriter(excel_buffer_5001, engine='openpyxl') as writer:
        df_5001.to_excel(writer, sheet_name='Sheet1', index=False)
    excel_bytes_5001 = excel_buffer_5001.getvalue()

    with pytest.raises(ParserError) as exc_info:
        registry.parse_file(excel_bytes_5001, "data_5001.xlsx")
    assert "exceeds the limit of 5000 rows" in str(exc_info.value)


def test_i3_u02_excel_multi_sheet_and_formula_policy():
    """
    Test ID: I3-U02
    Description: Excel multi-sheet parsing & formula/display metadata policy.
    """
    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
        df_sales = pd.DataFrame({"Region": ["North", "South"], "Revenue": [100, 200]})
        df_costs = pd.DataFrame({"Region": ["North", "South"], "Cost": [60, 120]})
        df_sales.to_excel(writer, sheet_name='Sales', index=False)
        df_costs.to_excel(writer, sheet_name='Costs', index=False)

    excel_bytes = excel_buffer.getvalue()
    parsed_doc = registry.parse_file(excel_bytes, "financials.xlsx")

    assert isinstance(parsed_doc, ParsedDocument)
    assert len(parsed_doc.source_units) == 2
    assert "Sales" in parsed_doc.table_metadata
    assert "Costs" in parsed_doc.table_metadata
    assert parsed_doc.table_metadata["Sales"]["formula_policy"] == EXCEL_FORMULA_POLICY
    assert parsed_doc.table_metadata["Sales"]["table_id"] != parsed_doc.table_metadata["Costs"]["table_id"]
    assert parsed_doc.source_units[0].metadata["table_id"] == parsed_doc.table_metadata["Sales"]["table_id"]


def test_i3_u02_committed_excel_calculation_fixture():
    """The shared Excel fixture preserves structures and known calculation values."""
    fixture = Path(__file__).parent / "fixtures" / "i3_excel_calculations.xlsx"
    parsed = ExcelParser().parse(fixture.read_bytes(), fixture.name)

    assert list(parsed.table_metadata) == ["Quarterly", "Summary"]
    quarterly = parsed.table_metadata["Quarterly"]
    summary = parsed.table_metadata["Summary"]

    assert [column["name"] for column in quarterly["columns"]] == [
        "Region",
        "Sales | Q1 [USD]",
        "Sales | Q2 [USD]",
    ]
    assert [column["units"] for column in quarterly["columns"]] == [None, "USD", "USD"]
    assert quarterly["excel_structure"]["merged_header_ranges"] == ["A1:A2", "B1:C1"]
    assert quarterly["excel_structure"]["hidden_rows"] == [4]
    assert quarterly["excel_structure"]["empty_rows"] == [5]
    assert quarterly["rows"][1]["values"] == {
        "Region": "South",
        "Sales | Q1 [USD]": 80.0,
        "Sales | Q2 [USD]": 100.0,
    }
    assert quarterly["excel_row_metadata"][1]["hidden"] is True
    assert quarterly["excel_row_metadata"][2]["empty"] is True
    assert quarterly["rows"][3]["citation_locator"] == "Sheet 'Quarterly' row 6"

    assert summary["formula_cells"] == [
        {
            "coordinate": "B2",
            "physical_row": 2,
            "normalized_column_name": "Value [USD]",
            "expression": "=SUM(Quarterly!B3:B6)",
            "cached_displayed_value": 270,
            "displayed_value_available": True,
        },
        {
            "coordinate": "B3",
            "physical_row": 3,
            "normalized_column_name": "Value [USD]",
            "expression": "=AVERAGE(Quarterly!C3:C6)",
            "cached_displayed_value": 123.33333333333333,
            "displayed_value_available": True,
        },
        {
            "coordinate": "B6",
            "physical_row": 6,
            "normalized_column_name": "Value [USD]",
            "expression": "=SUM(Quarterly!B3:B6)*2",
            "cached_displayed_value": None,
            "displayed_value_available": False,
        },
    ]
    summary_payload = parsed.source_units[1].metadata["table_payload"]
    assert summary_payload["formula_cells"] == summary["formula_cells"]
    assert summary_payload["formula_policy"] == {
        "execute_formulas": False,
        "value_source": "cached_displayed_value",
        "missing_cached_value_behavior": "reject_calculation",
        "policy_version": "1.0",
    }
    summary_values = {row["values"]["Metric"]: row["values"]["Value [USD]"] for row in summary["rows"]}
    assert summary_values["Q1 Total"] == 270.0
    assert summary_values["Q2 Average"] == pytest.approx(123.33333333333333)
    assert summary_values["Expected Q1 Total"] == 270.0
    assert summary_values["Expected Q2 Average"] == pytest.approx(123.33333333333333)
    assert pd.isna(summary_values["Unresolved Formula"])
    assert any(
        "formula cell B6 has no cached displayed value" in warning
        for warning in parsed.warnings
    )


def test_i3_u01_table_ids_are_deterministic_and_filename_independent():
    """Task 1: table identity is stable for the same normalized table content."""
    csv_bytes = b"name,value\nalpha,10\nbeta,20\n"

    first = CSVParser().parse(csv_bytes, "first-name.csv")
    second = CSVParser().parse(csv_bytes, "renamed.csv")

    first_id = first.table_metadata["default_sheet"]["table_id"]
    second_id = second.table_metadata["default_sheet"]["table_id"]
    assert first_id == second_id
    assert first.source_units[0].metadata["table_id"] == first_id
    assert first.document_id == second.document_id
    assert first.complete_normalized_content == second.complete_normalized_content
    assert first.source_units[0].unit_id == second.source_units[0].unit_id


def test_i3_u01_row_ids_are_stable_unique_and_citation_ready():
    """Task 1: every normalized row has a stable ID and source locator."""
    csv_bytes = b"name,value\nalpha,10\nbeta,20\n"

    first = CSVParser().parse(csv_bytes, "first-name.csv")
    second = CSVParser().parse(csv_bytes, "renamed.csv")
    first_rows = first.table_metadata["default_sheet"]["rows"]
    second_rows = second.table_metadata["default_sheet"]["rows"]

    assert [row["row_id"] for row in first_rows] == [row["row_id"] for row in second_rows]
    assert len({row["row_id"] for row in first_rows}) == 2
    assert first_rows[0]["row_number"] == 2
    assert first_rows[0]["values"] == {"name": "alpha", "value": 10}
    assert first_rows[0]["citation_locator"] == "CSV row 2"


def test_i3_u01_source_units_expose_normalized_rows():
    """Task 1 integration: shared SourceUnit metadata exposes row traceability."""
    parsed = CSVParser().parse(b"name,value\nalpha,10\nbeta,20\n", "data.csv")

    table_rows = parsed.table_metadata["default_sheet"]["rows"]
    unit_rows = parsed.source_units[0].metadata["rows"]

    assert unit_rows == table_rows
    assert all(set(row) == {"row_id", "row_number", "values", "citation_locator"} for row in unit_rows)
    assert [row["citation_locator"] for row in unit_rows] == ["CSV row 2", "CSV row 3"]


def test_i3_u01_identity_changes_with_values_and_duplicate_rows_remain_unique():
    """Task 1: content changes alter identity while repeated physical rows stay traceable."""
    original = CSVParser().parse(b"name,value\nalpha,10\nalpha,10\n", "data.csv")
    changed = CSVParser().parse(b"name,value\nalpha,10\nalpha,11\n", "data.csv")

    original_meta = original.table_metadata["default_sheet"]
    changed_meta = changed.table_metadata["default_sheet"]
    original_rows = original_meta["rows"]

    assert original_meta["table_id"] != changed_meta["table_id"]
    assert original_rows[0]["values"] == original_rows[1]["values"]
    assert original_rows[0]["row_id"] != original_rows[1]["row_id"]
    assert [row["row_number"] for row in original_rows] == [2, 3]


def test_i3_u01_column_units_require_explicit_source_metadata():
    """Task 1: declared units are preserved and undeclared units are not guessed."""
    parsed = CSVParser().parse(
        b"Revenue [USD],Depth (m),Description\n100,20,first\n",
        "measurements.csv",
    )
    columns = {
        column["name"]: column
        for column in parsed.table_metadata["default_sheet"]["columns"]
    }

    assert columns["Revenue [USD]"]["units"] == "USD"
    assert columns["Revenue [USD]"]["unit_source"] == "header"
    assert columns["Depth (m)"]["units"] == "m"
    assert columns["Description"]["units"] is None
    assert columns["Description"]["unit_source"] == "unspecified"


def test_i3_u02_excel_formula_and_displayed_value_metadata():
    """Task 1/3: formulas are recorded but never executed by the parser."""
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Calculations"
    sheet.append(["Amount", "Double"])
    sheet.append([10, "=A2*2"])
    buffer = io.BytesIO()
    workbook.save(buffer)

    parsed = ExcelParser().parse(buffer.getvalue(), "formulas.xlsx")
    metadata = parsed.table_metadata["Calculations"]

    assert metadata["formula_policy"] == EXCEL_FORMULA_POLICY
    assert metadata["formula_cells"] == [{
        "coordinate": "B2",
        "physical_row": 2,
        "normalized_column_name": "Double",
        "expression": "=A2*2",
        "cached_displayed_value": None,
        "displayed_value_available": False,
    }]
    payload = parsed.source_units[0].metadata["table_payload"]
    assert payload["formula_cells"] == metadata["formula_cells"]
    assert payload["formula_policy"] == EXCEL_FORMULA_POLICY
    assert any("B2 has no cached displayed value" in warning for warning in parsed.warnings)


def test_i3_u02_excel_merged_hidden_and_empty_row_handling():
    """Task 3: workbook structure is preserved or explicitly represented."""
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Structured"
    sheet.merge_cells("A1:B1")
    sheet["A1"] = "Measurements"
    sheet.append([10, 20])
    sheet.append([30, 40])
    sheet.row_dimensions[3].hidden = True
    sheet.append([None, None])
    sheet.append([50, 60])
    buffer = io.BytesIO()
    workbook.save(buffer)

    parsed = ExcelParser().parse(buffer.getvalue(), "structured.xlsx")
    metadata = parsed.table_metadata["Structured"]
    structure = metadata["excel_structure"]

    assert metadata["row_count"] == 4
    assert metadata["physical_row_count"] == 4
    assert metadata["non_empty_row_count"] == 3
    assert parsed.source_units[0].metadata["physical_row_count"] == 4
    assert parsed.source_units[0].metadata["non_empty_row_count"] == 3
    assert structure["merged_ranges"] == ["A1:B1"]
    assert structure["hidden_rows"] == [3]
    assert structure["empty_rows"] == [4]
    assert structure["handling_policy"] == "preserve_values_and_record_structure"
    assert structure["physical_data_rows"] == [
        {"row_number": 2, "hidden": False, "empty": False},
        {"row_number": 3, "hidden": True, "empty": False},
        {"row_number": 4, "hidden": False, "empty": True},
        {"row_number": 5, "hidden": False, "empty": False},
    ]
    assert [row["row_number"] for row in metadata["rows"]] == [2, 3, 4, 5]
    assert [row["citation_locator"] for row in metadata["rows"]] == [
        "Sheet 'Structured' row 2",
        "Sheet 'Structured' row 3",
        "Sheet 'Structured' row 4",
        "Sheet 'Structured' row 5",
    ]
    assert metadata["rows"][1]["values"] == {
        "Measurements": 30.0,
        "Measurements | 2": 40.0,
    }
    assert metadata["rows"][2]["values"] == {
        "Measurements": None,
        "Measurements | 2": None,
    }
    assert metadata["rows"][3]["values"] == {
        "Measurements": 50.0,
        "Measurements | 2": 60.0,
    }
    assert metadata["excel_row_metadata"] == [
        {
            "row_id": metadata["rows"][0]["row_id"],
            "row_number": 2,
            "citation_locator": "Sheet 'Structured' row 2",
            "hidden": False,
            "empty": False,
        },
        {
            "row_id": metadata["rows"][1]["row_id"],
            "row_number": 3,
            "citation_locator": "Sheet 'Structured' row 3",
            "hidden": True,
            "empty": False,
        },
        {
            "row_id": metadata["rows"][2]["row_id"],
            "row_number": 4,
            "citation_locator": "Sheet 'Structured' row 4",
            "hidden": False,
            "empty": True,
        },
        {
            "row_id": metadata["rows"][3]["row_id"],
            "row_number": 5,
            "citation_locator": "Sheet 'Structured' row 5",
            "hidden": False,
            "empty": False,
        },
    ]
    assert parsed.source_units[0].metadata["excel_row_metadata"] == metadata["excel_row_metadata"]
    assert (
        parsed.source_units[0].metadata["tabular_schema"]["excel_row_metadata"]
        == metadata["excel_row_metadata"]
    )
    assert any("anchor cells" in warning for warning in parsed.warnings)
    assert any("values remain included" in warning for warning in parsed.warnings)


def test_i3_u02_excel_merged_headers_are_normalized_and_traceable():
    """Merged parent labels are forward-filled into deterministic child names."""
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Quarterly"
    sheet.merge_cells("A1:A2")
    sheet["A1"] = "Region"
    sheet.merge_cells("B1:C1")
    sheet["B1"] = "Sales"
    sheet["B2"] = "Q1"
    sheet["C2"] = "Q2"
    sheet.append(["North", 100, 120])
    sheet.append(["South", 90, 130])
    buffer = io.BytesIO()
    workbook.save(buffer)

    parsed = ExcelParser().parse(buffer.getvalue(), "quarterly.xlsx")
    repeated = ExcelParser().parse(buffer.getvalue(), "quarterly.xlsx")
    metadata = parsed.table_metadata["Quarterly"]
    repeated_metadata = repeated.table_metadata["Quarterly"]
    structure = metadata["excel_structure"]

    assert [column["name"] for column in metadata["columns"]] == [
        "Region",
        "Sales | Q1",
        "Sales | Q2",
    ]
    assert [column["name"] for column in repeated_metadata["columns"]] == [
        "Region",
        "Sales | Q1",
        "Sales | Q2",
    ]
    assert len({column["name"] for column in metadata["columns"]}) == 3
    assert metadata["table_id"] == repeated_metadata["table_id"]
    assert [row["row_id"] for row in metadata["rows"]] == [
        row["row_id"] for row in repeated_metadata["rows"]
    ]
    assert structure["header_rows"] == [1, 2]
    assert structure["merged_header_ranges"] == ["A1:A2", "B1:C1"]
    assert structure["normalized_headers"] == [
        {
            "column_index": 1,
            "column_letter": "A",
            "normalized_name": "Region",
            "source_cells": ["A1"],
            "merged_ranges": ["A1:A2"],
        },
        {
            "column_index": 2,
            "column_letter": "B",
            "normalized_name": "Sales | Q1",
            "source_cells": ["B1", "B2"],
            "merged_ranges": ["B1:C1"],
        },
        {
            "column_index": 3,
            "column_letter": "C",
            "normalized_name": "Sales | Q2",
            "source_cells": ["B1", "C2"],
            "merged_ranges": ["B1:C1"],
        },
    ]
    assert [row["citation_locator"] for row in metadata["rows"]] == [
        "Sheet 'Quarterly' row 3",
        "Sheet 'Quarterly' row 4",
    ]


def test_i3_u02_excel_duplicate_merged_headers_receive_stable_suffixes():
    """Repeated merged-header paths remain unique without losing their labels."""
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Duplicates"
    sheet.merge_cells("A1:B1")
    sheet["A1"] = "Sales"
    sheet["A2"] = "Q1"
    sheet["B2"] = "Q1"
    sheet.append([100, 120])
    buffer = io.BytesIO()
    workbook.save(buffer)

    parsed = ExcelParser().parse(buffer.getvalue(), "duplicates.xlsx")
    names = [column["name"] for column in parsed.table_metadata["Duplicates"]["columns"]]

    assert names == ["Sales | Q1", "Sales | Q1 | 2"]
    assert len(names) == len(set(names))
    assert any("was renamed to 'Sales | Q1 | 2'" in warning for warning in parsed.warnings)


def test_i3_u02_excel_ambiguous_merged_header_is_rejected_actionably():
    """A merged header wider than its data cannot silently shift column meaning."""
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Ambiguous"
    sheet.merge_cells("A1:C1")
    sheet["A1"] = "Sales"
    sheet.append([100, 120])
    buffer = io.BytesIO()
    workbook.save(buffer)

    with pytest.raises(ParserError, match="Merged header layout.*is ambiguous"):
        registry.parse_file(buffer.getvalue(), "ambiguous.xlsx")


def test_i3_u02_excel_rows_have_sheet_scoped_citations():
    """Task 1: each Excel sheet exposes independent table and row identities."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({"Value [kg]": [10, 20]}).to_excel(
            writer, sheet_name="Mass", index=False
        )
        pd.DataFrame({"Value [kg]": [10, 20]}).to_excel(
            writer, sheet_name="Backup", index=False
        )

    parsed = ExcelParser().parse(buffer.getvalue(), "measurements.xlsx")
    mass = parsed.table_metadata["Mass"]
    backup = parsed.table_metadata["Backup"]

    assert mass["table_id"] != backup["table_id"]
    assert mass["columns"][0]["units"] == "kg"
    assert [row["citation_locator"] for row in mass["rows"]] == [
        "Sheet 'Mass' row 2",
        "Sheet 'Mass' row 3",
    ]
    assert parsed.source_units[0].metadata["rows"] == mass["rows"]


def test_i3_u03_las_parsing():
    """
    Test ID: I3-U03
    Description: LAS curve metadata, units, null values, depth intervals.
    """
    las_sample_text = """~VERSION INFORMATION
 VERS.                  2.0 : CWLS LOG ASCII STANDARD - VERSION 2.0
 WRAP.                   NO : ONE LINE PER DEPTH STEP
~WELL INFORMATION
 STRT .M               100.0000 : START DEPTH
 STOP .M               105.0000 : STOP DEPTH
 STEP .M                 1.0000 : STEP
 NULL .               -999.2500 : NULL VALUE
 WELL .            TEST WELL #1 : WELL NAME
~CURVE INFORMATION
 DEPT .M                        : 1  DEPTH
 GR   .GAPI                     : 2  GAMMA RAY
 NPHI .V/V                      : 3  NEUTRON POROSITY
~ASCII LOG DATA
  100.000    55.400     0.150
  101.000    58.200     0.160
  102.000  -999.250     0.155
  103.000    62.100     0.170
  104.000    64.000     0.180
  105.000    60.500     0.175
"""
    las_bytes = las_sample_text.encode('utf-8')
    parsed_doc = registry.parse_file(las_bytes, "well_log.las")

    assert isinstance(parsed_doc, ParsedDocument)
    assert parsed_doc.detected_type == "application/vnd.las"
    assert len(parsed_doc.source_units) == 1

    unit = parsed_doc.source_units[0]
    assert unit.unit_type == "las_interval"
    assert unit.metadata["start_depth"] == 100.0
    assert unit.metadata["stop_depth"] == 105.0
    assert unit.metadata["null_value"] == -999.25
    assert unit.citation_locator == "Depth Interval 100.0-105.0 M"
    las_columns = parsed_doc.table_metadata["las_data"]["columns"]
    assert next(column for column in las_columns if column["name"] == "GR")["units"] == "GAPI"
    assert next(column for column in las_columns if column["name"] == "GR")["unit_source"] == "las_curve"
    las_rows = parsed_doc.table_metadata["las_data"]["rows"]
    assert len(las_rows) == 6
    assert las_rows[0]["row_number"] == 1
    assert las_rows[0]["citation_locator"] == "Depth M 100.0"
    assert las_rows[-1]["citation_locator"] == "Depth M 105.0"
    assert unit.metadata["rows"] == las_rows


def test_i3_u03_las_normalized_content_includes_records_after_row_100():
    """Task 4: complete LAS normalization must never truncate accepted records."""
    def build_las(last_value: float) -> bytes:
        records = [f"{1000 + index:.1f} {float(index):.1f}" for index in range(101)]
        records[-1] = f"1100.0 {last_value:.1f}"
        text = """~VERSION INFORMATION
 VERS. 2.0 : CWLS LOG ASCII STANDARD
 WRAP. NO : ONE LINE PER DEPTH STEP
~WELL INFORMATION
 STRT.M 1000.0 : START DEPTH
 STOP.M 1100.0 : STOP DEPTH
 STEP.M 1.0 : STEP
 NULL. -999.25 : NULL VALUE
~CURVE INFORMATION
 DEPT.M : DEPTH
 GR.GAPI : GAMMA RAY
~ASCII LOG DATA
""" + "\n".join(records) + "\n"
        return text.encode("utf-8")

    first = LASParser().parse(build_las(100.0), "complete.las")
    changed_after_100 = LASParser().parse(build_las(999.0), "complete.las")

    assert "1100" in first.complete_normalized_content
    assert "100" in first.complete_normalized_content
    assert len(first.table_metadata["las_data"]["rows"]) == 101
    assert first.document_id != changed_after_100.document_id
    assert first.table_metadata["las_data"]["table_id"] != changed_after_100.table_metadata["las_data"]["table_id"]


def test_i3_u03_las_missing_depth_unit_is_not_guessed():
    """I3-U03: preserve unitless LAS depth data without fabricating feet."""
    parsed = LASParser().parse(_unitless_las_bytes(), "unitless.las")
    unit = parsed.source_units[0]
    metadata = parsed.table_metadata["las_data"]

    assert unit.metadata["depth_unit"] is None
    assert metadata["depth_unit"] is None
    assert unit.metadata["tabular_schema"]["depth_unit"] is None
    assert unit.citation_locator == "Depth Interval 100.0-103.0"
    assert [row["citation_locator"] for row in metadata["rows"]] == [
        "Depth 100.0",
        "Depth 101.0",
        "Depth 102.0",
        "Depth 103.0",
    ]
    assert "Depth Range: 100.0 - 103.0 (4 samples)" in parsed.complete_normalized_content
    assert "FT" not in unit.citation_locator
    assert any("does not declare a depth unit" in warning for warning in parsed.warnings)


def test_i3_u04_controlled_tool_safety():
    """
    Test ID: I3-U04
    Description: Controlled-tool safety: handles invalid columns, text numerics,
                 divide-by-zero, unit mismatches, and rejects arbitrary code requests.
    """
    from app.calculations.tools import (
        sum_column, average_column, calculate_percentage_change,
        execute_calculation, APPROVED_OPERATIONS
    )
    from app.contracts import CalculationPacket

    df = pd.DataFrame({
        "Category": ["A", "B", "A", "B"],
        "Amount": ["100", "200", "invalid_num", "400"],
        "ZeroCol": [0, 0, 0, 0]
    })

    # 1. Invalid column request
    pkt = sum_column(df, column="NonExistentCol", source_file="test.csv")
    assert isinstance(pkt, CalculationPacket)
    assert pkt.status == "error"
    assert "not found" in pkt.error_message

    # 2. Non-null invalid numerics are rejected instead of silently discarded
    pkt_sum = sum_column(df, column="Amount", filters={"Category": "A"}, source_file="test.csv")
    assert pkt_sum.status == "error"
    assert "non-numeric values" in pkt_sum.error_message

    # Numeric text is converted when every non-null value is valid
    clean_sum = sum_column(
        pd.DataFrame({"Amount": ["100", "200", None]}),
        column="Amount",
        source_file="test.csv",
    )
    assert clean_sum.status == "success"
    assert clean_sum.result == 300.0
    assert clean_sum.inputs["null_policy"] == "exclude"

    # 3. Divide by zero in a row-grounded percentage change
    pct_df = pd.DataFrame({"Amount": [0.0, 150.0]}, index=["row_start", "row_end"])
    pkt_pct = calculate_percentage_change(
        pct_df,
        start_row_id="row_start",
        start_column="Amount",
        end_row_id="row_end",
        end_column="Amount",
        source_file="test.csv",
    )
    assert pkt_pct.status == "error"
    assert "zero" in pkt_pct.error_message
    assert pkt_pct.source_rows == ("row_start", "row_end")

    # 4. Reject arbitrary code or unapproved operation
    pkt_unapproved = execute_calculation("eval('import os; os.system(\"dir\")')", df=df, kwargs={}, source_file="test.csv")
    assert pkt_unapproved.status == "error"
    assert "not an approved controlled calculation tool" in pkt_unapproved.error_message


def test_i3_u04_invalid_filters_are_rejected_before_calculation():
    """Task 6: invalid filters must not silently broaden a calculation."""
    from app.calculations.tools import filter_rows, sum_column

    df = pd.DataFrame({"Category": ["A", "B"], "Amount": [100, 200]})

    missing_column = sum_column(
        df,
        column="Amount",
        filters={"Missing": "A"},
        source_file="test.csv",
    )
    unsupported_operator = sum_column(
        df,
        column="Amount",
        filters={"Amount": {"op": "contains", "val": 10}},
        source_file="test.csv",
    )
    malformed_in = filter_rows(
        df,
        filters={"Category": {"in": "A"}},
        source_file="test.csv",
    )
    incompatible_value = filter_rows(
        df,
        filters={"Amount": {"gt": "not-a-number"}},
        source_file="test.csv",
    )

    assert missing_column.status == "error"
    assert "Filter column 'Missing' not found" in missing_column.error_message
    assert unsupported_operator.status == "error"
    assert "Unsupported filter operator 'contains'" in unsupported_operator.error_message
    assert malformed_in.status == "error"
    assert "requires a list" in malformed_in.error_message
    assert incompatible_value.status == "error"
    assert "incompatible with its data type" in incompatible_value.error_message


def test_i3_int01_agent3_tool_handoff():
    """
    Test ID: I3-INT01
    Description: Agent 3 tool handoff: schema-valid calculation request returns
                 an immutable CalculationPacket with operation, inputs, filters, result, and rows.
    """
    from app.calculations.tools import execute_calculation
    from app.contracts import CalculationPacket

    df = pd.DataFrame({
        "Department": ["Sales", "Sales", "Engineering", "Engineering"],
        "Budget": [50000, 75000, 120000, 150000]
    })

    # Execute group_and_sum operation via dispatcher
    pkt = execute_calculation(
        operation="group_and_sum",
        df=df,
        kwargs={"group_column": "Department", "sum_column": "Budget"},
        source_file="budgets.xlsx",
        source_sheet="Sheet1"
    )

    assert isinstance(pkt, CalculationPacket)
    assert pkt.status == "success"
    assert pkt.operation == "group_and_sum"
    assert pkt.result["Sales"] == 125000
    assert pkt.result["Engineering"] == 270000
    assert pkt.source_file == "budgets.xlsx"
    assert pkt.source_sheet == "Sheet1"
    assert len(pkt.source_rows) == 4


def test_i3_int01_calculation_packet_is_deeply_immutable():
    """Task 7: packet fields and nested calculation evidence cannot be altered."""
    from pydantic import ValidationError
    from app.calculations.tools import execute_calculation

    packet = execute_calculation(
        operation="group_and_sum",
        df=pd.DataFrame({"Department": ["Sales"], "Budget": [100]}),
        kwargs={"group_column": "Department", "sum_column": "Budget"},
        source_file="budgets.xlsx",
        source_sheet="Sheet1",
    )

    with pytest.raises(ValidationError):
        packet.result = {"Sales": 999}
    with pytest.raises(TypeError, match="immutable"):
        packet.result["Sales"] = 999
    with pytest.raises(AttributeError):
        packet.source_rows.append("row_forged")
    with pytest.raises(TypeError, match="immutable"):
        packet.inputs["group_column"] = "Forged"


def test_i3_int01_agent3_authorized_facade_preserves_rows_and_units():
    """Agent 3's public signature resolves authorized schema and preserves provenance."""
    from app.calculations.tools import configure_authorized_table_loader, execute_calculation

    parsed = CSVParser().parse(
        b"Department,Budget [USD]\nSales,100\nSales,250\nEngineering,400\n",
        "budgets.csv",
    )
    schema = parsed.source_units[0].metadata["tabular_schema"]

    def loader(user_id, session_id, file_id, table_id, sheet_name):
        assert (user_id, session_id, file_id) == ("u1", "s1", "uf1")
        return schema

    configure_authorized_table_loader(loader)
    packet = execute_calculation(
        operation="group_and_sum",
        arguments={
            "file_id": "uf1",
            "group_by": "Department",  # Agent 6 alias is normalized.
            "column": "Budget [USD]",  # Agent 6 generic value-column field.
        },
        user_id="u1",
        session_id="s1",
        authorized_manifest=["uf1"],
    )

    expected_row_ids = {row["row_id"] for row in schema["rows"]}
    assert packet.status == "success"
    assert packet.result["Sales"] == 350
    assert packet.units == "USD"
    assert set(packet.source_rows) == expected_row_ids
    assert packet.source_file == "budgets.csv"


def test_i3_int01_agent3_facade_rejects_manifest_and_missing_arguments():
    from app.calculations.tools import configure_authorized_table_loader, execute_calculation

    schema = CSVParser().parse(b"Amount [USD]\n10\n", "amount.csv").source_units[0].metadata[
        "tabular_schema"
    ]
    configure_authorized_table_loader(lambda *_: schema)

    unauthorized = execute_calculation(
        "sum_column",
        arguments={"file_id": "uf-other", "column": "Amount [USD]"},
        user_id="u1",
        session_id="s1",
        authorized_manifest=["uf1"],
    )
    missing_column = execute_calculation(
        "sum_column",
        arguments={"file_id": "uf1"},
        user_id="u1",
        session_id="s1",
        authorized_manifest=["uf1"],
    )

    assert unauthorized.status == "error"
    assert "authorized session manifest" in unauthorized.error_message
    assert missing_column.status == "error"
    assert "Missing required calculation argument 'column'" in missing_column.error_message


def test_i3_u04_agent3_facade_rejects_incompatible_column_units():
    from app.calculations.tools import configure_authorized_table_loader, execute_calculation

    schema = CSVParser().parse(
        b"Length [m],Cost [USD]\n10,20\n",
        "mixed.csv",
    ).source_units[0].metadata["tabular_schema"]
    configure_authorized_table_loader(lambda *_: schema)

    packet = execute_calculation(
        "compare_columns",
        arguments={"file_id": "uf1", "col1": "Length [m]", "col2": "Cost [USD]"},
        user_id="u1",
        session_id="s1",
        authorized_manifest=["uf1"],
    )

    assert packet.status == "error"
    assert "incompatible units" in packet.error_message


def test_i3_u04_unitless_las_rejects_comparison_requiring_known_units():
    """A parsed unitless LAS cannot enter a unit-dependent comparison."""
    from app.calculations.tools import configure_authorized_table_loader, execute_calculation

    schema = LASParser().parse(
        _unitless_las_bytes(),
        "unitless.las",
    ).source_units[0].metadata["tabular_schema"]
    configure_authorized_table_loader(lambda *_: schema)

    packet = execute_calculation(
        "compare_columns",
        arguments={"file_id": "uf1", "col1": "DEPT", "col2": "GR"},
        user_id="u1",
        session_id="s1",
        authorized_manifest=["uf1"],
    )

    assert packet.status == "error"
    assert packet.units is None
    assert "requires known units for both columns" in packet.error_message


def test_i3_u03_unitless_las_interval_preserves_none_result_unit():
    """Unit-neutral LAS statistics may run, but must never invent a result unit."""
    from app.calculations.tools import configure_authorized_table_loader, execute_calculation

    schema = LASParser().parse(
        _unitless_las_bytes(),
        "unitless.las",
    ).source_units[0].metadata["tabular_schema"]
    configure_authorized_table_loader(lambda *_: schema)

    packet = execute_calculation(
        "analyze_las_interval",
        arguments={"file_id": "uf1", "curve": "DEPT", "start_depth": 100, "stop_depth": 101},
        user_id="u1",
        session_id="s1",
        authorized_manifest=["uf1"],
    )

    assert packet.status == "success"
    assert packet.result["mean"] == 100.5
    assert packet.units is None


def test_i3_int01_intern6_generic_compare_and_las_argument_aliases():
    """Intern 6's generic fields map deterministically to controlled tool fields."""
    from app.calculations.tools import configure_authorized_table_loader, execute_calculation

    compare_schema = CSVParser().parse(
        b"Actual [USD],Forecast [USD]\n100,110\n200,190\n",
        "comparison.csv",
    ).source_units[0].metadata["tabular_schema"]
    configure_authorized_table_loader(lambda *_: compare_schema)
    comparison = execute_calculation(
        "compare_columns",
        arguments={"file_id": "uf1", "group_by": "Actual [USD]", "column": "Forecast [USD]"},
        user_id="u1",
        session_id="s1",
        authorized_manifest=["uf1"],
    )

    las_schema = {
        "file_name": "well.las",
        "sheet_name": None,
        "depth_column": "DEPT",
        "depth_unit": "FT",
        "null_value": -999.25,
        "columns": [
            {"name": "DEPT", "units": "FT"},
            {"name": "GR", "units": "API"},
        ],
        "rows": [
            {"row_id": "row_depth_100", "values": {"DEPT": 100.0, "GR": 50.0}},
            {"row_id": "row_depth_101", "values": {"DEPT": 101.0, "GR": 60.0}},
        ],
    }
    configure_authorized_table_loader(lambda *_: las_schema)
    interval = execute_calculation(
        "analyze_las_interval",
        arguments={"file_id": "uf2", "column": "GR", "depth_start": 100, "depth_end": 101},
        user_id="u1",
        session_id="s1",
        authorized_manifest=["uf2"],
    )

    assert comparison.status == "success"
    assert comparison.units == "USD"
    assert interval.status == "success"
    assert interval.units == "API"
    assert set(interval.source_rows) == {"row_depth_100", "row_depth_101"}


def test_i3_int01_authorized_loader_failure_is_sanitized():
    from app.calculations.tools import configure_authorized_table_loader, execute_calculation

    def failing_loader(*_):
        raise RuntimeError("database password or internal connection detail")

    configure_authorized_table_loader(failing_loader)
    packet = execute_calculation(
        "sum_column",
        arguments={"file_id": "uf1", "column": "Amount"},
        user_id="u1",
        session_id="s1",
        authorized_manifest=["uf1"],
    )

    assert packet.status == "error"
    assert "could not be loaded" in packet.error_message
    assert "password" not in packet.error_message


def test_i3_int01_ingestion_emits_intern4_table_payload():
    parsed = CSVParser().parse(
        b"Department,Budget [USD]\nSales,100\nEngineering,200\n",
        "budgets.csv",
    )
    metadata = parsed.source_units[0].metadata
    payload = metadata["table_payload"]

    assert metadata["content_kind"] == "table"
    assert payload["sheet_name"] == "Sheet 1"
    assert payload["columns"] == [
        {"name": "Department", "data_type": "object", "unit": None},
        {"name": "Budget [USD]", "data_type": "int64", "unit": "USD"},
    ]
    assert payload["rows"] == [
        {"Department": "Sales", "Budget [USD]": 100},
        {"Department": "Engineering", "Budget [USD]": 200},
    ]
    assert "row_id" not in payload["rows"][0]
    assert metadata["tabular_schema"]["rows"][0]["row_id"].startswith("row_")


def test_i3_int01_unresolved_formula_cached_value_rejects_calculation():
    """The committed fixture rejects unresolved formulas but permits ordinary values."""
    from app.calculations.tools import configure_authorized_table_loader, execute_calculation

    fixture = Path(__file__).parent / "fixtures" / "i3_excel_calculations.xlsx"
    parsed = ExcelParser().parse(fixture.read_bytes(), fixture.name)
    schemas = {
        unit.metadata["sheet_name"]: unit.metadata["tabular_schema"]
        for unit in parsed.source_units
    }

    def loader(_user_id, _session_id, _file_id, _table_id, sheet_name):
        return schemas[sheet_name]

    configure_authorized_table_loader(loader)

    rejected = execute_calculation(
        "sum_column",
        arguments={
            "file_id": "uf1",
            "sheet_name": "Summary",
            "column": "Value [USD]",
        },
        user_id="u1",
        session_id="s1",
        authorized_manifest=["uf1"],
    )
    unaffected = execute_calculation(
        "sum_column",
        arguments={
            "file_id": "uf1",
            "sheet_name": "Quarterly",
            "column": "Sales | Q1 [USD]",
        },
        user_id="u1",
        session_id="s1",
        authorized_manifest=["uf1"],
    )

    assert rejected.status == "error"
    assert "cached displayed values are unavailable" in rejected.error_message
    assert "B6 (Value [USD])" in rejected.error_message
    assert "upload it again" in rejected.error_message
    assert unaffected.status == "success"
    assert unaffected.result == 270


def test_i3_u04_percentage_change_requires_explicit_source_cells():
    """Percentage operands are resolved from authorized rows and remain traceable."""
    from app.calculations.tools import configure_authorized_table_loader, execute_calculation

    schema = CSVParser().parse(
        b"Period,Revenue [USD]\nStart,100\nEnd,125\n",
        "revenue.csv",
    ).source_units[0].metadata["tabular_schema"]
    start_row_id, end_row_id = [row["row_id"] for row in schema["rows"]]
    configure_authorized_table_loader(lambda *_: schema)

    packet = execute_calculation(
        "calculate_percentage_change",
        arguments={
            "file_id": "uf1",
            "start_row_id": start_row_id,
            "start_column": "Revenue [USD]",
            "end_row_id": end_row_id,
            "end_column": "Revenue [USD]",
        },
        user_id="u1",
        session_id="s1",
        authorized_manifest=["uf1"],
    )
    scalar_attempt = execute_calculation(
        "calculate_percentage_change",
        df=pd.DataFrame({"Revenue [USD]": [100, 125]}),
        kwargs={"val1": 100, "val2": 125},
        source_file="revenue.csv",
    )

    assert packet.status == "success"
    assert packet.result == 25.0
    assert packet.units == "%"
    assert packet.source_rows == (start_row_id, end_row_id)
    assert packet.inputs["start_row_id"] == start_row_id
    assert packet.inputs["end_row_id"] == end_row_id
    assert "val1" not in packet.inputs
    assert "val2" not in packet.inputs
    assert scalar_attempt.status == "error"
    assert "Free scalar operands are not accepted" in scalar_attempt.error_message


def test_i3_u03_authorized_las_uses_declared_md_depth_metadata():
    """LAS interval execution consumes MD/unit/null metadata from its schema."""
    from app.calculations.tools import configure_authorized_table_loader, execute_calculation

    parsed = LASParser().parse(_md_las_bytes(), "measured-depth.las")
    unit = parsed.source_units[0]
    schema = unit.metadata["tabular_schema"]
    payload = unit.metadata["table_payload"]
    configure_authorized_table_loader(lambda *_: schema)

    packet = execute_calculation(
        "analyze_las_interval",
        arguments={
            "file_id": "uf1",
            "curve": "GR",
            "start_depth": 100,
            "stop_depth": 102,
            # A direct caller must not be able to replace the source-declared
            # NULL marker. If accepted, this would wrongly exclude GR=50 and
            # include the source's -999.25 sentinel in the calculation.
            "null_value": 50,
        },
        user_id="u1",
        session_id="s1",
        authorized_manifest=["uf1"],
    )

    assert schema["depth_column"] == "MD"
    assert schema["depth_unit"] == "M"
    assert schema["null_value"] == -999.25
    assert payload["depth_column"] == "MD"
    assert payload["depth_unit"] == "M"
    assert payload["null_value"] == -999.25
    assert packet.status == "success"
    assert packet.inputs["depth_curve"] == "MD"
    assert packet.inputs["depth_unit"] == "M"
    assert packet.inputs["null_value"] == -999.25
    assert packet.result["mean"] == 60.0
    assert packet.result["null_count"] == 1
    assert packet.result["depth_unit"] == "M"
    assert packet.units == "API"


def test_i3_u01_las_canonical_identity_is_filename_independent():
    las_bytes = _md_las_bytes()
    first = LASParser().parse(las_bytes, "first-name.las")
    renamed = LASParser().parse(las_bytes, "renamed.las")

    assert first.document_id == renamed.document_id
    assert first.complete_normalized_content == renamed.complete_normalized_content
    assert first.source_units[0].unit_id == renamed.source_units[0].unit_id
    assert first.source_units[0].metadata["filename"] == "first-name.las"
    assert renamed.source_units[0].metadata["filename"] == "renamed.las"


def test_i3_u02_excel_reports_legacy_xls_mime_type():
    """A genuine BIFF8 workbook is readable through the registered XLS adapter."""
    import xlrd

    legacy_fixture = Path(__file__).parent / "fixtures" / "i3_legacy_excel.xls"
    legacy = registry.parse_file(legacy_fixture.read_bytes(), legacy_fixture.name)

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({"Value": [10]}).to_excel(writer, index=False)
    modern = ExcelParser().parse(buffer.getvalue(), "modern.xlsx")

    assert tuple(int(part) for part in xlrd.__version__.split(".")[:2]) >= (2, 0)
    assert legacy.detected_type == "application/vnd.ms-excel"
    assert list(legacy.table_metadata) == ["Legacy Data", "Summary"]
    assert [column["name"] for column in legacy.table_metadata["Legacy Data"]["columns"]] == [
        "Region",
        "Revenue [USD]",
    ]
    assert legacy.table_metadata["Legacy Data"]["rows"][1]["values"] == {
        "Region": "South",
        "Revenue [USD]": 200,
    }
    assert legacy.table_metadata["Legacy Data"]["rows"][1]["citation_locator"] == (
        "Sheet 'Legacy Data' row 3"
    )
    assert any(
        "formula and structure metadata unavailable" in warning
        for warning in legacy.warnings
    )
    assert modern.detected_type == (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


def test_i3_int01_default_intern4_repository_adapter_preserves_uuid_rows(monkeypatch):
    from types import SimpleNamespace
    from uuid import uuid4
    from app.calculations.tools import configure_authorized_table_loader, execute_calculation
    import app.storage.tabular_repository as repository

    table_id = uuid4()
    canonical_table_id = uuid4()
    row_ids = [uuid4(), uuid4()]
    summary = SimpleNamespace(table_id=table_id, sheet_name="Production")
    table = SimpleNamespace(
        filename="production.csv",
        sheet_name="Production",
        table_id=table_id,
        canonical_table_id=canonical_table_id,
        citation_locator={"citation": "Sheet - Production"},
        columns=(
            SimpleNamespace(name="well", data_type="string", unit=None),
            SimpleNamespace(name="rate", data_type="number", unit="bbl/day"),
        ),
        rows=(
            SimpleNamespace(row_id=row_ids[0], row_number=1, values={"well": "A", "rate": 10}),
            SimpleNamespace(row_id=row_ids[1], row_number=2, values={"well": "B", "rate": 20}),
        ),
    )
    monkeypatch.setattr(repository, "list_authorized_tables", lambda **_: (summary,))
    monkeypatch.setattr(repository, "load_authorized_table", lambda **_: table)
    configure_authorized_table_loader(None)

    selected_file_id = str(uuid4())
    packet = execute_calculation(
        "sum_column",
        arguments={"file_id": selected_file_id, "column": "rate"},
        user_id=str(uuid4()),
        session_id=str(uuid4()),
        authorized_manifest=[selected_file_id],
    )

    assert packet.status == "success"
    assert packet.result == 30
    assert packet.units == "bbl/day"
    assert packet.source_rows == tuple(str(row_id) for row_id in row_ids)


def test_i3_int01_default_repository_requires_table_for_multisheet(monkeypatch):
    from types import SimpleNamespace
    from uuid import uuid4
    from app.calculations.tools import configure_authorized_table_loader, execute_calculation
    import app.storage.tabular_repository as repository

    monkeypatch.setattr(
        repository,
        "list_authorized_tables",
        lambda **_: (
            SimpleNamespace(table_id=uuid4(), sheet_name="Sheet1"),
            SimpleNamespace(table_id=uuid4(), sheet_name="Sheet2"),
        ),
    )
    configure_authorized_table_loader(None)
    file_id = str(uuid4())
    packet = execute_calculation(
        "inspect_schema",
        arguments={"file_id": file_id},
        user_id=str(uuid4()),
        session_id=str(uuid4()),
        authorized_manifest=[file_id],
    )

    assert packet.status == "error"
    assert "multiple tables" in packet.error_message

