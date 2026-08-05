import pytest
import io
import pandas as pd

from app.ingestion.tabular import CSVParser, ExcelParser, LASParser
from app.ingestion.registry import registry, ParserError
from app.contracts import ParsedDocument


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
    assert parsed_doc.table_metadata["Sales"]["formula_policy"] == "cached_displayed_values"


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

    # 2. Text numeric conversion & robust sum
    pkt_sum = sum_column(df, column="Amount", filters={"Category": "A"}, source_file="test.csv")
    assert pkt_sum.status == "success"
    assert pkt_sum.result == 100.0  # '100' converted to 100, 'invalid_num' skipped

    # 3. Divide by zero in percentage change
    pkt_pct = calculate_percentage_change(val1=0.0, val2=150.0, source_file="test.csv")
    assert pkt_pct.status == "error"
    assert "zero" in pkt_pct.error_message

    # 4. Reject arbitrary code or unapproved operation
    pkt_unapproved = execute_calculation("eval('import os; os.system(\"dir\")')", df=df, kwargs={}, source_file="test.csv")
    assert pkt_unapproved.status == "error"
    assert "not an approved controlled calculation tool" in pkt_unapproved.error_message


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

