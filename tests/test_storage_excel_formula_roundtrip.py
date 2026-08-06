"""Real Excel parser-to-PostgreSQL formula provenance acceptance tests."""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from app.ingestion.registry import registry
from app.storage.database import close_pool, database_transaction
from app.storage.indexing import (
    IndexingResult,
    create_simulated_user_session,
    index_parsed_document,
)
from app.storage.tabular_repository import (
    TabularAuthorizationError,
    TabularPayloadError,
    _build_authorized_table,
    list_authorized_tables,
    load_authorized_table,
)


FIXTURE = (
    Path(__file__).parent
    / "fixtures"
    / "i3_excel_calculations.xlsx"
)

EXPECTED_FORMULA_POLICY = {
    "execute_formulas": False,
    "value_source": "cached_displayed_value",
    "missing_cached_value_behavior": "reject_calculation",
    "policy_version": "1.0",
}


@pytest.fixture(autouse=True)
def _close_database_pool_after_test():
    close_pool()
    yield
    close_pool()


def _require_local_postgres() -> None:
    if os.getenv("RUN_POSTGRES_TESTS") != "1":
        pytest.skip("Set RUN_POSTGRES_TESTS=1 to run PostgreSQL tests")


def _delete_test_users(
    *user_ids: UUID,
    result: IndexingResult | None = None,
) -> None:
    """Remove only private test ownership; canonical fixture data may be shared."""

    with database_transaction() as connection:
        for user_id in user_ids:
            connection.execute(
                "DELETE FROM users WHERE user_id = %s",
                (user_id,),
            )

        if result is not None:
            connection.execute(
                """
                DELETE FROM raw_file_objects AS raw
                WHERE raw.raw_file_hash = %s
                  AND NOT EXISTS (
                      SELECT 1
                      FROM user_files AS files
                      WHERE files.raw_file_hash = raw.raw_file_hash
                  )
                """,
                (result.raw_file_hash,),
            )


@pytest.mark.integration
def test_real_excel_formula_provenance_survives_authorized_round_trip(
    tmp_path: Path,
) -> None:
    """Preserve real XLSX formulas through parsing, indexing and retrieval."""

    _require_local_postgres()
    assert FIXTURE.is_file()

    file_bytes = FIXTURE.read_bytes()
    parsed = registry.parse_file(file_bytes, FIXTURE.name)

    assert {
        unit.metadata.get("sheet_name")
        for unit in parsed.source_units
    } == {"Quarterly", "Summary"}

    parser_summary_unit = next(
        unit
        for unit in parsed.source_units
        if unit.metadata.get("sheet_name") == "Summary"
    )
    parser_payload = parser_summary_unit.metadata["table_payload"]
    assert parser_payload["formula_policy"] == EXPECTED_FORMULA_POLICY

    user_a = create_simulated_user_session(
        f"excel-formula-user-a-{uuid4().hex}"
    )
    user_b = create_simulated_user_session(
        f"excel-formula-user-b-{uuid4().hex}"
    )
    result: IndexingResult | None = None

    try:
        result = index_parsed_document(
            user_id=user_a.user_id,
            session_id=user_a.session_id,
            filename=FIXTURE.name,
            media_type=parsed.detected_type,
            file_bytes=file_bytes,
            parsed_document=parsed,
            object_store_root=tmp_path / "objects",
        )

        summaries = list_authorized_tables(
            user_id=user_a.user_id,
            session_id=user_a.session_id,
            user_file_id=result.user_file_id,
        )
        assert {summary.sheet_name for summary in summaries} == {
            "Quarterly",
            "Summary",
        }

        summary = next(
            item for item in summaries if item.sheet_name == "Summary"
        )
        assert summary.formula_cell_count == 3

        first = load_authorized_table(
            user_id=user_a.user_id,
            session_id=user_a.session_id,
            user_file_id=result.user_file_id,
            table_id=summary.table_id,
        )
        repeated = load_authorized_table(
            user_id=user_a.user_id,
            session_id=user_a.session_id,
            user_file_id=result.user_file_id,
            table_id=summary.table_id,
        )

        assert first.table_id == summary.table_id
        assert first.sheet_name == "Summary"
        assert first.filename == FIXTURE.name
        assert first.formula_policy == EXPECTED_FORMULA_POLICY

        formulas = {
            cell.coordinate: cell
            for cell in first.formula_cells
        }
        assert set(formulas) == {"B2", "B3", "B6"}

        assert formulas["B2"].physical_row == 2
        assert formulas["B2"].normalized_column_name == "Value [USD]"
        assert formulas["B2"].expression == "=SUM(Quarterly!B3:B6)"
        assert formulas["B2"].cached_displayed_value == 270
        assert formulas["B2"].displayed_value_available is True

        assert formulas["B3"].physical_row == 3
        assert formulas["B3"].normalized_column_name == "Value [USD]"
        assert formulas["B3"].expression == "=AVERAGE(Quarterly!C3:C6)"
        assert formulas["B3"].cached_displayed_value == pytest.approx(
            123.33333333333333
        )
        assert formulas["B3"].displayed_value_available is True

        assert formulas["B6"].physical_row == 6
        assert formulas["B6"].normalized_column_name == "Value [USD]"
        assert formulas["B6"].expression == "=SUM(Quarterly!B3:B6)*2"
        assert formulas["B6"].cached_displayed_value is None
        assert formulas["B6"].displayed_value_available is False

        assert [column.name for column in first.columns] == [
            "Metric",
            "Value [USD]",
        ]
        assert first.columns[1].unit == "USD"
        assert [row.values["Metric"] for row in first.rows] == [
            "Q1 Total",
            "Q2 Average",
            "Expected Q1 Total",
            "Expected Q2 Average",
            "Unresolved Formula",
        ]
        assert first.rows[0].values["Value [USD]"] == 270
        assert first.rows[1].values["Value [USD]"] == pytest.approx(
            123.3333333333
        )
        assert first.rows[-1].values["Value [USD]"] is None
        assert len({row.row_id for row in first.rows}) == len(first.rows)

        locator_metadata = first.citation_locator["metadata"]
        physical_rows = locator_metadata["excel_row_metadata"]
        assert [row["row_number"] for row in physical_rows] == [
            2,
            3,
            4,
            5,
            6,
        ]
        assert all(row["row_id"] for row in physical_rows)
        assert all(row["citation_locator"] for row in physical_rows)

        assert repeated.table_id == first.table_id
        assert repeated.rows == first.rows
        assert repeated.formula_cells == first.formula_cells
        assert repeated.formula_policy == first.formula_policy

        assert list_authorized_tables(
            user_id=user_b.user_id,
            session_id=user_b.session_id,
            user_file_id=result.user_file_id,
        ) == ()
        with pytest.raises(TabularAuthorizationError):
            load_authorized_table(
                user_id=user_b.user_id,
                session_id=user_b.session_id,
                user_file_id=result.user_file_id,
                table_id=summary.table_id,
            )
    finally:
        _delete_test_users(
            user_a.user_id,
            user_b.user_id,
            result=result,
        )


def _valid_repository_record() -> dict[str, object]:
    return {
        "user_file_id": uuid4(),
        "table_id": uuid4(),
        "canonical_table_id": uuid4(),
        "original_filename": "formula.xlsx",
        "detected_type": (
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),
        "table_ordinal": 0,
        "locator": {},
        "display_label": "Summary",
        "table_payload": {
            "sheet_name": "Summary",
            "columns": [
                {"name": "Metric", "data_type": "object", "unit": None},
                {"name": "Value [USD]", "data_type": "number", "unit": "USD"},
            ],
            "rows": [{"Metric": "Total", "Value [USD]": 270}],
            "formula_cells": [
                {
                    "coordinate": "B2",
                    "physical_row": 2,
                    "normalized_column_name": "Value [USD]",
                    "expression": "=SUM(A1:A2)",
                    "cached_displayed_value": 270,
                    "displayed_value_available": True,
                }
            ],
            "formula_policy": deepcopy(EXPECTED_FORMULA_POLICY),
        },
    }


def _malform(record: dict[str, object], case: str) -> None:
    payload = record["table_payload"]
    assert isinstance(payload, dict)
    formula = payload["formula_cells"][0]
    policy = payload["formula_policy"]

    if case in {
        "coordinate",
        "physical_row",
        "normalized_column_name",
        "expression",
    }:
        formula.pop(case)
    elif case == "displayed_value_available":
        formula[case] = "yes"
    elif case == "execute_formulas":
        policy[case] = True
    elif case == "value_source":
        policy[case] = "formula_execution"
    elif case == "missing_cached_value_behavior":
        policy[case] = "use_null"
    elif case == "policy_version":
        policy[case] = ""
    else:  # pragma: no cover - protects the test definition itself.
        raise AssertionError(f"Unknown malformed case: {case}")


@pytest.mark.parametrize(
    "malformed_case",
    [
        "coordinate",
        "physical_row",
        "normalized_column_name",
        "expression",
        "displayed_value_available",
        "execute_formulas",
        "value_source",
        "missing_cached_value_behavior",
        "policy_version",
    ],
)
def test_repository_rejects_malformed_formula_metadata(
    malformed_case: str,
) -> None:
    """Repository deserialization must fail closed on malformed provenance."""

    record = _valid_repository_record()
    _malform(record, malformed_case)

    with pytest.raises(TabularPayloadError):
        _build_authorized_table(record)
