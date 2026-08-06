"""Tests for authorized canonical table retrieval."""

from __future__ import annotations

import os
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from app.contracts import ParsedDocument, SourceUnit
from app.storage.database import (
    close_pool,
    database_transaction,
)
from app.storage.indexing import (
    IndexingResult,
    create_simulated_user_session,
    index_parsed_document,
)
from app.storage.hashing import compute_unit_hash
from app.storage.tabular_repository import (
    TabularAuthorizationError,
    list_authorized_tables,
    load_authorized_table,
    stable_tabular_row_id,
)


def _require_local_postgres() -> None:
    if os.getenv("RUN_POSTGRES_TESTS") != "1":
        pytest.skip(
            "Set RUN_POSTGRES_TESTS=1 to run PostgreSQL tests"
        )


@pytest.fixture(autouse=True)
def _close_database_pool_after_test():
    close_pool()
    yield
    close_pool()


def _build_tabular_document(marker: str) -> ParsedDocument:
    payload = {
        "sheet_name": "Production",
        "columns": [
            {
                "name": "well",
                "data_type": "string",
                "unit": None,
            },
            {
                "name": "depth",
                "data_type": "number",
                "unit": "m",
            },
            {
                "name": "oil_rate",
                "data_type": "number",
                "unit": "bbl/day",
            },
        ],
        "rows": [
            {
                "well": f"A-{marker[:8]}",
                "depth": 1000.0,
                "oil_rate": 120.5,
            },
            {
                "well": f"B-{marker[:8]}",
                "depth": 1100.0,
                "oil_rate": 135.25,
            },
        ],
    }

    normalized_content = (
        f"well,depth,oil_rate\n"
        f"A-{marker[:8]},1000.0,120.5\n"
        f"B-{marker[:8]},1100.0,135.25"
    )

    return ParsedDocument(
        document_id=f"tabular-document-{marker}",
        detected_type="text/csv",
        parser_version="tabular-repository-test-v1",
        complete_normalized_content=normalized_content,
        source_units=[
            SourceUnit(
                unit_id=f"production-sheet-{marker}",
                unit_type="sheet",
                content=normalized_content,
                metadata={
                    "content_kind": "table",
                    "sheet_name": "Production",
                    "table_payload": payload,
                },
                citation_locator="Sheet - Production",
            )
        ],
        table_metadata={"table_count": 1},
        warnings=[],
    )


def _build_formula_document(
    marker: str,
    *,
    first_formula: str = "=A2*2",
) -> ParsedDocument:
    payload = {
        "sheet_name": "Calculations",
        "columns": [
            {"name": "Input", "data_type": "number", "unit": "m"},
            {"name": "Result", "data_type": "number", "unit": "m"},
        ],
        "rows": [
            {"Input": 10, "Result": 20},
            {"Input": 5, "Result": None},
        ],
        "formula_cells": [
            {
                "coordinate": "B2",
                "physical_row": 2,
                "normalized_column_name": "result",
                "formula": first_formula,
                "cached_value": 20,
                "displayed_value_available": True,
            },
            {
                "coordinate": "B3",
                "physical_row": 3,
                "normalized_column_name": "result",
                "formula": "=A3*2",
                "cached_displayed_value": None,
                "displayed_value_available": False,
            },
        ],
        "formula_policy": {
            "execute_formulas": False,
            "value_source": "cached_displayed_value",
            "missing_cached_value_behavior": "reject_calculation",
            "policy_version": "1.0",
        },
    }

    content = f"formula provenance {marker}"

    return ParsedDocument(
        document_id=f"formula-document-{marker}",
        detected_type=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),
        parser_version="formula-contract-test-v1",
        complete_normalized_content=content,
        source_units=[
            SourceUnit(
                unit_id=f"formula-sheet-{marker}",
                unit_type="sheet",
                content=content,
                metadata={
                    "content_kind": "table",
                    "table_payload": payload,
                    "sheet_name": "Calculations",
                },
                citation_locator="Sheet Calculations",
            )
        ],
        table_metadata={"formula_policy": payload["formula_policy"]},
    )


def _cleanup_records(
    *,
    user_ids: tuple[UUID, ...],
    result: IndexingResult | None,
) -> None:
    with database_transaction() as connection:
        if result is None:
            for user_id in user_ids:
                connection.execute(
                    "DELETE FROM users WHERE user_id = %s",
                    (user_id,),
                )
            return

        source_rows = connection.execute(
            """
            SELECT DISTINCT source_unit_id
            FROM document_units
            WHERE canonical_document_id = %s
            """,
            (result.canonical_document_id,),
        ).fetchall()
        source_unit_ids = [
            row["source_unit_id"]
            for row in source_rows
        ]

        for user_id in user_ids:
            connection.execute(
                "DELETE FROM users WHERE user_id = %s",
                (user_id,),
            )

        connection.execute(
            """
            DELETE FROM audit_events
            WHERE canonical_document_id = %s
            """,
            (result.canonical_document_id,),
        )
        connection.execute(
            """
            DELETE FROM canonical_documents
            WHERE canonical_document_id = %s
            """,
            (result.canonical_document_id,),
        )

        if source_unit_ids:
            connection.execute(
                """
                DELETE FROM unit_chunks
                WHERE source_unit_id = ANY(%s::uuid[])
                """,
                (source_unit_ids,),
            )
            connection.execute(
                """
                DELETE FROM source_units
                WHERE source_unit_id = ANY(%s::uuid[])
                """,
                (source_unit_ids,),
            )

        if result.canonical_chunk_ids:
            connection.execute(
                """
                DELETE FROM canonical_chunks
                WHERE canonical_chunk_id = ANY(%s::uuid[])
                """,
                (list(result.canonical_chunk_ids),),
            )

        connection.execute(
            """
            DELETE FROM raw_file_objects
            WHERE raw_file_hash = %s
            """,
            (result.raw_file_hash,),
        )


def test_stable_tabular_row_ids_are_repeatable_and_ordinal_sensitive():
    table_id = uuid4()

    first = stable_tabular_row_id(table_id, 0)
    repeated = stable_tabular_row_id(str(table_id), 0)
    second = stable_tabular_row_id(table_id, 1)

    assert first == repeated
    assert first != second


def test_formula_provenance_changes_deterministic_table_identity() -> None:
    marker = "deterministic-formula-contract"
    first = _build_formula_document(marker)
    repeated = _build_formula_document(marker)
    changed = _build_formula_document(
        marker,
        first_formula="=A2*3",
    )

    first_payload = first.source_units[0].metadata["table_payload"]
    repeated_payload = repeated.source_units[0].metadata["table_payload"]
    changed_payload = changed.source_units[0].metadata["table_payload"]

    first_hash = compute_unit_hash(
        unit_kind="sheet",
        normalized_payload={"table_payload": first_payload},
    )
    repeated_hash = compute_unit_hash(
        unit_kind="sheet",
        normalized_payload={"table_payload": repeated_payload},
    )
    changed_hash = compute_unit_hash(
        unit_kind="sheet",
        normalized_payload={"table_payload": changed_payload},
    )

    assert first_hash == repeated_hash
    assert first_hash != changed_hash


@pytest.mark.integration
def test_authorized_table_repository_returns_private_reusable_rows(
    tmp_path: Path,
) -> None:
    _require_local_postgres()

    marker = uuid4().hex
    parsed_document = _build_tabular_document(marker)
    file_bytes = (
        f"well,depth,oil_rate\n"
        f"A-{marker[:8]},1000.0,120.5\n"
        f"B-{marker[:8]},1100.0,135.25"
    ).encode("utf-8")

    user_one = create_simulated_user_session(
        f"tabular-repository-user-one-{marker}"
    )
    user_two = create_simulated_user_session(
        f"tabular-repository-user-two-{marker}"
    )

    first_result: IndexingResult | None = None

    try:
        first_result = index_parsed_document(
            user_id=user_one.user_id,
            session_id=user_one.session_id,
            filename=f"production-{marker}.csv",
            media_type="text/csv",
            file_bytes=file_bytes,
            parsed_document=parsed_document,
            object_store_root=tmp_path,
        )

        summaries = list_authorized_tables(
            user_id=user_one.user_id,
            session_id=user_one.session_id,
            user_file_id=first_result.user_file_id,
        )

        assert len(summaries) == 1
        summary = summaries[0]
        assert summary.filename == f"production-{marker}.csv"
        assert summary.detected_type == "text/csv"
        assert summary.sheet_name == "Production"
        assert summary.row_count == 2
        assert [column.name for column in summary.columns] == [
            "well",
            "depth",
            "oil_rate",
        ]
        assert [column.unit for column in summary.columns] == [
            None,
            "m",
            "bbl/day",
        ]

        table = load_authorized_table(
            user_id=user_one.user_id,
            session_id=user_one.session_id,
            user_file_id=first_result.user_file_id,
            table_id=summary.table_id,
        )
        repeated = load_authorized_table(
            user_id=user_one.user_id,
            session_id=user_one.session_id,
            user_file_id=first_result.user_file_id,
            table_id=summary.table_id,
        )

        assert table.table_id == summary.table_id
        assert table.canonical_table_id == summary.canonical_table_id
        assert table.citation_locator["citation"] == (
            "Sheet - Production"
        )
        assert len(table.rows) == 2
        assert table.rows[0].row_number == 1
        assert table.rows[0].values["depth"] == 1000.0
        assert table.rows[1].values["oil_rate"] == 135.25
        assert [row.row_id for row in table.rows] == [
            row.row_id
            for row in repeated.rows
        ]

        # User 2 cannot use User 1's file and table identifiers.
        assert list_authorized_tables(
            user_id=user_two.user_id,
            session_id=user_two.session_id,
            user_file_id=first_result.user_file_id,
        ) == ()

        with pytest.raises(TabularAuthorizationError):
            load_authorized_table(
                user_id=user_two.user_id,
                session_id=user_two.session_id,
                user_file_id=first_result.user_file_id,
                table_id=summary.table_id,
            )

        second_result = index_parsed_document(
            user_id=user_two.user_id,
            session_id=user_two.session_id,
            filename=f"second-owner-{marker}.csv",
            media_type="text/csv",
            file_bytes=file_bytes,
            parsed_document=parsed_document,
            object_store_root=tmp_path,
        )

        second_summaries = list_authorized_tables(
            user_id=user_two.user_id,
            session_id=user_two.session_id,
            user_file_id=second_result.user_file_id,
        )
        assert len(second_summaries) == 1

        second_table = load_authorized_table(
            user_id=user_two.user_id,
            session_id=user_two.session_id,
            user_file_id=second_result.user_file_id,
            table_id=second_summaries[0].table_id,
        )

        assert second_result.duplicate_kind == "exact_file_reuse"
        assert first_result.user_file_id != second_result.user_file_id
        assert second_table.canonical_table_id == (
            table.canonical_table_id
        )
        assert [row.row_id for row in second_table.rows] == [
            row.row_id
            for row in table.rows
        ]
        assert second_table.filename == (
            f"second-owner-{marker}.csv"
        )

    finally:
        _cleanup_records(
            user_ids=(user_one.user_id, user_two.user_id),
            result=first_result,
        )


@pytest.mark.integration
def test_formula_provenance_survives_authorized_storage_round_trip(
    tmp_path,
) -> None:
    _require_local_postgres()

    marker = uuid4().hex
    parsed_document = _build_formula_document(marker)
    user_session = create_simulated_user_session(
        display_name=f"formula-user-{marker}"
    )
    other_user_session = create_simulated_user_session(
        display_name=f"formula-other-user-{marker}"
    )
    result: IndexingResult | None = None
    other_result: IndexingResult | None = None

    try:
        result = index_parsed_document(
            user_id=user_session.user_id,
            session_id=user_session.session_id,
            filename="formula_provenance.xlsx",
            file_bytes=f"formula-bytes-{marker}".encode("utf-8"),
            media_type=(
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            ),
            parsed_document=parsed_document,
            object_store_root=tmp_path / "objects",
        )

        summaries = list_authorized_tables(
            user_id=user_session.user_id,
            session_id=user_session.session_id,
            user_file_id=result.user_file_id,
        )
        assert len(summaries) == 1
        assert summaries[0].formula_cell_count == 2

        table = load_authorized_table(
            user_id=user_session.user_id,
            session_id=user_session.session_id,
            user_file_id=result.user_file_id,
            table_id=summaries[0].table_id,
        )

        cached, unresolved = table.formula_cells

        assert cached.coordinate == "B2"
        assert cached.physical_row == 2
        assert cached.normalized_column_name == "result"
        assert cached.expression == "=A2*2"
        # The persisted input used the supported cached_value alias.
        assert cached.cached_displayed_value == 20
        assert cached.displayed_value_available is True

        assert unresolved.coordinate == "B3"
        assert unresolved.physical_row == 3
        assert unresolved.normalized_column_name == "result"
        assert unresolved.expression == "=A3*2"
        assert unresolved.cached_displayed_value is None
        assert unresolved.displayed_value_available is False

        assert table.rows[1].values["Result"] is None
        assert table.formula_policy == {
            "execute_formulas": False,
            "value_source": "cached_displayed_value",
            "missing_cached_value_behavior": "reject_calculation",
            "policy_version": "1.0",
        }

        assert list_authorized_tables(
            user_id=other_user_session.user_id,
            session_id=other_user_session.session_id,
            user_file_id=result.user_file_id,
        ) == ()

        with pytest.raises(TabularAuthorizationError):
            load_authorized_table(
                user_id=other_user_session.user_id,
                session_id=other_user_session.session_id,
                user_file_id=result.user_file_id,
                table_id=summaries[0].table_id,
            )

        other_result = index_parsed_document(
            user_id=other_user_session.user_id,
            session_id=other_user_session.session_id,
            filename="formula_provenance_copy.xlsx",
            file_bytes=f"formula-bytes-{marker}".encode("utf-8"),
            media_type=(
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            ),
            parsed_document=parsed_document,
            object_store_root=tmp_path / "objects",
        )
        other_summaries = list_authorized_tables(
            user_id=other_user_session.user_id,
            session_id=other_user_session.session_id,
            user_file_id=other_result.user_file_id,
        )
        other_table = load_authorized_table(
            user_id=other_user_session.user_id,
            session_id=other_user_session.session_id,
            user_file_id=other_result.user_file_id,
            table_id=other_summaries[0].table_id,
        )

        assert other_result.duplicate_kind == "exact_file_reuse"
        assert other_table.canonical_table_id == table.canonical_table_id
        assert other_table.formula_cells == table.formula_cells
        assert other_table.formula_policy == table.formula_policy
        assert [row.row_id for row in other_table.rows] == [
            row.row_id for row in table.rows
        ]
    finally:
        _cleanup_records(
            user_ids=(
                user_session.user_id,
                other_user_session.user_id,
            ),
            result=result,
        )
