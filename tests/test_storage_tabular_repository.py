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
