"""Registry-to-storage integration tests for supported non-PDF formats."""

from __future__ import annotations

import os
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from app.contracts import ParsedDocument
from app.ingestion.registry import registry
from app.storage.database import (
    close_pool,
    database_connection,
    database_transaction,
)
from app.storage.indexing import (
    IndexingResult,
    create_simulated_user_session,
    index_parsed_document,
)
from app.storage.tabular_repository import (
    list_authorized_tables,
    load_authorized_table,
)


FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures"


def _require_local_postgres() -> None:
    if os.getenv("RUN_POSTGRES_TESTS") != "1":
        pytest.skip("Set RUN_POSTGRES_TESTS=1 to run PostgreSQL tests")


@pytest.fixture(autouse=True)
def _close_database_pool_after_test():
    close_pool()
    yield
    close_pool()


def _cleanup_test_records(
    *,
    user_id: UUID,
    result: IndexingResult | None,
) -> None:
    with database_transaction() as connection:
        if result is None:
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
        source_unit_ids = [row["source_unit_id"] for row in source_rows]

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

        if result.canonical_chunk_ids:
            connection.execute(
                """
                DELETE FROM canonical_chunks
                WHERE canonical_chunk_id = ANY(%s::uuid[])
                """,
                (list(result.canonical_chunk_ids),),
            )

        if source_unit_ids:
            connection.execute(
                """
                DELETE FROM source_units
                WHERE source_unit_id = ANY(%s::uuid[])
                """,
                (source_unit_ids,),
            )

        connection.execute(
            """
            DELETE FROM raw_file_objects
            WHERE raw_file_hash = %s
            """,
            (result.raw_file_hash,),
        )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("fixture_name", "media_type", "expect_structured_tables"),
    [
        ("valid_document.html", "text/html", False),
        ("valid_report.xml", "application/xml", False),
        ("valid_table.csv", "text/csv", True),
        (
            "i3_excel_calculations.xlsx",
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet",
            True,
        ),
        ("valid_log.las", "application/vnd.las", True),
    ],
    ids=["html", "xml", "csv", "xlsx", "las"],
)
def test_registry_parser_output_can_be_indexed(
    fixture_name: str,
    media_type: str,
    expect_structured_tables: bool,
    tmp_path: Path,
) -> None:
    """The global registry must produce storage-compatible documents."""

    _require_local_postgres()
    fixture_path = FIXTURE_ROOT / fixture_name
    assert fixture_path.is_file(), f"Missing fixture: {fixture_path}"

    file_bytes = fixture_path.read_bytes()
    parsed_document: ParsedDocument = registry.parse_file(
        file_bytes,
        fixture_name,
    )

    assert parsed_document.source_units
    assert parsed_document.complete_normalized_content.strip()

    structured_source_units = [
        unit
        for unit in parsed_document.source_units
        if "table_payload" in unit.metadata
    ]

    if expect_structured_tables:
        assert structured_source_units
        for unit in structured_source_units:
            assert unit.metadata.get("content_kind") == "table"
            payload = unit.metadata["table_payload"]
            assert isinstance(payload, dict)
            assert payload.get("columns")
            assert isinstance(payload.get("rows"), list)

    marker = uuid4().hex
    user_session = create_simulated_user_session(
        f"registry-handoff-{marker}"
    )
    result: IndexingResult | None = None

    try:
        result = index_parsed_document(
            user_id=user_session.user_id,
            session_id=user_session.session_id,
            filename=fixture_name,
            media_type=media_type,
            file_bytes=file_bytes,
            parsed_document=parsed_document,
            object_store_root=tmp_path,
        )

        assert result.duplicate_kind in {
            "new",
            "exact_file_reuse",
            "normalized_document_reuse",
        }
        assert (
            result.statistics.new_units
            + result.statistics.reused_units
        ) == len(
            parsed_document.source_units
        )
        assert (
            result.statistics.new_chunks
            + result.statistics.reused_chunks
        ) > 0
        assert result.canonical_chunk_ids
        assert set(result.claimed_embedding_chunk_ids).issubset(
            set(result.canonical_chunk_ids)
        )

        with database_connection() as connection:
            row = connection.execute(
                """
                SELECT
                    files.user_id,
                    files.status,
                    manifest.session_id,
                    COUNT(units.source_unit_id) AS occurrence_count,
                    COUNT(units.source_unit_id) FILTER (
                        WHERE units.normalized_payload ? 'table_payload'
                    ) AS structured_count
                FROM user_files AS files
                INNER JOIN session_manifest_entries AS manifest
                    ON manifest.user_file_id = files.user_file_id
                   AND manifest.user_id = files.user_id
                INNER JOIN document_units AS occurrences
                    ON occurrences.canonical_document_id =
                       files.canonical_document_id
                INNER JOIN source_units AS units
                    ON units.source_unit_id = occurrences.source_unit_id
                WHERE files.user_file_id = %s
                GROUP BY
                    files.user_id,
                    files.status,
                    manifest.session_id
                """,
                (result.user_file_id,),
            ).fetchone()

        assert row is not None
        assert row["user_id"] == user_session.user_id
        assert row["session_id"] == user_session.session_id
        assert row["status"] == "ready"
        assert row["occurrence_count"] == len(
            parsed_document.source_units
        )
        assert row["structured_count"] == len(
            structured_source_units
        )

        if expect_structured_tables:
            summaries = list_authorized_tables(
                user_id=user_session.user_id,
                session_id=user_session.session_id,
                user_file_id=result.user_file_id,
            )
            assert len(summaries) == len(structured_source_units)

            for summary in summaries:
                first = load_authorized_table(
                    user_id=user_session.user_id,
                    session_id=user_session.session_id,
                    user_file_id=result.user_file_id,
                    table_id=summary.table_id,
                )
                repeated = load_authorized_table(
                    user_id=user_session.user_id,
                    session_id=user_session.session_id,
                    user_file_id=result.user_file_id,
                    table_id=summary.table_id,
                )
                assert [row.row_id for row in first.rows] == [
                    row.row_id for row in repeated.rows
                ]
    finally:
        _cleanup_test_records(
            user_id=user_session.user_id,
            result=result,
        )
