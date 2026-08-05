"""Integration test for the parser-to-storage handoff."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

import pytest

from app.ingestion.documents import PDFParser
from app.ingestion.registry import ParserRegistry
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


def _require_local_postgres() -> None:
    """Skip this test unless PostgreSQL tests are enabled."""

    if os.getenv("RUN_POSTGRES_TESTS") != "1":
        pytest.skip(
            "Set RUN_POSTGRES_TESTS=1 to run PostgreSQL tests"
        )


@pytest.fixture(autouse=True)
def _close_database_pool_after_test():
    """Prevent the connection pool from leaking between tests."""

    close_pool()
    yield
    close_pool()


def _cleanup_test_records(
    *,
    user_id: UUID,
    result: IndexingResult | None,
) -> None:
    """Remove database records created by this test."""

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

        source_unit_ids = [
            row["source_unit_id"]
            for row in source_rows
        ]

        # Deleting the user removes their sessions, manifests,
        # and private user_files ownership rows.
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

        # This also removes document_units through ON DELETE CASCADE.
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


@pytest.mark.integration
@patch("app.ingestion.documents.fitz.open")
def test_pdf_parser_output_can_be_indexed_transactionally(
    mock_fitz_open: MagicMock,
    tmp_path: Path,
) -> None:
    """A real parser contract should pass into canonical storage."""

    _require_local_postgres()

    marker = uuid4().hex
    page_text = f"Parser handoff integration content {marker}"
    file_bytes = (
        f"%PDF-1.4\nStorage integration test {marker}"
    ).encode("utf-8")

    # Simulate one PDF page while still exercising the real PDFParser.
    mock_page = MagicMock()
    mock_page.get_text.return_value = page_text
    mock_page.find_tables.return_value = []

    mock_document = MagicMock()
    mock_document.__len__.return_value = 1
    mock_document.__getitem__.return_value = mock_page
    mock_fitz_open.return_value = mock_document

    # Use an isolated registry so another test cannot replace
    # the global PDF adapter.
    parser_registry = ParserRegistry()
    parser_registry.register_adapter(
        "application/pdf",
        PDFParser(),
    )

    parsed_document = parser_registry.parse_file(
        file_bytes,
        f"handoff-{marker}.pdf",
    )

    assert parsed_document.detected_type == "application/pdf"
    assert parsed_document.parser_version == "pymupdf-1.0"
    assert len(parsed_document.source_units) == 1
    assert parsed_document.source_units[0].content == page_text
    assert (
        parsed_document.source_units[0].citation_locator
        == "Page 1"
    )

    user_session = create_simulated_user_session(
        f"parser-handoff-{marker}"
    )
    result: IndexingResult | None = None

    try:
        result = index_parsed_document(
            user_id=user_session.user_id,
            session_id=user_session.session_id,
            filename=f"handoff-{marker}.pdf",
            media_type="application/pdf",
            file_bytes=file_bytes,
            parsed_document=parsed_document,
            object_store_root=tmp_path,
        )

        assert result.duplicate_kind == "new"
        assert result.statistics.new_units == 1
        assert result.statistics.reused_units == 0
        assert result.statistics.new_chunks == 1
        assert result.statistics.reused_chunks == 0

        assert len(result.canonical_chunk_ids) == 1
        assert (
            result.claimed_embedding_chunk_ids
            == result.canonical_chunk_ids
        )

        with database_connection() as connection:
            ownership_row = connection.execute(
                """
                SELECT
                    uf.user_id,
                    uf.canonical_document_id,
                    uf.status,
                    manifest.session_id
                FROM user_files AS uf
                INNER JOIN session_manifest_entries AS manifest
                    ON manifest.user_file_id = uf.user_file_id
                   AND manifest.user_id = uf.user_id
                WHERE uf.user_file_id = %s
                """,
                (result.user_file_id,),
            ).fetchone()

            occurrence_row = connection.execute(
                """
                SELECT
                    COUNT(*) AS occurrence_count,
                    MIN(display_label) AS citation_label
                FROM document_units
                WHERE canonical_document_id = %s
                """,
                (result.canonical_document_id,),
            ).fetchone()

            embedding_row = connection.execute(
                """
                SELECT
                    COUNT(*) AS embedding_count,
                    COUNT(*) FILTER (
                        WHERE status = 'pending'
                    ) AS pending_count
                FROM chunk_embeddings
                WHERE canonical_chunk_id = ANY(%s::uuid[])
                  AND embedding_model_id = %s
                """,
                (
                    list(result.canonical_chunk_ids),
                    result.embedding_model_id,
                ),
            ).fetchone()

        assert ownership_row is not None
        assert ownership_row["user_id"] == user_session.user_id
        assert (
            ownership_row["canonical_document_id"]
            == result.canonical_document_id
        )
        assert ownership_row["session_id"] == user_session.session_id
        assert ownership_row["status"] == "ready"

        assert occurrence_row is not None
        assert occurrence_row["occurrence_count"] == 1
        assert occurrence_row["citation_label"] == "Page 1"

        assert embedding_row is not None
        assert embedding_row["embedding_count"] == 1
        assert embedding_row["pending_count"] == 1

    finally:
        _cleanup_test_records(
            user_id=user_session.user_id,
            result=result,
        )
