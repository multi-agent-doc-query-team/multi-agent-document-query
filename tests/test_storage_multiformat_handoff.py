"""Intern 4 integration tests for available non-PDF parser handoffs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable
from uuid import UUID, uuid4

import pytest

from app.contracts import ParsedDocument
from app.ingestion.html_xml import HTMLParser, XMLParser
from app.ingestion.tabular import TabularParser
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


ParserFactory = Callable[[], object]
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
    ("fixture_name", "parser_factory", "media_type"),
    [
        ("valid_document.html", HTMLParser, "text/html"),
        ("valid_report.xml", XMLParser, "application/xml"),
        ("valid_log.las", TabularParser, "application/vnd.las"),
    ],
    ids=["html", "xml", "las"],
)
def test_available_parser_output_can_be_indexed(
    fixture_name: str,
    parser_factory: ParserFactory,
    media_type: str,
    tmp_path: Path,
) -> None:
    """Interns 1/3 parser output satisfies Intern 4 storage contract."""

    _require_local_postgres()
    fixture_path = FIXTURE_ROOT / fixture_name
    assert fixture_path.is_file(), f"Missing fixture: {fixture_path}"

    file_bytes = fixture_path.read_bytes()
    parser = parser_factory()
    parsed_document: ParsedDocument = parser.parse(
        file_bytes,
        fixture_name,
    )

    assert parsed_document.source_units
    assert parsed_document.complete_normalized_content.strip()

    marker = uuid4().hex
    user_session = create_simulated_user_session(
        f"multiformat-handoff-{marker}"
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

        assert result.duplicate_kind == "new"
        assert result.statistics.new_units == len(
            parsed_document.source_units
        )
        assert result.statistics.reused_units == 0
        assert result.statistics.new_chunks > 0
        assert result.statistics.reused_chunks == 0
        assert result.canonical_chunk_ids
        assert (
            result.claimed_embedding_chunk_ids
            == result.canonical_chunk_ids
        )

        with database_connection() as connection:
            row = connection.execute(
                """
                SELECT
                    uf.user_id,
                    uf.status,
                    manifest.session_id,
                    (
                        SELECT COUNT(*)
                        FROM document_units
                        WHERE canonical_document_id =
                            uf.canonical_document_id
                    ) AS occurrence_count
                FROM user_files AS uf
                INNER JOIN session_manifest_entries AS manifest
                    ON manifest.user_file_id = uf.user_file_id
                   AND manifest.user_id = uf.user_id
                WHERE uf.user_file_id = %s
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

    finally:
        _cleanup_test_records(
            user_id=user_session.user_id,
            result=result,
        )
