"""Intern 4 acceptance tests for canonical reuse and concurrency."""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Sequence
from uuid import UUID, uuid4

import pytest

from app.contracts import ParsedDocument, SourceUnit
from app.storage.database import database_transaction
from app.storage.embeddings import (
    claim_missing_embedding_tasks,
    ensure_embedding_model,
)
from app.storage.indexing import (
    IndexingResult,
    create_simulated_user_session,
    index_parsed_document,
)


def _require_local_postgres() -> None:
    if os.getenv("RUN_POSTGRES_TESTS") != "1":
        pytest.skip("Set RUN_POSTGRES_TESTS=1 to run PostgreSQL tests")


def _equivalent_document(marker: str) -> ParsedDocument:
    """Return the same normalized document with a different external ID."""

    return ParsedDocument(
        document_id=f"normalized-reuse-{marker}",
        detected_type="application/pdf",
        parser_version="pytest-normalized-reuse-v1",
        complete_normalized_content="Quarterly revenue was 100.",
        source_units=[
            SourceUnit(
                unit_id=f"page-{marker}",
                unit_type="page",
                content="Quarterly revenue was 100.",
                metadata={"page_number": 1},
                citation_locator="Page 1",
            )
        ],
    )


def _cleanup_indexing_results(
    *,
    user_ids: Sequence[UUID],
    results: Sequence[IndexingResult],
) -> None:
    document_ids = tuple(
        dict.fromkeys(result.canonical_document_id for result in results)
    )
    chunk_ids = tuple(
        dict.fromkeys(
            chunk_id
            for result in results
            for chunk_id in result.canonical_chunk_ids
        )
    )
    raw_hashes = tuple(
        dict.fromkeys(result.raw_file_hash for result in results)
    )

    with database_transaction() as connection:
        source_rows = connection.execute(
            """
            SELECT DISTINCT source_unit_id
            FROM document_units
            WHERE canonical_document_id = ANY(%s::uuid[])
            """,
            (list(document_ids),),
        ).fetchall()
        source_unit_ids = [row["source_unit_id"] for row in source_rows]

        connection.execute(
            "DELETE FROM users WHERE user_id = ANY(%s::uuid[])",
            (list(user_ids),),
        )
        connection.execute(
            """
            DELETE FROM audit_events
            WHERE canonical_document_id = ANY(%s::uuid[])
            """,
            (list(document_ids),),
        )
        connection.execute(
            """
            DELETE FROM raw_file_objects
            WHERE raw_file_hash = ANY(%s::text[])
            """,
            (list(raw_hashes),),
        )
        connection.execute(
            """
            DELETE FROM canonical_documents
            WHERE canonical_document_id = ANY(%s::uuid[])
            """,
            (list(document_ids),),
        )

        if source_unit_ids:
            connection.execute(
                """
                DELETE FROM unit_chunks
                WHERE source_unit_id = ANY(%s::uuid[])
                """,
                (source_unit_ids,),
            )

        if chunk_ids:
            connection.execute(
                """
                DELETE FROM canonical_chunks
                WHERE canonical_chunk_id = ANY(%s::uuid[])
                """,
                (list(chunk_ids),),
            )

        if source_unit_ids:
            connection.execute(
                """
                DELETE FROM source_units
                WHERE source_unit_id = ANY(%s::uuid[])
                """,
                (source_unit_ids,),
            )


@pytest.mark.integration
def test_different_raw_files_reuse_normalized_document(
    tmp_path: Path,
) -> None:
    """I4-U02: different bytes reuse one normalized document."""

    _require_local_postgres()
    marker = uuid4().hex
    first_session = create_simulated_user_session(
        f"normalized-owner-a-{marker}"
    )
    second_session = create_simulated_user_session(
        f"normalized-owner-b-{marker}"
    )
    first_result: IndexingResult | None = None
    second_result: IndexingResult | None = None

    try:
        first_result = index_parsed_document(
            user_id=first_session.user_id,
            session_id=first_session.session_id,
            filename="formatted-a.pdf",
            media_type="application/pdf",
            file_bytes=f"raw-format-a-{marker}".encode(),
            parsed_document=_equivalent_document(f"a-{marker}"),
            object_store_root=tmp_path,
        )
        second_result = index_parsed_document(
            user_id=second_session.user_id,
            session_id=second_session.session_id,
            filename="formatted-b.pdf",
            media_type="application/pdf",
            file_bytes=f"raw-format-b-{marker}".encode(),
            parsed_document=_equivalent_document(f"b-{marker}"),
            object_store_root=tmp_path,
        )

        assert first_result.raw_file_hash != second_result.raw_file_hash
        assert (
            first_result.canonical_document_id
            == second_result.canonical_document_id
        )
        assert first_result.user_file_id != second_result.user_file_id
        assert first_result.duplicate_kind == "new"
        assert second_result.duplicate_kind == "normalized_document_reuse"
        assert second_result.statistics.raw_file_reused is False
        assert second_result.statistics.canonical_document_reused is True
        assert second_result.claimed_embedding_chunk_ids == ()

        with database_transaction() as connection:
            counts = connection.execute(
                """
                SELECT
                    (
                        SELECT COUNT(*)
                        FROM canonical_documents
                        WHERE canonical_document_id = %s
                    ) AS document_count,
                    (
                        SELECT COUNT(*)
                        FROM user_files
                        WHERE canonical_document_id = %s
                    ) AS ownership_count,
                    (
                        SELECT COUNT(*)
                        FROM chunk_embeddings
                        WHERE canonical_chunk_id = ANY(%s::uuid[])
                          AND embedding_model_id = %s
                    ) AS embedding_count
                """,
                (
                    first_result.canonical_document_id,
                    first_result.canonical_document_id,
                    list(first_result.canonical_chunk_ids),
                    first_result.embedding_model_id,
                ),
            ).fetchone()

        assert counts is not None
        assert counts["document_count"] == 1
        assert counts["ownership_count"] == 2
        assert counts["embedding_count"] == len(
            first_result.canonical_chunk_ids
        )

    finally:
        available_results = [
            result
            for result in (first_result, second_result)
            if result is not None
        ]
        if available_results:
            _cleanup_indexing_results(
                user_ids=[first_session.user_id, second_session.user_id],
                results=available_results,
            )
        else:
            with database_transaction() as connection:
                connection.execute(
                    "DELETE FROM users WHERE user_id = ANY(%s::uuid[])",
                    ([first_session.user_id, second_session.user_id],),
                )


@pytest.mark.integration
def test_concurrent_embedding_claim_creates_one_row() -> None:
    """I4-U04: concurrent claims create one chunk/model row."""

    _require_local_postgres()
    unique_text = f"concurrent-embedding-{uuid4().hex}"
    chunk_hash = hashlib.sha256(unique_text.encode("utf-8")).hexdigest()

    with database_transaction() as connection:
        chunk_row = connection.execute(
            """
            INSERT INTO canonical_chunks (
                chunk_hash,
                chunking_profile_id,
                content_kind,
                normalized_text
            )
            VALUES (%s, %s, 'text', %s)
            RETURNING canonical_chunk_id
            """,
            (chunk_hash, "pytest-concurrent-embedding-v1", unique_text),
        ).fetchone()
        assert chunk_row is not None
        chunk_id = chunk_row["canonical_chunk_id"]
        embedding_model_id = ensure_embedding_model(connection)

    start_barrier = Barrier(2)

    def claim_once() -> int:
        start_barrier.wait(timeout=10)
        with database_transaction() as connection:
            tasks = claim_missing_embedding_tasks(
                connection,
                canonical_chunk_ids=[chunk_id],
                embedding_model_id=embedding_model_id,
            )
            return len(tasks)

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            claimed_counts = list(
                executor.map(lambda _: claim_once(), range(2))
            )

        assert sorted(claimed_counts) == [0, 1]

        with database_transaction() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*) AS row_count, MIN(status) AS status
                FROM chunk_embeddings
                WHERE canonical_chunk_id = %s
                  AND embedding_model_id = %s
                """,
                (chunk_id, embedding_model_id),
            ).fetchone()

        assert row is not None
        assert row["row_count"] == 1
        assert row["status"] == "pending"

    finally:
        with database_transaction() as connection:
            connection.execute(
                """
                DELETE FROM canonical_chunks
                WHERE canonical_chunk_id = %s
                """,
                (chunk_id,),
            )
