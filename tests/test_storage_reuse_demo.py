"""Ten-page/eleven-page canonical reuse demonstration.

This test proves exact cross-user reuse, page-level partial reuse, private
ownership, and one embedding per canonical chunk/model pair.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence
from uuid import UUID

import pytest

from app.ingestion.documents import PDFParser
from app.storage.database import (
    close_pool,
    database_connection,
    database_transaction,
)
from app.storage.embeddings import embed_claimed_chunk_ids
from app.storage.indexing import (
    IndexingResult,
    create_simulated_user_session,
    index_parsed_document,
)


FIXTURE_DIR = Path(__file__).parent / "fixtures"
PDF_10 = FIXTURE_DIR / "i4_reuse_10_pages.pdf"
PDF_11 = FIXTURE_DIR / "i4_reuse_11_pages.pdf"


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


def _fake_embeddings(
    texts: Sequence[str],
) -> list[list[float]]:
    """Return valid deterministic 768-dimensional test vectors."""

    vectors: list[list[float]] = []

    for index, _text in enumerate(texts, start=1):
        vector = [0.0] * 768
        vector[(index - 1) % 768] = float(index)
        vectors.append(vector)

    return vectors


def _cleanup_demo_records(
    *,
    user_ids: Sequence[UUID],
    results: Sequence[IndexingResult],
) -> None:
    """Remove every ownership and canonical row created by the demo."""

    document_ids = list(
        dict.fromkeys(
            result.canonical_document_id
            for result in results
        )
    )
    chunk_ids = list(
        dict.fromkeys(
            chunk_id
            for result in results
            for chunk_id in result.canonical_chunk_ids
        )
    )
    raw_hashes = list(
        dict.fromkeys(result.raw_file_hash for result in results)
    )

    with database_transaction() as connection:
        source_unit_ids: list[UUID] = []

        if document_ids:
            source_rows = connection.execute(
                """
                SELECT DISTINCT source_unit_id
                FROM document_units
                WHERE canonical_document_id = ANY(%s::uuid[])
                """,
                (document_ids,),
            ).fetchall()
            source_unit_ids = [
                row["source_unit_id"]
                for row in source_rows
            ]

        if user_ids:
            connection.execute(
                "DELETE FROM users WHERE user_id = ANY(%s::uuid[])",
                (list(user_ids),),
            )

        if document_ids:
            connection.execute(
                """
                DELETE FROM audit_events
                WHERE canonical_document_id = ANY(%s::uuid[])
                """,
                (document_ids,),
            )
            connection.execute(
                """
                DELETE FROM canonical_documents
                WHERE canonical_document_id = ANY(%s::uuid[])
                """,
                (document_ids,),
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

        if chunk_ids:
            connection.execute(
                """
                DELETE FROM canonical_chunks
                WHERE canonical_chunk_id = ANY(%s::uuid[])
                """,
                (chunk_ids,),
            )

        if raw_hashes:
            connection.execute(
                """
                DELETE FROM raw_file_objects
                WHERE raw_file_hash = ANY(%s::text[])
                """,
                (raw_hashes,),
            )


@pytest.mark.integration
@pytest.mark.deduplication
def test_ten_page_eleven_page_reuse_demo(
    tmp_path: Path,
) -> None:
    """Only page 11 should create a new unit, chunk, and embedding."""

    _require_local_postgres()

    assert PDF_10.exists(), f"Missing fixture: {PDF_10}"
    assert PDF_11.exists(), f"Missing fixture: {PDF_11}"

    bytes_10 = PDF_10.read_bytes()
    bytes_11 = PDF_11.read_bytes()

    parser = PDFParser()
    parsed_10 = parser.parse(bytes_10, PDF_10.name)
    parsed_11 = parser.parse(bytes_11, PDF_11.name)

    assert len(parsed_10.source_units) == 10
    assert len(parsed_11.source_units) == 11

    shared_content_10 = [
        unit.content
        for unit in parsed_10.source_units
    ]
    shared_content_11 = [
        unit.content
        for unit in parsed_11.source_units[:10]
    ]
    assert shared_content_10 == shared_content_11
    assert (
        "I4-REUSE-PAGE-11"
        in parsed_11.source_units[10].content
    )

    user_a = create_simulated_user_session("reuse-demo-user-a")
    user_b = create_simulated_user_session("reuse-demo-user-b")
    results: list[IndexingResult] = []

    try:
        # User A indexes the original 10-page PDF.
        user_a_10 = index_parsed_document(
            user_id=user_a.user_id,
            session_id=user_a.session_id,
            filename=PDF_10.name,
            media_type="application/pdf",
            file_bytes=bytes_10,
            parsed_document=parsed_10,
            object_store_root=tmp_path,
        )
        results.append(user_a_10)

        assert user_a_10.duplicate_kind == "new"
        assert user_a_10.statistics.new_units == 10
        assert user_a_10.statistics.reused_units == 0
        assert user_a_10.statistics.new_chunks == 10
        assert user_a_10.statistics.reused_chunks == 0
        assert len(user_a_10.claimed_embedding_chunk_ids) == 10

        first_embedding_batch = embed_claimed_chunk_ids(
            embedding_model_id=user_a_10.embedding_model_id,
            canonical_chunk_ids=(
                user_a_10.claimed_embedding_chunk_ids
            ),
            embed_function=_fake_embeddings,
        )
        assert len(first_embedding_batch.ready_chunk_ids) == 10
        assert first_embedding_batch.failed_chunk_ids == ()

        # User B uploads the exact same PDF. Canonical data is reused,
        # but User B receives a separate private ownership row.
        user_b_10 = index_parsed_document(
            user_id=user_b.user_id,
            session_id=user_b.session_id,
            filename="user-b-copy-of-10-pages.pdf",
            media_type="application/pdf",
            file_bytes=bytes_10,
            parsed_document=parsed_10,
            object_store_root=tmp_path,
        )
        results.append(user_b_10)

        assert user_b_10.duplicate_kind == "exact_file_reuse"
        assert (
            user_b_10.canonical_document_id
            == user_a_10.canonical_document_id
        )
        assert user_b_10.user_file_id != user_a_10.user_file_id
        # SQL result ordering is not part of canonical identity.
        assert set(user_b_10.canonical_chunk_ids) == set(
            user_a_10.canonical_chunk_ids
        )
        assert user_b_10.claimed_embedding_chunk_ids == ()

        # User B uploads the 11-page version. The first ten pages are
        # canonical reuse; only page 11 is new.
        user_b_11 = index_parsed_document(
            user_id=user_b.user_id,
            session_id=user_b.session_id,
            filename=PDF_11.name,
            media_type="application/pdf",
            file_bytes=bytes_11,
            parsed_document=parsed_11,
            object_store_root=tmp_path,
        )
        results.append(user_b_11)

        assert user_b_11.duplicate_kind == "partial_content_reuse"
        assert user_b_11.statistics.reused_units == 10
        assert user_b_11.statistics.new_units == 1
        assert user_b_11.statistics.reused_chunks == 10
        assert user_b_11.statistics.new_chunks == 1
        assert len(user_b_11.claimed_embedding_chunk_ids) == 1

        common_chunk_ids = (
            set(user_a_10.canonical_chunk_ids)
            & set(user_b_11.canonical_chunk_ids)
        )
        assert len(common_chunk_ids) == 10

        second_embedding_batch = embed_claimed_chunk_ids(
            embedding_model_id=user_b_11.embedding_model_id,
            canonical_chunk_ids=(
                user_b_11.claimed_embedding_chunk_ids
            ),
            embed_function=_fake_embeddings,
        )
        assert len(second_embedding_batch.ready_chunk_ids) == 1
        assert second_embedding_batch.failed_chunk_ids == ()

        involved_document_ids = [
            user_a_10.canonical_document_id,
            user_b_11.canonical_document_id,
        ]
        all_chunk_ids = list(
            dict.fromkeys(
                [
                    *user_a_10.canonical_chunk_ids,
                    *user_b_11.canonical_chunk_ids,
                ]
            )
        )

        with database_connection() as connection:
            document_count = connection.execute(
                """
                SELECT COUNT(*) AS count
                FROM canonical_documents
                WHERE canonical_document_id = ANY(%s::uuid[])
                """,
                (involved_document_ids,),
            ).fetchone()

            source_count = connection.execute(
                """
                SELECT COUNT(DISTINCT source_unit_id) AS count
                FROM document_units
                WHERE canonical_document_id = ANY(%s::uuid[])
                """,
                (involved_document_ids,),
            ).fetchone()

            chunk_count = connection.execute(
                """
                SELECT COUNT(*) AS count
                FROM canonical_chunks
                WHERE canonical_chunk_id = ANY(%s::uuid[])
                """,
                (all_chunk_ids,),
            ).fetchone()

            embedding_count = connection.execute(
                """
                SELECT
                    COUNT(*) AS count,
                    COUNT(*) FILTER (
                        WHERE status = 'ready'
                    ) AS ready_count
                FROM chunk_embeddings
                WHERE canonical_chunk_id = ANY(%s::uuid[])
                  AND embedding_model_id = %s
                """,
                (
                    all_chunk_ids,
                    user_a_10.embedding_model_id,
                ),
            ).fetchone()

            ownership_rows = connection.execute(
                """
                SELECT user_id, COUNT(*) AS file_count
                FROM user_files
                WHERE canonical_document_id = ANY(%s::uuid[])
                  AND user_id = ANY(%s::uuid[])
                GROUP BY user_id
                """,
                (
                    involved_document_ids,
                    [user_a.user_id, user_b.user_id],
                ),
            ).fetchall()

        assert document_count is not None
        assert document_count["count"] == 2

        assert source_count is not None
        assert source_count["count"] == 11

        assert chunk_count is not None
        assert chunk_count["count"] == 11

        assert embedding_count is not None
        assert embedding_count["count"] == 11
        assert embedding_count["ready_count"] == 11

        ownership_counts = {
            row["user_id"]: row["file_count"]
            for row in ownership_rows
        }
        assert ownership_counts[user_a.user_id] == 1
        assert ownership_counts[user_b.user_id] == 2

    finally:
        _cleanup_demo_records(
            user_ids=[user_a.user_id, user_b.user_id],
            results=results,
        )
