"""Real Ollama-to-pgvector embedding smoke test."""

from __future__ import annotations

import os
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from app.config import settings
from app.contracts import ParsedDocument, SourceUnit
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


def _require_real_services() -> None:
    """Run only when PostgreSQL and Ollama tests are enabled."""

    if os.getenv("RUN_POSTGRES_TESTS") != "1":
        pytest.skip(
            "Set RUN_POSTGRES_TESTS=1 to run PostgreSQL tests"
        )

    if os.getenv("RUN_OLLAMA_TESTS") != "1":
        pytest.skip(
            "Set RUN_OLLAMA_TESTS=1 to run real Ollama tests"
        )


@pytest.fixture(autouse=True)
def _close_database_pool_after_test():
    """Prevent database connections leaking between tests."""

    close_pool()
    yield
    close_pool()


def _cleanup_test_records(
    *,
    user_id: UUID,
    result: IndexingResult | None,
) -> None:
    """Remove records created by the real embedding test."""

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

        # Deletes sessions, manifests, and user_files ownership.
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

        # Deletes document_units through ON DELETE CASCADE.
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
            # Deleting canonical chunks also deletes their
            # chunk_embeddings rows through ON DELETE CASCADE.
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
@pytest.mark.slow
def test_real_nomic_embedding_is_stored_in_pgvector(
    tmp_path: Path,
) -> None:
    """Index one chunk, embed it with Ollama, and verify pgvector."""

    _require_real_services()

    marker = uuid4().hex
    content = (
        "Real Nomic Ollama to PostgreSQL pgvector "
        f"integration test {marker}"
    )

    parsed_document = ParsedDocument(
        document_id=f"ollama-document-{marker}",
        detected_type="application/pdf",
        parser_version="ollama-storage-test-v1",
        complete_normalized_content=content,
        source_units=[
            SourceUnit(
                unit_id=f"ollama-page-{marker}",
                unit_type="page",
                content=content,
                metadata={"page_number": 1},
                citation_locator="Page 1",
            )
        ],
        table_metadata={},
        warnings=[],
    )

    user_session = create_simulated_user_session(
        f"ollama-storage-user-{marker}"
    )
    indexing_result: IndexingResult | None = None

    try:
        indexing_result = index_parsed_document(
            user_id=user_session.user_id,
            session_id=user_session.session_id,
            filename=f"ollama-storage-{marker}.pdf",
            media_type="application/pdf",
            file_bytes=(
                f"%PDF-1.4\nReal embedding test {marker}"
            ).encode("utf-8"),
            parsed_document=parsed_document,
            object_store_root=tmp_path,
        )

        assert len(indexing_result.canonical_chunk_ids) == 1
        assert (
            indexing_result.claimed_embedding_chunk_ids
            == indexing_result.canonical_chunk_ids
        )

        with database_connection() as connection:
            pending_row = connection.execute(
                """
                SELECT status, embedding
                FROM chunk_embeddings
                WHERE canonical_chunk_id = %s
                  AND embedding_model_id = %s
                """,
                (
                    indexing_result.canonical_chunk_ids[0],
                    indexing_result.embedding_model_id,
                ),
            ).fetchone()

        assert pending_row is not None
        assert pending_row["status"] == "pending"
        assert pending_row["embedding"] is None

        embedding_result = embed_claimed_chunk_ids(
            embedding_model_id=(
                indexing_result.embedding_model_id
            ),
            canonical_chunk_ids=(
                indexing_result.claimed_embedding_chunk_ids
            ),
        )

        assert (
            embedding_result.ready_chunk_ids
            == indexing_result.canonical_chunk_ids
        )
        assert embedding_result.failed_chunk_ids == ()

        with database_connection() as connection:
            stored_row = connection.execute(
                """
                SELECT
                    embeddings.status,
                    vector_dims(embeddings.embedding)
                        AS vector_dimension,
                    embeddings.embedding IS NOT NULL
                        AS has_embedding,
                    models.model_name,
                    models.dimension AS configured_dimension
                FROM chunk_embeddings AS embeddings
                INNER JOIN embedding_models AS models
                    ON models.embedding_model_id
                     = embeddings.embedding_model_id
                WHERE embeddings.canonical_chunk_id = %s
                  AND embeddings.embedding_model_id = %s
                """,
                (
                    indexing_result.canonical_chunk_ids[0],
                    indexing_result.embedding_model_id,
                ),
            ).fetchone()

        assert stored_row is not None
        assert stored_row["status"] == "ready"
        assert stored_row["has_embedding"] is True
        assert stored_row["vector_dimension"] == 768
        assert stored_row["configured_dimension"] == 768
        assert stored_row["model_name"] == settings.EMBEDDING_MODEL

    finally:
        _cleanup_test_records(
            user_id=user_session.user_id,
            result=indexing_result,
        )
