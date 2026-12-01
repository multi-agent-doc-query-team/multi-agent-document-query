"""End-to-end upload service to pgvector embedding integration test."""

from __future__ import annotations

import os
from pathlib import Path
from uuid import UUID, uuid4

import fitz
import pytest

from app.config import settings
from app.contracts import UploadRequest
from app.services import handle_upload
from app.storage.database import (
    close_pool,
    database_connection,
    database_transaction,
)
from app.storage.indexing import create_simulated_user_session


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
    """Prevent pooled connections leaking between tests."""

    close_pool()
    yield
    close_pool()


def _build_pdf_bytes(marker: str) -> bytes:
    """Create a valid one-page PDF with unique searchable content."""

    document = fitz.open()

    try:
        page = document.new_page()
        page.insert_text(
            (72, 90),
            "Intern 4 upload to embedding integration test",
        )
        # Put the uniqueness marker on its own visible line. Appending it to
        # the previous sentence can place the suffix outside the PDF page,
        # causing extraction to normalize different test documents to the
        # same content and making this integration test order-dependent.
        page.insert_text((72, 110), marker)
        return document.tobytes()
    finally:
        document.close()


def _load_storage_summary(user_file_id: UUID):
    """Load ownership and embedding facts for one uploaded file."""

    with database_connection() as connection:
        return connection.execute(
            """
            SELECT
                files.user_file_id,
                files.user_id,
                files.canonical_document_id,
                files.raw_file_hash,
                files.status AS file_status,
                manifest.session_id,
                COUNT(DISTINCT chunks.canonical_chunk_id)
                    AS chunk_count,
                COUNT(DISTINCT embeddings.canonical_chunk_id)
                    FILTER (WHERE embeddings.status = 'ready')
                    AS ready_embedding_count,
                MIN(vector_dims(embeddings.embedding))
                    FILTER (WHERE embeddings.status = 'ready')
                    AS minimum_vector_dimension,
                MAX(vector_dims(embeddings.embedding))
                    FILTER (WHERE embeddings.status = 'ready')
                    AS maximum_vector_dimension,
                MIN(models.model_name)
                    FILTER (WHERE embeddings.status = 'ready')
                    AS model_name
            FROM user_files AS files
            INNER JOIN session_manifest_entries AS manifest
                ON manifest.user_file_id = files.user_file_id
               AND manifest.user_id = files.user_id
            INNER JOIN document_units AS occurrences
                ON occurrences.canonical_document_id
                 = files.canonical_document_id
            INNER JOIN unit_chunks AS mappings
                ON mappings.source_unit_id
                 = occurrences.source_unit_id
            INNER JOIN canonical_chunks AS chunks
                ON chunks.canonical_chunk_id
                 = mappings.canonical_chunk_id
            LEFT JOIN chunk_embeddings AS embeddings
                ON embeddings.canonical_chunk_id
                 = chunks.canonical_chunk_id
            LEFT JOIN embedding_models AS models
                ON models.embedding_model_id
                 = embeddings.embedding_model_id
            WHERE files.user_file_id = %s
            GROUP BY
                files.user_file_id,
                files.user_id,
                files.canonical_document_id,
                files.raw_file_hash,
                files.status,
                manifest.session_id
            """,
            (user_file_id,),
        ).fetchone()


def _cleanup_upload_test(
    *,
    user_ids: tuple[UUID, ...],
    canonical_document_id: UUID | None,
    raw_file_hash: str | None,
) -> None:
    """Remove all database records created by this test."""

    with database_transaction() as connection:
        source_unit_ids: list[UUID] = []
        canonical_chunk_ids: list[UUID] = []

        if canonical_document_id is not None:
            source_rows = connection.execute(
                """
                SELECT DISTINCT source_unit_id
                FROM document_units
                WHERE canonical_document_id = %s
                """,
                (canonical_document_id,),
            ).fetchall()
            source_unit_ids = [
                row["source_unit_id"]
                for row in source_rows
            ]

            chunk_rows = connection.execute(
                """
                SELECT DISTINCT mappings.canonical_chunk_id
                FROM document_units AS occurrences
                INNER JOIN unit_chunks AS mappings
                    ON mappings.source_unit_id
                     = occurrences.source_unit_id
                WHERE occurrences.canonical_document_id = %s
                """,
                (canonical_document_id,),
            ).fetchall()
            canonical_chunk_ids = [
                row["canonical_chunk_id"]
                for row in chunk_rows
            ]

        for user_id in user_ids:
            connection.execute(
                "DELETE FROM users WHERE user_id = %s",
                (user_id,),
            )

        if canonical_document_id is not None:
            connection.execute(
                """
                DELETE FROM audit_events
                WHERE canonical_document_id = %s
                """,
                (canonical_document_id,),
            )
            connection.execute(
                """
                DELETE FROM canonical_documents
                WHERE canonical_document_id = %s
                """,
                (canonical_document_id,),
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

        if canonical_chunk_ids:
            connection.execute(
                """
                DELETE FROM canonical_chunks
                WHERE canonical_chunk_id = ANY(%s::uuid[])
                """,
                (canonical_chunk_ids,),
            )

        if raw_file_hash is not None:
            connection.execute(
                """
                DELETE FROM raw_file_objects
                WHERE raw_file_hash = %s
                """,
                (raw_file_hash,),
            )


@pytest.mark.integration
@pytest.mark.slow
def test_handle_upload_indexes_embeds_and_reuses_across_users(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real upload service should index and embed without leakage."""

    _require_real_services()

    marker = uuid4().hex
    filename = f"service-embedding-{marker}.pdf"
    file_bytes = _build_pdf_bytes(marker)

    # Keep hash-addressed test objects inside pytest's temporary folder.
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)

    user_one = create_simulated_user_session(
        f"service-embedding-user-one-{marker}"
    )
    user_two = create_simulated_user_session(
        f"service-embedding-user-two-{marker}"
    )

    canonical_document_id: UUID | None = None
    raw_file_hash: str | None = None

    try:
        first_response = handle_upload(
            UploadRequest(
                user_id=str(user_one.user_id),
                session_id=str(user_one.session_id),
                filename=filename,
                content_type="application/pdf",
                size_bytes=len(file_bytes),
            ),
            file_bytes,
            current_session_file_count=0,
        )

        first_user_file_id = UUID(first_response["user_file_id"])
        first_summary = _load_storage_summary(first_user_file_id)

        assert first_response["status"] == "success"
        assert first_response["duplicate_kind"] == "new"
        assert first_summary is not None
        assert first_summary["user_id"] == user_one.user_id
        assert first_summary["session_id"] == user_one.session_id
        assert first_summary["file_status"] == "ready"
        assert first_summary["chunk_count"] > 0
        assert (
            first_summary["ready_embedding_count"]
            == first_summary["chunk_count"]
        )
        assert first_summary["minimum_vector_dimension"] == 768
        assert first_summary["maximum_vector_dimension"] == 768
        assert first_summary["model_name"] == settings.EMBEDDING_MODEL

        canonical_document_id = first_summary[
            "canonical_document_id"
        ]
        raw_file_hash = first_summary["raw_file_hash"]

        second_response = handle_upload(
            UploadRequest(
                user_id=str(user_two.user_id),
                session_id=str(user_two.session_id),
                filename=f"second-user-{filename}",
                content_type="application/pdf",
                size_bytes=len(file_bytes),
            ),
            file_bytes,
            current_session_file_count=0,
        )

        second_user_file_id = UUID(second_response["user_file_id"])
        second_summary = _load_storage_summary(second_user_file_id)

        assert second_response["status"] == "success"
        assert second_response["duplicate_kind"] == "exact_file_reuse"
        assert second_summary is not None
        assert second_summary["user_id"] == user_two.user_id
        assert second_summary["session_id"] == user_two.session_id
        assert second_summary["file_status"] == "ready"

        # Ownership is private even though canonical content is shared.
        assert first_user_file_id != second_user_file_id
        assert (
            second_summary["canonical_document_id"]
            == canonical_document_id
        )
        assert second_summary["raw_file_hash"] == raw_file_hash

        # Both owners reach the same already-ready canonical embeddings.
        assert (
            second_summary["ready_embedding_count"]
            == first_summary["ready_embedding_count"]
        )
        assert second_summary["minimum_vector_dimension"] == 768
        assert second_summary["maximum_vector_dimension"] == 768
        assert second_summary["model_name"] == settings.EMBEDDING_MODEL

        with database_connection() as connection:
            ownership_count = connection.execute(
                """
                SELECT COUNT(*) AS ownership_count
                FROM user_files
                WHERE canonical_document_id = %s
                  AND user_id = ANY(%s::uuid[])
                """,
                (
                    canonical_document_id,
                    [user_one.user_id, user_two.user_id],
                ),
            ).fetchone()

            embedding_count = connection.execute(
                """
                SELECT COUNT(*) AS embedding_count
                FROM chunk_embeddings AS embeddings
                INNER JOIN document_units AS occurrences
                    ON occurrences.canonical_document_id = %s
                INNER JOIN unit_chunks AS mappings
                    ON mappings.source_unit_id
                     = occurrences.source_unit_id
                   AND mappings.canonical_chunk_id
                     = embeddings.canonical_chunk_id
                WHERE embeddings.status = 'ready'
                """,
                (canonical_document_id,),
            ).fetchone()

        assert ownership_count is not None
        assert ownership_count["ownership_count"] == 2
        assert embedding_count is not None
        assert (
            embedding_count["embedding_count"]
            == first_summary["ready_embedding_count"]
        )

    finally:
        _cleanup_upload_test(
            user_ids=(user_one.user_id, user_two.user_id),
            canonical_document_id=canonical_document_id,
            raw_file_hash=raw_file_hash,
        )
