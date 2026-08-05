"""Tests for duplicate-safe pgvector embedding storage."""

from __future__ import annotations

import hashlib
import os
from uuid import UUID, uuid4

import pytest

from app.config import settings
from app.storage.database import database_transaction
from app.storage.embeddings import (
    EmbeddingDimensionError,
    EmbeddingError,
    _validate_and_normalize_vector,
    build_default_embedding_profile,
    claim_missing_embedding_tasks,
    embed_claimed_tasks,
    ensure_embedding_model,
)


def require_local_postgres() -> None:
    if os.getenv("RUN_POSTGRES_TESTS") != "1":
        pytest.skip(
            "Set RUN_POSTGRES_TESTS=1 to run PostgreSQL tests"
        )


def _create_test_chunk() -> UUID:
    unique_text = f"embedding-test-{uuid4().hex}"
    chunk_hash = hashlib.sha256(
        unique_text.encode("utf-8")
    ).hexdigest()

    with database_transaction() as connection:
        row = connection.execute(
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
            (
                chunk_hash,
                "pytest-embedding-profile",
                unique_text,
            ),
        ).fetchone()

    assert row is not None
    return row["canonical_chunk_id"]


def _delete_test_chunk(chunk_id: UUID) -> None:
    with database_transaction() as connection:
        connection.execute(
            """
            DELETE FROM canonical_chunks
            WHERE canonical_chunk_id = %s
            """,
            (chunk_id,),
        )


def test_default_profile_matches_database_dimension() -> None:
    profile = build_default_embedding_profile()

    assert profile.provider == "ollama"
    assert profile.model_name == settings.EMBEDDING_MODEL
    assert profile.dimension == 768
    assert len(profile.config_hash) == 64


def test_vector_validation_rejects_wrong_dimension() -> None:
    with pytest.raises(
        EmbeddingDimensionError,
        match="Expected 768 values",
    ):
        _validate_and_normalize_vector([1.0, 2.0])


def test_vector_validation_rejects_zero_vector() -> None:
    with pytest.raises(EmbeddingError, match="all zeros"):
        _validate_and_normalize_vector([0.0] * 768)


@pytest.mark.integration
def test_model_registration_and_claim_are_idempotent() -> None:
    require_local_postgres()
    chunk_id = _create_test_chunk()

    try:
        with database_transaction() as connection:
            first_model_id = ensure_embedding_model(connection)
            first_tasks = claim_missing_embedding_tasks(
                connection,
                canonical_chunk_ids=[chunk_id],
                embedding_model_id=first_model_id,
            )

        with database_transaction() as connection:
            second_model_id = ensure_embedding_model(connection)
            second_tasks = claim_missing_embedding_tasks(
                connection,
                canonical_chunk_ids=[chunk_id],
                embedding_model_id=second_model_id,
            )

        assert first_model_id == second_model_id
        assert [task.canonical_chunk_id for task in first_tasks] == [
            chunk_id
        ]
        assert second_tasks == ()

    finally:
        _delete_test_chunk(chunk_id)


@pytest.mark.integration
def test_fake_embedding_is_stored_as_ready_vector() -> None:
    require_local_postgres()
    chunk_id = _create_test_chunk()

    try:
        with database_transaction() as connection:
            model_id = ensure_embedding_model(connection)
            tasks = claim_missing_embedding_tasks(
                connection,
                canonical_chunk_ids=[chunk_id],
                embedding_model_id=model_id,
            )

        def fake_embed(texts: list[str]) -> list[list[float]]:
            assert len(texts) == 1
            return [[1.0] + [0.0] * 767]

        result = embed_claimed_tasks(
            embedding_model_id=model_id,
            tasks=tasks,
            embed_function=fake_embed,
        )

        assert result.ready_chunk_ids == (chunk_id,)

        with database_transaction() as connection:
            row = connection.execute(
                """
                SELECT status, embedding
                FROM chunk_embeddings
                WHERE canonical_chunk_id = %s
                  AND embedding_model_id = %s
                """,
                (chunk_id, model_id),
            ).fetchone()

        assert row is not None
        assert row["status"] == "ready"
        assert len(row["embedding"].to_list()) == 768

    finally:
        _delete_test_chunk(chunk_id)
