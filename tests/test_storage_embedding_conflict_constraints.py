"""Regression tests for embedding ON CONFLICT targets."""

from __future__ import annotations

import hashlib
import os
from uuid import uuid4

import pytest

from app.config import settings
from app.storage import database
from app.storage.embeddings import (
    EmbeddingModelProfile,
    ensure_embedding_model,
)


@pytest.fixture(autouse=True)
def close_database_pool_after_test():
    """Prevent one test's pool from affecting another test."""

    database.close_pool()
    yield
    database.close_pool()


def require_local_postgres() -> None:
    """Skip integration tests unless explicitly enabled."""

    if os.getenv("RUN_POSTGRES_TESTS") != "1":
        pytest.skip("Set RUN_POSTGRES_TESTS=1 to run PostgreSQL tests")


@pytest.mark.integration
def test_all_embedding_conflict_targets_are_enforced() -> None:
    """Model registration and chunk claiming must both be duplicate-safe."""

    require_local_postgres()

    suffix = uuid4().hex
    config_hash = hashlib.sha256(uuid4().bytes).hexdigest()
    chunk_hash = hashlib.sha256(uuid4().bytes).hexdigest()
    profile = EmbeddingModelProfile(
        provider="constraint-test",
        model_name=f"embedding-model-{suffix}",
        revision="test-v1",
        dimension=settings.EMBEDDING_DIMENSION,
        distance_metric="cosine",
        normalized_vectors=True,
        config_hash=config_hash,
    )

    class ExpectedRollback(RuntimeError):
        """Roll back rows created only for this integration test."""

    with pytest.raises(ExpectedRollback):
        with database.database_transaction() as connection:
            first_model_id = ensure_embedding_model(connection, profile)
            repeated_model_id = ensure_embedding_model(connection, profile)

            assert repeated_model_id == first_model_id

            model_count = connection.execute(
                """
                SELECT COUNT(*) AS row_count
                FROM embedding_models
                WHERE provider = %s
                  AND model_name = %s
                  AND revision = %s
                  AND dimension = %s
                  AND config_hash = %s
                """,
                (
                    profile.provider,
                    profile.model_name,
                    profile.revision,
                    profile.dimension,
                    profile.config_hash,
                ),
            ).fetchone()["row_count"]

            assert model_count == 1

            canonical_chunk_id = connection.execute(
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
                    f"embedding-constraint-{suffix}",
                    "Embedding constraint regression chunk",
                ),
            ).fetchone()["canonical_chunk_id"]

            first_claim = connection.execute(
                """
                INSERT INTO chunk_embeddings (
                    canonical_chunk_id,
                    embedding_model_id
                )
                VALUES (%s, %s)
                ON CONFLICT (
                    canonical_chunk_id,
                    embedding_model_id
                )
                DO NOTHING
                RETURNING canonical_chunk_id
                """,
                (canonical_chunk_id, first_model_id),
            ).fetchone()

            repeated_claim = connection.execute(
                """
                INSERT INTO chunk_embeddings (
                    canonical_chunk_id,
                    embedding_model_id
                )
                VALUES (%s, %s)
                ON CONFLICT (
                    canonical_chunk_id,
                    embedding_model_id
                )
                DO NOTHING
                RETURNING canonical_chunk_id
                """,
                (canonical_chunk_id, first_model_id),
            ).fetchone()

            assert first_claim is not None
            assert repeated_claim is None

            raise ExpectedRollback("Clean up embedding constraint rows")
