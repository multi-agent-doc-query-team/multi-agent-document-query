"""Regression tests for indexing conflict-target constraints."""

from __future__ import annotations

import hashlib
import os
from uuid import uuid4

import pytest
from psycopg.types.json import Jsonb

from app.storage import database


@pytest.fixture(autouse=True)
def close_database_pool_after_test():
    """Prevent one test's pool from affecting another test."""

    database.close_pool()
    yield
    database.close_pool()


def require_local_postgres() -> None:
    """Skip integration tests unless explicitly enabled."""

    if os.getenv("RUN_POSTGRES_TESTS") != "1":
        pytest.skip(
            "Set RUN_POSTGRES_TESTS=1 to run PostgreSQL tests"
        )


@pytest.mark.integration
def test_all_indexing_conflict_targets_are_enforced() -> None:
    """Every explicit indexing conflict target must be inferable."""

    require_local_postgres()

    normalization_profile_id = f"normalization-test-{uuid4().hex}"
    chunking_profile_id = f"chunking-test-{uuid4().hex}"
    unit_hash = hashlib.sha256(uuid4().bytes).hexdigest()
    chunk_hash = hashlib.sha256(uuid4().bytes).hexdigest()

    class ExpectedRollback(RuntimeError):
        """Roll back rows created only for this integration test."""

    with pytest.raises(ExpectedRollback):
        with database.database_transaction() as connection:
            first_source_unit = connection.execute(
                """
                INSERT INTO source_units (
                    unit_hash,
                    normalization_profile_id,
                    unit_kind,
                    normalized_payload
                )
                VALUES (%s, %s, 'page', %s)
                ON CONFLICT (unit_hash, normalization_profile_id)
                DO NOTHING
                RETURNING source_unit_id
                """,
                (
                    unit_hash,
                    normalization_profile_id,
                    Jsonb({"text": "constraint regression source unit"}),
                ),
            ).fetchone()

            duplicate_source_unit = connection.execute(
                """
                INSERT INTO source_units (
                    unit_hash,
                    normalization_profile_id,
                    unit_kind,
                    normalized_payload
                )
                VALUES (%s, %s, 'page', %s)
                ON CONFLICT (unit_hash, normalization_profile_id)
                DO NOTHING
                RETURNING source_unit_id
                """,
                (
                    unit_hash,
                    normalization_profile_id,
                    Jsonb({"text": "constraint regression source unit"}),
                ),
            ).fetchone()

            assert first_source_unit is not None
            assert duplicate_source_unit is None
            source_unit_id = first_source_unit["source_unit_id"]

            first_chunk = connection.execute(
                """
                INSERT INTO canonical_chunks (
                    chunk_hash,
                    chunking_profile_id,
                    content_kind,
                    normalized_text
                )
                VALUES (%s, %s, 'text', %s)
                ON CONFLICT (chunk_hash, chunking_profile_id)
                DO NOTHING
                RETURNING canonical_chunk_id
                """,
                (
                    chunk_hash,
                    chunking_profile_id,
                    "constraint regression chunk",
                ),
            ).fetchone()

            duplicate_chunk = connection.execute(
                """
                INSERT INTO canonical_chunks (
                    chunk_hash,
                    chunking_profile_id,
                    content_kind,
                    normalized_text
                )
                VALUES (%s, %s, 'text', %s)
                ON CONFLICT (chunk_hash, chunking_profile_id)
                DO NOTHING
                RETURNING canonical_chunk_id
                """,
                (
                    chunk_hash,
                    chunking_profile_id,
                    "constraint regression chunk",
                ),
            ).fetchone()

            assert first_chunk is not None
            assert duplicate_chunk is None
            canonical_chunk_id = first_chunk["canonical_chunk_id"]

            first_mapping = connection.execute(
                """
                INSERT INTO unit_chunks (
                    source_unit_id,
                    canonical_chunk_id,
                    chunking_profile_id,
                    ordinal,
                    char_start,
                    char_end
                )
                VALUES (%s, %s, %s, 0, 0, 27)
                ON CONFLICT (
                    source_unit_id,
                    chunking_profile_id,
                    ordinal
                )
                DO NOTHING
                RETURNING canonical_chunk_id
                """,
                (
                    source_unit_id,
                    canonical_chunk_id,
                    chunking_profile_id,
                ),
            ).fetchone()

            duplicate_mapping = connection.execute(
                """
                INSERT INTO unit_chunks (
                    source_unit_id,
                    canonical_chunk_id,
                    chunking_profile_id,
                    ordinal,
                    char_start,
                    char_end
                )
                VALUES (%s, %s, %s, 0, 0, 27)
                ON CONFLICT (
                    source_unit_id,
                    chunking_profile_id,
                    ordinal
                )
                DO NOTHING
                RETURNING canonical_chunk_id
                """,
                (
                    source_unit_id,
                    canonical_chunk_id,
                    chunking_profile_id,
                ),
            ).fetchone()

            assert first_mapping is not None
            assert duplicate_mapping is None

            raise ExpectedRollback("Clean up conflict regression rows")
