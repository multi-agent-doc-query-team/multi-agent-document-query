"""Regression tests for canonical-document conflict handling."""

from __future__ import annotations

import hashlib
import os
from uuid import uuid4

import pytest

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
def test_canonical_document_conflict_target_is_backed_by_uniqueness() -> None:
    """The indexing ON CONFLICT columns must identify a unique row."""

    require_local_postgres()

    with database.database_connection() as connection:
        constraint_row = connection.execute(
            """
            SELECT pg_get_constraintdef(constraint_row.oid) AS definition
            FROM pg_constraint AS constraint_row
            WHERE constraint_row.conrelid =
                  'public.canonical_documents'::regclass
              AND constraint_row.conname =
                  'uq_canonical_document_hash_profile'
              AND constraint_row.contype = 'u'
            """
        ).fetchone()

    assert constraint_row is not None
    assert (
        constraint_row["definition"]
        == "UNIQUE (normalized_document_hash, processing_profile_id)"
    )

    normalized_document_hash = hashlib.sha256(
        uuid4().bytes
    ).hexdigest()
    processing_profile_id = f"constraint-test-{uuid4().hex}"

    class ExpectedRollback(RuntimeError):
        """Roll back rows created only for this integration test."""

    with pytest.raises(ExpectedRollback):
        with database.database_transaction() as connection:
            first_insert = connection.execute(
                """
                INSERT INTO canonical_documents (
                    normalized_document_hash,
                    processing_profile_id,
                    document_type,
                    ordered_manifest
                )
                VALUES (%s, %s, 'pdf', '[]'::jsonb)
                ON CONFLICT (
                    normalized_document_hash,
                    processing_profile_id
                )
                DO NOTHING
                RETURNING canonical_document_id
                """,
                (
                    normalized_document_hash,
                    processing_profile_id,
                ),
            ).fetchone()

            duplicate_insert = connection.execute(
                """
                INSERT INTO canonical_documents (
                    normalized_document_hash,
                    processing_profile_id,
                    document_type,
                    ordered_manifest
                )
                VALUES (%s, %s, 'pdf', '[]'::jsonb)
                ON CONFLICT (
                    normalized_document_hash,
                    processing_profile_id
                )
                DO NOTHING
                RETURNING canonical_document_id
                """,
                (
                    normalized_document_hash,
                    processing_profile_id,
                ),
            ).fetchone()

            assert first_insert is not None
            assert duplicate_insert is None

            raise ExpectedRollback("Clean up constraint regression rows")
