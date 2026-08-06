"""Regression test for the session-manifest ON CONFLICT target."""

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
        pytest.skip("Set RUN_POSTGRES_TESTS=1 to run PostgreSQL tests")


@pytest.mark.integration
def test_session_manifest_conflict_target_is_enforced() -> None:
    """The final indexing ON CONFLICT target must be inferable."""

    require_local_postgres()

    suffix = uuid4().hex
    raw_file_hash = hashlib.sha256(uuid4().bytes).hexdigest()
    normalized_document_hash = hashlib.sha256(uuid4().bytes).hexdigest()

    class ExpectedRollback(RuntimeError):
        """Roll back all rows created by this integration test."""

    with pytest.raises(ExpectedRollback):
        with database.database_transaction() as connection:
            user_id = connection.execute(
                """
                INSERT INTO users (display_name)
                VALUES (%s)
                RETURNING user_id
                """,
                (f"manifest-constraint-{suffix}",),
            ).fetchone()["user_id"]

            session_id = connection.execute(
                """
                INSERT INTO sessions (user_id)
                VALUES (%s)
                RETURNING session_id
                """,
                (user_id,),
            ).fetchone()["session_id"]

            canonical_document_id = connection.execute(
                """
                INSERT INTO canonical_documents (
                    normalized_document_hash,
                    processing_profile_id,
                    document_type
                )
                VALUES (%s, %s, 'pdf')
                RETURNING canonical_document_id
                """,
                (
                    normalized_document_hash,
                    f"manifest-processing-{suffix}",
                ),
            ).fetchone()["canonical_document_id"]

            connection.execute(
                """
                INSERT INTO raw_file_objects (
                    raw_file_hash,
                    size_bytes,
                    object_key,
                    media_type,
                    processing_profile_id,
                    canonical_document_id
                )
                VALUES (%s, 1, %s, 'application/pdf', %s, %s)
                """,
                (
                    raw_file_hash,
                    f"constraint-tests/{suffix}.pdf",
                    f"manifest-processing-{suffix}",
                    canonical_document_id,
                ),
            )

            user_file_id = connection.execute(
                """
                INSERT INTO user_files (
                    user_id,
                    canonical_document_id,
                    raw_file_hash,
                    original_filename,
                    detected_type,
                    status,
                    ready_at
                )
                VALUES (%s, %s, %s, %s, 'pdf', 'ready', CURRENT_TIMESTAMP)
                RETURNING user_file_id
                """,
                (
                    user_id,
                    canonical_document_id,
                    raw_file_hash,
                    f"manifest-constraint-{suffix}.pdf",
                ),
            ).fetchone()["user_file_id"]

            first_insert = connection.execute(
                """
                INSERT INTO session_manifest_entries (
                    session_id,
                    user_id,
                    user_file_id
                )
                VALUES (%s, %s, %s)
                ON CONFLICT (session_id, user_file_id)
                DO NOTHING
                RETURNING session_id
                """,
                (session_id, user_id, user_file_id),
            ).fetchone()

            duplicate_insert = connection.execute(
                """
                INSERT INTO session_manifest_entries (
                    session_id,
                    user_id,
                    user_file_id
                )
                VALUES (%s, %s, %s)
                ON CONFLICT (session_id, user_file_id)
                DO NOTHING
                RETURNING session_id
                """,
                (session_id, user_id, user_file_id),
            ).fetchone()

            assert first_insert is not None
            assert duplicate_insert is None

            raise ExpectedRollback("Clean up session-manifest regression rows")
