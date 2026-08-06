"""Regression tests for storage defaults repaired by migration 007."""

from __future__ import annotations

import hashlib
import os
from datetime import datetime
from uuid import UUID, uuid4

import pytest
from psycopg.types.json import Jsonb

from app.storage import database


EXPECTED_DEFAULT_FRAGMENTS = {
    ("users", "created_at"): "current_timestamp",
    ("sessions", "created_at"): "current_timestamp",
    ("canonical_documents", "ordered_manifest"): "'[]'::jsonb",
    ("canonical_documents", "created_at"): "current_timestamp",
    ("raw_file_objects", "created_at"): "current_timestamp",
    ("user_files", "status"): "'pending'::text",
    ("user_files", "created_at"): "current_timestamp",
    ("session_manifest_entries", "added_at"): "current_timestamp",
    ("source_units", "created_at"): "current_timestamp",
    ("document_units", "locator"): "'{}'::jsonb",
    ("document_units", "created_at"): "current_timestamp",
    ("canonical_chunks", "created_at"): "current_timestamp",
    ("unit_chunks", "created_at"): "current_timestamp",
    ("embedding_models", "distance_metric"): "'cosine'::text",
    ("embedding_models", "normalized_vectors"): "true",
    ("embedding_models", "active"): "true",
    ("embedding_models", "created_at"): "current_timestamp",
    ("chunk_embeddings", "status"): "'pending'::text",
    ("chunk_embeddings", "claimed_at"): "current_timestamp",
    ("audit_events", "details"): "'{}'::jsonb",
    ("audit_events", "created_at"): "current_timestamp",
}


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
def test_storage_columns_have_declared_defaults() -> None:
    """Existing databases must expose every non-ID default from schema 002."""

    require_local_postgres()

    with database.database_connection() as connection:
        rows = connection.execute(
            """
            SELECT table_name, column_name, column_default
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND column_default IS NOT NULL
            """
        ).fetchall()

    observed = {
        (row["table_name"], row["column_name"]): row["column_default"]
        for row in rows
    }

    for key, expected_fragment in EXPECTED_DEFAULT_FRAGMENTS.items():
        assert key in observed, f"Missing database default for {key[0]}.{key[1]}"
        actual_default = str(observed[key]).lower()
        assert expected_fragment in actual_default, (
            f"Unexpected default for {key[0]}.{key[1]}: {observed[key]}"
        )


@pytest.mark.integration
def test_source_unit_insert_generates_identifier_and_created_at() -> None:
    """The indexing insert must receive both generated source-unit values."""

    require_local_postgres()

    unit_hash = hashlib.sha256(uuid4().bytes).hexdigest()
    normalization_profile_id = f"column-default-test-{uuid4().hex}"

    class ExpectedRollback(RuntimeError):
        """Roll back the source unit created by this test."""

    with pytest.raises(ExpectedRollback):
        with database.database_transaction() as connection:
            row = connection.execute(
                """
                INSERT INTO source_units (
                    unit_hash,
                    normalization_profile_id,
                    unit_kind,
                    normalized_payload
                )
                VALUES (%s, %s, 'page', %s)
                RETURNING source_unit_id, created_at
                """,
                (
                    unit_hash,
                    normalization_profile_id,
                    Jsonb({"content": "Column-default regression test"}),
                ),
            ).fetchone()

            assert row is not None
            assert isinstance(row["source_unit_id"], UUID)
            assert isinstance(row["created_at"], datetime)

            raise ExpectedRollback("Clean up column-default regression row")
