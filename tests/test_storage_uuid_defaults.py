"""Regression tests for database-generated UUID identifiers."""

from __future__ import annotations

import hashlib
import os
from uuid import UUID, uuid4

import pytest
from psycopg.types.json import Jsonb

from app.storage import database


EXPECTED_UUID_DEFAULTS = {
    ("users", "user_id"),
    ("sessions", "session_id"),
    ("canonical_documents", "canonical_document_id"),
    ("user_files", "user_file_id"),
    ("source_units", "source_unit_id"),
    ("document_units", "document_unit_id"),
    ("canonical_chunks", "canonical_chunk_id"),
    ("embedding_models", "embedding_model_id"),
    ("audit_events", "event_id"),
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
        pytest.skip(
            "Set RUN_POSTGRES_TESTS=1 to run PostgreSQL tests"
        )


@pytest.mark.integration
def test_storage_uuid_columns_have_generated_defaults() -> None:
    """Every application-generated record type must have a UUID default."""

    require_local_postgres()

    with database.database_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                table_name,
                column_name,
                column_default
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND (table_name, column_name) IN (
                  ('users', 'user_id'),
                  ('sessions', 'session_id'),
                  ('canonical_documents', 'canonical_document_id'),
                  ('user_files', 'user_file_id'),
                  ('source_units', 'source_unit_id'),
                  ('document_units', 'document_unit_id'),
                  ('canonical_chunks', 'canonical_chunk_id'),
                  ('embedding_models', 'embedding_model_id'),
                  ('audit_events', 'event_id')
              )
            """
        ).fetchall()

    observed = {
        (row["table_name"], row["column_name"]): row["column_default"]
        for row in rows
    }

    assert set(observed) == EXPECTED_UUID_DEFAULTS
    for column_default in observed.values():
        assert column_default is not None
        assert "gen_random_uuid()" in column_default


@pytest.mark.integration
def test_source_unit_insert_generates_source_unit_id() -> None:
    """The PDF indexing insert must receive a generated source-unit UUID."""

    require_local_postgres()

    unit_hash = hashlib.sha256(uuid4().bytes).hexdigest()
    normalization_profile_id = f"uuid-default-test-{uuid4().hex}"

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
                RETURNING source_unit_id
                """,
                (
                    unit_hash,
                    normalization_profile_id,
                    Jsonb({"content": "UUID default regression test"}),
                ),
            ).fetchone()

            assert row is not None
            assert isinstance(row["source_unit_id"], UUID)

            raise ExpectedRollback("Clean up UUID default regression row")
