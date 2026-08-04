"""Tests for the PostgreSQL and pgvector connection foundation."""

from __future__ import annotations

import os
from unittest import result
from uuid import uuid4

import pytest
from psycopg.conninfo import conninfo_to_dict

from app.config import settings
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


def test_build_connection_info_uses_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        settings,
        "POSTGRES_HOST",
        "database.example",
    )
    monkeypatch.setattr(settings, "POSTGRES_PORT", 5544)
    monkeypatch.setattr(settings, "POSTGRES_DB", "documents")
    monkeypatch.setattr(settings, "POSTGRES_USER", "application")
    monkeypatch.setattr(
        settings,
        "POSTGRES_PASSWORD",
        "secret value",
    )
    monkeypatch.setattr(
        settings,
        "POSTGRES_CONNECT_TIMEOUT_SECONDS",
        7,
    )

    values = conninfo_to_dict(
        database.build_connection_info()
    )

    assert values["host"] == "database.example"
    assert values["port"] == "5544"
    assert values["dbname"] == "documents"
    assert values["user"] == "application"
    assert values["password"] == "secret value"
    assert values["connect_timeout"] == "7"
    assert (
        values["application_name"]
        == "multi-agent-document-query"
    )


def test_create_pool_rejects_invalid_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        settings,
        "POSTGRES_POOL_MIN_SIZE",
        5,
    )
    monkeypatch.setattr(
        settings,
        "POSTGRES_POOL_MAX_SIZE",
        2,
    )

    with pytest.raises(
        ValueError,
        match="POSTGRES_POOL_MAX_SIZE",
    ):
        database._create_pool()


@pytest.mark.integration
def test_database_health_against_local_postgres() -> None:
    require_local_postgres()

    result = database.check_database_health()

    assert result.database == "document_query"
    assert result.user == "app_user"
    assert result.pgvector_version is not None
    assert (
    result.embedding_column_type
    == f"vector({settings.EMBEDDING_DIMENSION})"
    )


@pytest.mark.integration
def test_database_transaction_rolls_back_on_error() -> None:
    require_local_postgres()

    event_type = f"test.rollback.{uuid4().hex}"

    class ExpectedRollbackError(RuntimeError):
        pass

    with pytest.raises(ExpectedRollbackError):
        with database.database_transaction() as connection:
            connection.execute(
                """
                INSERT INTO audit_events (event_type)
                VALUES (%s)
                """,
                (event_type,),
            )

            raise ExpectedRollbackError(
                "Force transaction rollback"
            )

    with database.database_connection() as connection:
        row = connection.execute(
            """
            SELECT COUNT(*) AS event_count
            FROM audit_events
            WHERE event_type = %s
            """,
            (event_type,),
        ).fetchone()

    assert row is not None
    assert row["event_count"] == 0