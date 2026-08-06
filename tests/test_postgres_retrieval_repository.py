"""Tests for the concrete PostgreSQL retrieval repository."""

from __future__ import annotations

import asyncio
import os
from contextlib import contextmanager
from typing import Any
from uuid import UUID, uuid4

import pytest

import app.retrieval.postgres_repository as repository_module
from app.config import settings
from app.retrieval.authorization import AuthorizedContext
from app.retrieval.citations import stable_evidence_id
from app.retrieval.postgres_repository import (
    PostgresRetrievalRepository,
)
from app.storage import database


USER_ID = UUID(
    "11111111-1111-1111-1111-111111111111"
)
SESSION_ID = UUID(
    "22222222-2222-2222-2222-222222222222"
)
USER_FILE_ID = UUID(
    "33333333-3333-3333-3333-333333333333"
)
DOCUMENT_ID = UUID(
    "44444444-4444-4444-4444-444444444444"
)
SOURCE_UNIT_ID = UUID(
    "55555555-5555-5555-5555-555555555555"
)
CHUNK_ID = UUID(
    "66666666-6666-6666-6666-666666666666"
)
MODEL_ID = UUID(
    "77777777-7777-7777-7777-777777777777"
)
UNKNOWN_EVIDENCE_ID = UUID(
    "88888888-8888-8888-8888-888888888888"
)


def authorized_context() -> AuthorizedContext:
    return AuthorizedContext(
        active_user_id=USER_ID,
        active_session_id=SESSION_ID,
        authorized_manifest_user_file_ids=(USER_FILE_ID,),
    )


class FakeCursor:
    def __init__(
        self,
        rows: list[dict[str, Any]],
    ) -> None:
        self._rows = rows

    def fetchall(self) -> list[dict[str, Any]]:
        return self._rows


class FakeConnection:
    def __init__(
        self,
        rows: list[dict[str, Any]],
    ) -> None:
        self.rows = rows
        self.calls: list[
            tuple[str, dict[str, Any]]
        ] = []

    def execute(
        self,
        query: str,
        parameters: dict[str, Any],
    ) -> FakeCursor:
        self.calls.append((query, parameters))
        return FakeCursor(self.rows)


def install_fake_connection(
    monkeypatch: pytest.MonkeyPatch,
    rows: list[dict[str, Any]],
) -> FakeConnection:
    connection = FakeConnection(rows)

    @contextmanager
    def fake_database_connection():
        yield connection

    monkeypatch.setattr(
        repository_module,
        "database_connection",
        fake_database_connection,
    )

    return connection


@pytest.mark.asyncio
async def test_find_authorized_manifest_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = install_fake_connection(
        monkeypatch,
        [{"user_file_id": USER_FILE_ID}],
    )

    repository = PostgresRetrievalRepository()

    result = await repository.find_authorized_manifest_ids(
        authorized_context()
    )

    assert result == frozenset({USER_FILE_ID})
    assert len(connection.calls) == 1

    query, parameters = connection.calls[0]

    assert "session_manifest_entries" in query
    assert parameters["user_id"] == USER_ID
    assert parameters["session_id"] == SESSION_ID
    assert parameters["manifest_user_file_ids"] == [
        USER_FILE_ID
    ]


@pytest.mark.asyncio
async def test_empty_manifest_avoids_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = install_fake_connection(
        monkeypatch,
        [],
    )

    context = AuthorizedContext(
        active_user_id=USER_ID,
        active_session_id=SESSION_ID,
        authorized_manifest_user_file_ids=(),
    )

    repository = PostgresRetrievalRepository()

    result = await repository.find_authorized_manifest_ids(
        context
    )

    assert result == frozenset()
    assert connection.calls == []


@pytest.mark.asyncio
async def test_hybrid_search_builds_retrieval_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = install_fake_connection(
        monkeypatch,
        [
            {
                "user_file_id": USER_FILE_ID,
                "document_id": DOCUMENT_ID,
                "source_unit_id": SOURCE_UNIT_ID,
                "chunk_id": CHUNK_ID,
                "embedding_model_id": MODEL_ID,
                "content": (
                    "Authorized reservoir pressure."
                ),
                "citation_locator": {"page": 3},
                "keyword_score": 0.5,
                "vector_score": 0.8,
                "hybrid_score": 0.68,
                "conflict_key": None,
            }
        ],
    )

    repository = PostgresRetrievalRepository()

    hits = await repository.hybrid_search(
        context=authorized_context(),
        task_id="task-1",
        subquestion_id="subquestion-1",
        candidate_document_ids=(DOCUMENT_ID,),
        query="reservoir pressure",
        query_embedding=[0.1, 0.2, 0.3],
        embedding_model_id=MODEL_ID,
        top_k=8,
        keyword_weight=0.4,
        vector_weight=0.6,
    )

    assert len(hits) == 1

    hit = hits[0]

    assert hit.user_file_id == USER_FILE_ID
    assert hit.document_id == DOCUMENT_ID
    assert hit.source_unit_id == SOURCE_UNIT_ID
    assert hit.chunk_id == CHUNK_ID
    assert hit.citation_locator == {"page": 3}
    assert hit.conflict_key is None

    assert hit.evidence_id == stable_evidence_id(
        document_id=DOCUMENT_ID,
        source_unit_id=SOURCE_UNIT_ID,
        chunk_id=CHUNK_ID,
        embedding_model_id=MODEL_ID,
    )

    query, parameters = connection.calls[0]

    assert "authorized_chunks" in query
    assert parameters["user_id"] == USER_ID
    assert parameters["session_id"] == SESSION_ID
    assert parameters["candidate_document_ids"] == [
        DOCUMENT_ID
    ]
    assert parameters["embedding_model_id"] == MODEL_ID


@pytest.mark.asyncio
async def test_reauthorize_evidence_returns_intersection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = install_fake_connection(
        monkeypatch,
        [
            {
                "document_id": DOCUMENT_ID,
                "source_unit_id": SOURCE_UNIT_ID,
                "chunk_id": CHUNK_ID,
                "embedding_model_id": MODEL_ID,
            }
        ],
    )

    expected_evidence_id = stable_evidence_id(
        document_id=DOCUMENT_ID,
        source_unit_id=SOURCE_UNIT_ID,
        chunk_id=CHUNK_ID,
        embedding_model_id=MODEL_ID,
    )

    repository = PostgresRetrievalRepository()

    result = await repository.reauthorize_evidence(
        context=authorized_context(),
        evidence_ids=(
            expected_evidence_id,
            UNKNOWN_EVIDENCE_ID,
        ),
    )

    assert result == frozenset(
        {expected_evidence_id}
    )
    assert len(connection.calls) == 1

    query, parameters = connection.calls[0]

    assert "sessions AS session_row" in query
    assert "session_manifest_entries" in query
    assert "ce.status = 'ready'" in query
    assert "ce.embedding IS NOT NULL" in query
    assert parameters["user_id"] == USER_ID
    assert parameters["session_id"] == SESSION_ID


@pytest.mark.asyncio
async def test_empty_evidence_avoids_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = install_fake_connection(
        monkeypatch,
        [],
    )

    repository = PostgresRetrievalRepository()

    result = await repository.reauthorize_evidence(
        context=authorized_context(),
        evidence_ids=(),
    )

    assert result == frozenset()
    assert connection.calls == []


@pytest.mark.integration
def test_repository_queries_execute_against_postgres() -> None:
    """Execute retrieval SQL against real PostgreSQL."""

    if os.getenv("RUN_POSTGRES_TESTS") != "1":
        pytest.skip(
            "Set RUN_POSTGRES_TESTS=1 to run PostgreSQL tests"
        )

    async def run_test() -> None:
        user_id = uuid4()
        session_id = uuid4()
        user_file_id = uuid4()
        embedding_model_id = uuid4()
        requested_evidence_id = uuid4()

        context = AuthorizedContext(
            active_user_id=user_id,
            active_session_id=session_id,
            authorized_manifest_user_file_ids=(
                user_file_id,
            ),
        )

        repository = PostgresRetrievalRepository()

        manifest_ids = (
            await repository.find_authorized_manifest_ids(
                context
            )
        )

        hits = await repository.hybrid_search(
            context=context,
            task_id="postgres-integration-task",
            subquestion_id=(
                "postgres-integration-subquestion"
            ),
            candidate_document_ids=(),
            query="integration test query",
            query_embedding=[
                0.0
                for _ in range(
                    settings.EMBEDDING_DIMENSION
                )
            ],
            embedding_model_id=embedding_model_id,
            top_k=5,
            keyword_weight=0.4,
            vector_weight=0.6,
        )

        authorized_evidence_ids = (
            await repository.reauthorize_evidence(
                context=context,
                evidence_ids=(
                    requested_evidence_id,
                ),
            )
        )

        assert manifest_ids == frozenset()
        assert hits == ()
        assert authorized_evidence_ids == frozenset()

    try:
        asyncio.run(run_test())
    finally:
        database.close_pool()