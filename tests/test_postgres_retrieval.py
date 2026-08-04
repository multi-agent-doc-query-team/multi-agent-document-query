"""Optional database-backed Intern 5 tests.

Set INTERN5_DATABASE_URL to enable. Unit tests remain runnable without Docker.
"""
import asyncio
import os
from uuid import uuid4

import pytest
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.retrieval import (
    AuthorizedContext,
    AuthorizationScope,
    EvidenceStatus,
    RetrievalRequest,
    RetrievalService,
    Subquestion,
)
from app.retrieval.adapters import DeterministicHashEmbedder, DeterministicReformulator
from app.retrieval.postgres import PostgresRetrievalRepository
from scripts.seed_intern5_demo import (
    CHUNK_ID,
    SESSION_A,
    SESSION_B,
    USER_A,
    USER_B,
    USER_FILE_A,
    USER_FILE_B,
    seed,
)

@pytest.fixture(scope="session")
def event_loop_policy():
    return asyncio.WindowsSelectorEventLoopPolicy()
DATABASE_URL = os.getenv("INTERN5_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not DATABASE_URL, reason="set INTERN5_DATABASE_URL for PostgreSQL integration tests"
)


async def retrieve(pool, *, user_id, session_id, manifest):
    context = AuthorizedContext(
        active_user_id=user_id,
        active_session_id=session_id,
        authorized_manifest_user_file_ids=manifest,
    )
    repository = PostgresRetrievalRepository(pool)
    service = RetrievalService(
        authorization_scope=AuthorizationScope(repository),
        repository=repository,
        embedder=DeterministicHashEmbedder(),
        reformulator=DeterministicReformulator(),
    )
    request = RetrievalRequest(
        request_id=uuid4(),
        context=context,
        subquestions=(
            Subquestion(
                task_id="integration",
                subquestion_id="pressure",
                text="What is the Alpha field reservoir pressure?",
            ),
        ),
    )
    return (await service.retrieve(request))[0]


@pytest.mark.asyncio
async def test_I5_E2E01_two_user_isolation_and_authorized_reuse():
    await seed(DATABASE_URL, grant_user_b=False)
    pool = AsyncConnectionPool(DATABASE_URL, open=False)
    await pool.open()
    try:
        async with pool.connection() as connection:
            await connection.execute(
                "DELETE FROM session_manifest_entries WHERE user_file_id = %s",
                (USER_FILE_B,),
            )
            await connection.execute(
                "DELETE FROM user_files WHERE user_file_id = %s",
                (USER_FILE_B,),
            )
            await connection.commit()

        result_a = await retrieve(
            pool,
            user_id=USER_A,
            session_id=SESSION_A,
            manifest=(USER_FILE_A,),
        )
        assert result_a.status == EvidenceStatus.SUFFICIENT
        assert result_a.hits[0].user_file_id == USER_FILE_A

        result_b_blocked = await retrieve(
            pool,
            user_id=USER_B,
            session_id=SESSION_B,
            manifest=(),
        )
        assert result_b_blocked.status == EvidenceStatus.MISSING
        assert result_b_blocked.hits == ()

        await seed(DATABASE_URL, grant_user_b=True)
        result_b_owned = await retrieve(
            pool,
            user_id=USER_B,
            session_id=SESSION_B,
            manifest=(USER_FILE_B,),
        )
        assert result_b_owned.status == EvidenceStatus.SUFFICIENT
        assert result_b_owned.hits[0].user_file_id == USER_FILE_B

        async with pool.connection() as connection:
            async with connection.cursor(row_factory=dict_row) as cursor:
                await cursor.execute(
                    "SELECT count(*) AS count FROM chunk_embeddings "
                    "WHERE canonical_chunk_id = %s",
                    (CHUNK_ID,),
                )
                row = await cursor.fetchone()
        assert row["count"] == 1
    finally:
        await pool.close()
