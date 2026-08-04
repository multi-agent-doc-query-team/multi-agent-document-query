"""Run the standalone authorization-first retrieval demonstration."""

from __future__ import annotations
import sys
import argparse
import asyncio
from uuid import UUID, uuid4

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.retrieval import (
    AuthorizedContext,
    AuthorizationScope,
    CitationResolver,
    RetrievalRequest,
    RetrievalService,
    Subquestion,
)
from app.retrieval.adapters import DeterministicHashEmbedder, DeterministicReformulator
from app.retrieval.postgres import PostgresRetrievalRepository


async def load_manifest(pool: AsyncConnectionPool, user_id: UUID, session_id: UUID):
    sql = """
    SELECT sme.user_file_id
    FROM session_manifest_entries sme
    JOIN user_files uf ON uf.user_file_id = sme.user_file_id
    WHERE sme.session_id = %s AND uf.user_id = %s AND uf.status = 'ready'
    ORDER BY sme.user_file_id
    """
    async with pool.connection() as connection:
        async with connection.cursor(row_factory=dict_row) as cursor:
            await cursor.execute(sql, (session_id, user_id))
            rows = await cursor.fetchall()

            return tuple(
                row["user_file_id"]
                for row in rows
            )

async def run(args) -> None:
    pool = AsyncConnectionPool(args.database_url, open=False)
    await pool.open()
    try:
        user_id, session_id = UUID(args.user_id), UUID(args.session_id)
        manifest = await load_manifest(pool, user_id, session_id)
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
                    task_id="demo-task",
                    subquestion_id="demo-subquestion",
                    text=args.question,
                ),
            ),
        )
        result = (await service.retrieve(request))[0]
        citations = await CitationResolver(repository).resolve(
            context=context, hits=result.hits
        )
        print("manifest_user_file_ids:", [str(value) for value in manifest])
        print("status:", result.status.value)
        print("attempts:", result.retrieval_attempts)
        if result.gap:
            print("gap:", result.gap.reason)
        for hit, citation in zip(result.hits, citations):
            print("evidence_id:", hit.evidence_id)
            print("scores:", hit.keyword_score, hit.vector_score, hit.hybrid_score)
            print("citation:", citation.locator)
            print("content:", hit.content)
    finally:
        await pool.close()


def main() -> None:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(
            asyncio.WindowsSelectorEventLoopPolicy()
        )

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--database-url",
        required=True,
    )

    parser.add_argument(
        "--user-id",
        required=True,
    )

    parser.add_argument(
        "--session-id",
        required=True,
    )

    parser.add_argument(
        "--question",
        default=(
            "What is the Alpha field "
            "reservoir pressure?"
        ),
    )

    asyncio.run(
        run(parser.parse_args())
    )


if __name__ == "__main__":
    main()
