"""PostgreSQL/pgvector repository for authorized retrieval."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any
from uuid import UUID

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.retrieval.authorization import AuthorizedContext
from app.retrieval.citations import stable_evidence_id
from app.retrieval.search import HYBRID_SEARCH_SQL, MANIFEST_SQL, RetrievalHit


REAUTHORIZE_SQL = """
SELECT
    uf.canonical_document_id AS document_id,
    su.id AS source_unit_id,
    cc.id AS chunk_id,
    ce.embedding_model_id
FROM session_manifest_entries AS sme
JOIN user_files AS uf ON uf.user_file_id = sme.user_file_id
JOIN document_units AS du
  ON du.canonical_document_id = uf.canonical_document_id
JOIN source_units AS su ON su.document_unit_id = du.id
JOIN unit_chunks AS uc ON uc.source_unit_id = su.id
JOIN canonical_chunks AS cc ON cc.id = uc.canonical_chunk_id
JOIN chunk_embeddings AS ce ON ce.canonical_chunk_id = cc.id
WHERE sme.session_id = %(session_id)s
  AND uf.user_id = %(user_id)s
  AND uf.status = 'ready'
  AND sme.user_file_id = ANY(%(manifest_user_file_ids)s::uuid[])
"""


class PostgresRetrievalRepository:
    """Executes only bound, authorization-first SQL."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def find_authorized_manifest_ids(
        self, context: AuthorizedContext
    ) -> frozenset[UUID]:
        if not context.authorized_manifest_user_file_ids:
            return frozenset()
        async with self._pool.connection() as connection:
            async with connection.cursor(row_factory=dict_row) as cursor:
                await cursor.execute(MANIFEST_SQL,self._context_params(context),)
                rows = await cursor.fetchall()
                return frozenset(row["user_file_id"]for row in rows)

    async def hybrid_search(
        self,
        *,
        context: AuthorizedContext,
        task_id: str,
        subquestion_id: str,
        candidate_document_ids: Sequence[UUID],
        query: str,
        query_embedding: Sequence[float],
        embedding_model_id: UUID,
        top_k: int,
        keyword_weight: float,
        vector_weight: float,
    ) -> tuple[RetrievalHit, ...]:
        if not context.authorized_manifest_user_file_ids:
            return ()
        parameters = self._context_params(context) | {
            "candidate_document_ids": list(candidate_document_ids),
            "query": query,
            "query_embedding": self._vector_literal(query_embedding),
            "embedding_model_id": embedding_model_id,
            "top_k": top_k,
            "keyword_weight": keyword_weight,
            "vector_weight": vector_weight,
        }
        async with self._pool.connection() as connection:
            async with connection.cursor(row_factory=dict_row) as cursor:
                await cursor.execute(HYBRID_SEARCH_SQL, parameters)
                rows = [row async for row in cursor]
        return tuple(self._row_to_hit(row, task_id, subquestion_id) for row in rows)

    async def reauthorize_evidence(
        self, *, context: AuthorizedContext, evidence_ids: Sequence[UUID]
    ) -> frozenset[UUID]:
        wanted = frozenset(evidence_ids)
        if not wanted or not context.authorized_manifest_user_file_ids:
            return frozenset()
        authorized: set[UUID] = set()
        async with self._pool.connection() as connection:
            async with connection.cursor(row_factory=dict_row) as cursor:
                await cursor.execute(REAUTHORIZE_SQL, self._context_params(context))
                async for row in cursor:
                    evidence_id = stable_evidence_id(
                        document_id=row["document_id"],
                        source_unit_id=row["source_unit_id"],
                        chunk_id=row["chunk_id"],
                        embedding_model_id=row["embedding_model_id"],
                    )
                    if evidence_id in wanted:
                        authorized.add(evidence_id)
        return frozenset(authorized)

    @staticmethod
    def _context_params(context: AuthorizedContext) -> dict[str, Any]:
        return {
            "user_id": context.active_user_id,
            "session_id": context.active_session_id,
            "manifest_user_file_ids": list(
                context.authorized_manifest_user_file_ids
            ),
        }

    @staticmethod
    def _vector_literal(vector: Sequence[float]) -> str:
        return "[" + ",".join(str(float(value)) for value in vector) + "]"

    @staticmethod
    def _row_to_hit(
        row: dict[str, Any], task_id: str, subquestion_id: str
    ) -> RetrievalHit:
        locator = row["citation_locator"]
        if isinstance(locator, str):
            locator = json.loads(locator)
        evidence_id = stable_evidence_id(
            document_id=row["document_id"],
            source_unit_id=row["source_unit_id"],
            chunk_id=row["chunk_id"],
            embedding_model_id=row["embedding_model_id"],
        )
        return RetrievalHit(
            evidence_id=evidence_id,
            task_id=task_id,
            subquestion_id=subquestion_id,
            user_file_id=row["user_file_id"],
            document_id=row["document_id"],
            source_unit_id=row["source_unit_id"],
            chunk_id=row["chunk_id"],
            embedding_model_id=row["embedding_model_id"],
            content=row["content"],
            citation_locator=locator,
            keyword_score=max(0.0, float(row["keyword_score"])),
            vector_score=max(0.0, float(row["vector_score"])),
            hybrid_score=max(0.0, float(row["hybrid_score"])),
            conflict_key=row["conflict_key"],
        )
