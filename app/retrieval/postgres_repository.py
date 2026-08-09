"""PostgreSQL implementation of the retrieval repository protocols."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from uuid import UUID

import logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)

from app.retrieval.authorization import AuthorizedContext
from app.retrieval.citations import stable_evidence_id
from app.retrieval.search import (
    HYBRID_SEARCH_SQL,
    MANIFEST_SQL,
    RetrievalHit,
)
from app.storage.database import database_connection


REAUTHORIZE_EVIDENCE_SQL = """
SELECT DISTINCT
    uf.user_file_id,
    uf.canonical_document_id AS document_id,
    su.source_unit_id,
    cc.canonical_chunk_id AS chunk_id,
    ce.embedding_model_id
FROM session_manifest_entries AS sme
JOIN sessions AS session_row
ON session_row.session_id = sme.session_id
AND session_row.user_id = sme.user_id
JOIN user_files AS uf
ON uf.user_file_id = sme.user_file_id
AND uf.user_id = sme.user_id
JOIN document_units AS du
ON du.canonical_document_id = uf.canonical_document_id
JOIN source_units AS su
ON su.source_unit_id = du.source_unit_id
JOIN unit_chunks AS uc
ON uc.source_unit_id = su.source_unit_id
JOIN canonical_chunks AS cc
ON cc.canonical_chunk_id = uc.canonical_chunk_id
JOIN chunk_embeddings AS ce
ON ce.canonical_chunk_id = cc.canonical_chunk_id
WHERE sme.session_id = %(session_id)s
AND sme.user_id = %(user_id)s
AND uf.status = 'ready'
AND sme.user_file_id =
    ANY(%(manifest_user_file_ids)s::uuid[])
AND ce.status = 'ready'
AND ce.embedding IS NOT NULL
ORDER BY
    uf.canonical_document_id,
    su.source_unit_id,
    cc.canonical_chunk_id,
    ce.embedding_model_id
"""


class PostgresRetrievalRepository:
    """Authorization-first retrieval using the canonical PostgreSQL schema."""

    async def find_authorized_manifest_ids(
        self,
        context: AuthorizedContext,
    ) -> frozenset[UUID]:
        """Return requested manifest IDs that remain authorized."""

        if not context.authorized_manifest_user_file_ids:
            return frozenset()

        return await asyncio.to_thread(
            self._find_authorized_manifest_ids_sync,
            context,
        )

    def _find_authorized_manifest_ids_sync(
        self,
        context: AuthorizedContext,
    ) -> frozenset[UUID]:
        parameters = {
            "user_id": context.active_user_id,
            "session_id": context.active_session_id,
            "manifest_user_file_ids": list(
                context.authorized_manifest_user_file_ids
            ),
        }

        with database_connection() as connection:
            rows = connection.execute(
                MANIFEST_SQL,
                parameters,
            ).fetchall()

        return frozenset(
            row["user_file_id"]
            for row in rows
        )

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
        """Execute authorization-first keyword/vector hybrid search."""

        if not context.authorized_manifest_user_file_ids:
            return ()

        return await asyncio.to_thread(
            self._hybrid_search_sync,
            context=context,
            task_id=task_id,
            subquestion_id=subquestion_id,
            candidate_document_ids=candidate_document_ids,
            query=query,
            query_embedding=query_embedding,
            embedding_model_id=embedding_model_id,
            top_k=top_k,
            keyword_weight=keyword_weight,
            vector_weight=vector_weight,
        )

    def _hybrid_search_sync(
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
        import logging
        logger = logging.getLogger(__name__)
        
        from app.config import settings
        from app.storage.hashing import build_profile_id
        chunking_profile_id = build_profile_id(
            "chunking-v1",
            {
                "chunk_size": settings.CHUNK_SIZE,
                "chunk_overlap": settings.CHUNK_OVERLAP,
                "strategy": "typed-table-or-ordered-character-window",
            },
        )

        logger.debug(f"[_hybrid_search] user_id={context.active_user_id}, session_id={context.active_session_id}, manifest_ids={list(context.authorized_manifest_user_file_ids)}, embedding_model_id={embedding_model_id}, chunking_profile_id={chunking_profile_id}")

        parameters = {
            "user_id": context.active_user_id,
            "session_id": context.active_session_id,
            "manifest_user_file_ids": list(
                context.authorized_manifest_user_file_ids
            ),
            "candidate_document_ids": list(
                candidate_document_ids
            ),
            "query": query,
            "query_embedding": list(query_embedding),
            "embedding_model_id": embedding_model_id,
            "chunking_profile_id": chunking_profile_id,
            "top_k": top_k,
            "keyword_weight": keyword_weight,
            "vector_weight": vector_weight,
        }

        with database_connection() as connection:
            rows = connection.execute(
                HYBRID_SEARCH_SQL,
                parameters,
            ).fetchall()

        logger.debug(f"[_hybrid_search] SQL returned {len(rows)} rows")

        hits = []

        for row in rows:
            document_id = row["document_id"]
            source_unit_id = row["source_unit_id"]
            chunk_id = row["chunk_id"]
            row_embedding_model_id = row["embedding_model_id"]

            evidence_id = stable_evidence_id(
                document_id=document_id,
                source_unit_id=source_unit_id,
                chunk_id=chunk_id,
                embedding_model_id=row_embedding_model_id,
            )

            locator = row["citation_locator"] or {}

            if not isinstance(locator, dict):
                raise TypeError(
                    "citation_locator must be a JSON object"
                )

            hits.append(
                RetrievalHit(
                    evidence_id=evidence_id,
                    task_id=task_id,
                    subquestion_id=subquestion_id,
                    user_file_id=row["user_file_id"],
                    original_filename=row.get("original_filename", ""),
                    document_id=document_id,
                    source_unit_id=source_unit_id,
                    chunk_id=chunk_id,
                    embedding_model_id=row_embedding_model_id,
                    content=row["content"],
                    citation_locator=locator,
                    keyword_score=float(row["keyword_score"]),
                    vector_score=float(row["vector_score"]),
                    hybrid_score=float(row["hybrid_score"]),
                    conflict_key=row["conflict_key"],
                )
            )

        return tuple(hits)

    async def reauthorize_evidence(
        self,
        *,
        context: AuthorizedContext,
        evidence_ids: Sequence[UUID],
    ) -> frozenset[UUID]:
        """Recompute and return requested evidence IDs still authorized."""

        requested = frozenset(evidence_ids)

        if (
            not requested
            or not context.authorized_manifest_user_file_ids
        ):
            return frozenset()

        currently_authorized = await asyncio.to_thread(
            self._load_authorized_evidence_ids_sync,
            context,
        )

        return requested & currently_authorized

    def _load_authorized_evidence_ids_sync(
        self,
        context: AuthorizedContext,
    ) -> frozenset[UUID]:
        parameters = {
            "user_id": context.active_user_id,
            "session_id": context.active_session_id,
            "manifest_user_file_ids": list(
                context.authorized_manifest_user_file_ids
            ),
        }

        with database_connection() as connection:
            rows = connection.execute(
                REAUTHORIZE_EVIDENCE_SQL,
                parameters,
            ).fetchall()

        return frozenset(
            stable_evidence_id(
                document_id=row["document_id"],
                source_unit_id=row["source_unit_id"],
                chunk_id=row["chunk_id"],
                embedding_model_id=row["embedding_model_id"],
            )
            for row in rows
        )