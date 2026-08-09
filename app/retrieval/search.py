"""Authorization-first PostgreSQL and pgvector retrieval.

Only chunks that pass user, session, ready-status, and manifest
authorization may enter keyword or vector ranking.

PROVISIONAL: Repository and packet contracts must be aligned with
Intern 2 and Intern 4 when their final implementations are available.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol, Sequence
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

import logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)

from app.retrieval.authorization import (
    AuthorizedContext,
    AuthorizationScope,
)


class FrozenModel(BaseModel):
    """Immutable base model for retrieval contracts."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )


class Subquestion(FrozenModel):
    """One planner subquestion retrieved independently."""

    task_id: str = Field(
        min_length=1,
        max_length=100,
    )

    subquestion_id: str = Field(
        min_length=1,
        max_length=100,
    )

    text: str = Field(
        min_length=1,
        max_length=4000,
    )

    candidate_document_ids: tuple[UUID, ...] = ()


class RetrievalRequest(FrozenModel):
    """Complete request sent by Agent 2 to retrieval."""

    request_id: UUID
    context: AuthorizedContext

    subquestions: tuple[Subquestion, ...] = Field(
        min_length=1,
        max_length=20,
    )

    top_k: int = Field(
        default=8,
        ge=1,
        le=50,
    )

    minimum_score: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
    )


class RetrievalHit(FrozenModel):
    """One authorized piece of retrieved evidence."""

    evidence_id: UUID

    task_id: str
    subquestion_id: str

    user_file_id: UUID
    document_id: UUID
    source_unit_id: UUID
    chunk_id: UUID
    embedding_model_id: UUID

    content: str
    citation_locator: dict
    original_filename: str = ""

    keyword_score: float = Field(ge=0.0)
    vector_score: float = Field(ge=0.0)
    hybrid_score: float = Field(ge=0.0)

    conflict_key: str | None = None


class EvidenceStatus(StrEnum):
    """Possible deterministic retrieval outcomes."""

    SUFFICIENT = "sufficient"
    WEAK = "weak"
    MISSING = "missing"
    CONFLICT = "conflict"


class EvidenceGap(FrozenModel):
    """Precise explanation of missing or weak evidence."""

    task_id: str
    subquestion_id: str
    reason: str

    reformulations_used: int = Field(
        ge=0,
        le=2,
    )


class SubquestionResult(FrozenModel):
    """Retrieval result for one planner subquestion."""

    task_id: str
    subquestion_id: str
    query_used: str

    status: EvidenceStatus

    hits: tuple[RetrievalHit, ...]
    gap: EvidenceGap | None = None

    conflicting_evidence_ids: tuple[UUID, ...] = ()

    retrieval_attempts: int = Field(
        ge=1,
        le=3,
    )


MANIFEST_SQL = """
SELECT DISTINCT
    sme.user_file_id
FROM session_manifest_entries AS sme
JOIN sessions AS session_row
ON session_row.session_id = sme.session_id
AND session_row.user_id = %(user_id)s
JOIN user_files AS uf
ON uf.user_file_id = sme.user_file_id
WHERE sme.session_id = %(session_id)s
AND uf.user_id = %(user_id)s
AND uf.status = 'ready'
AND sme.user_file_id =
    ANY(%(manifest_user_file_ids)s::uuid[])
"""


# TODO: Filter unit_chunks by chunking_profile_id when multiple chunking
# profiles are supported. The current demonstration uses one global profile.
HYBRID_SEARCH_SQL = """
WITH authorized_chunks AS MATERIALIZED (
    SELECT
        uf.user_file_id,
        uf.original_filename,
        uf.canonical_document_id AS document_id,
        su.source_unit_id,
        du.locator AS citation_locator,
        NULL::text AS conflict_key,
        cc.canonical_chunk_id AS chunk_id,
        COALESCE(
            cc.normalized_text,
            cc.table_payload::text
        ) AS content,
        ce.embedding_model_id,
        ce.embedding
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
    AND uc.chunking_profile_id = %(chunking_profile_id)s
    AND ce.embedding_model_id = %(embedding_model_id)s
    AND ce.status = 'ready'
    AND ce.embedding IS NOT NULL
    AND (
        cardinality(%(candidate_document_ids)s::uuid[]) = 0
        OR uf.canonical_document_id = ANY(%(candidate_document_ids)s::uuid[])
        OR uf.user_file_id = ANY(%(candidate_document_ids)s::uuid[])
    )
),
scored AS (
    SELECT
        *,
        ts_rank_cd(
            to_tsvector('english', content),
            plainto_tsquery('english', %(query)s)
        )::double precision AS keyword_score,
        (
            1.0 /
            (
                1.0 +
                (embedding <=> %(query_embedding)s::vector)
            )
        )::double precision AS vector_score
    FROM authorized_chunks
),
ranked AS (
    SELECT
        *,
        (
            %(keyword_weight)s * keyword_score +
            %(vector_weight)s * vector_score
        ) AS hybrid_score
    FROM scored
)
SELECT *
FROM ranked
ORDER BY
    hybrid_score DESC,
    source_unit_id ASC,
    chunk_id ASC
LIMIT %(top_k)s
"""


class RetrievalRepository(Protocol):
    """Database operations required by retrieval."""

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
        """Return only authorized retrieval hits."""


class QueryEmbedder(Protocol):
    """Adapter for the team's query-embedding service."""

    @property
    def model_id(self) -> UUID:
        """Return the database embedding-model identifier."""

    async def embed_query(
        self,
        text: str,
    ) -> Sequence[float]:
        """Convert a query into an embedding vector."""


class QueryReformulator(Protocol):
    """Adapter for bounded query reformulation."""

    async def reformulate(
        self,
        *,
        original: str,
        previous_query: str,
        attempt: int,
    ) -> str:
        """Return new wording without changing authorization."""


class RetrievalPolicy(FrozenModel):
    """Deterministic ranking weights and retry limits."""

    keyword_weight: float = Field(
        default=0.40,
        ge=0.0,
        le=1.0,
    )

    vector_weight: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
    )

    max_reformulations: int = Field(
        default=2,
        ge=0,
        le=2,
    )

    def model_post_init(
        self,
        __context,
    ) -> None:
        total = self.keyword_weight + self.vector_weight

        if abs(total - 1.0) > 1e-9:
            raise ValueError(
                "keyword and vector weights must total 1.0"
            )


class RetrievalService:
    """Runs authorization before retrieval and bounds retries."""

    def __init__(
        self,
        *,
        authorization_scope: AuthorizationScope,
        repository: RetrievalRepository,
        embedder: QueryEmbedder,
        reformulator: QueryReformulator,
        policy: RetrievalPolicy | None = None,
    ) -> None:
        self._authorization_scope = authorization_scope
        self._repository = repository
        self._embedder = embedder
        self._reformulator = reformulator
        self._policy = policy or RetrievalPolicy()

    async def retrieve(
        self,
        request: RetrievalRequest,
    ) -> tuple[SubquestionResult, ...]:
        """Retrieve evidence for every planned subquestion."""

        # Authorization must succeed before embeddings or search.
        await self._authorization_scope.validate(
            request.context
        )

        results: list[SubquestionResult] = []

        for subquestion in request.subquestions:
            result = await self._retrieve_subquestion(
                request=request,
                subquestion=subquestion,
            )

            results.append(result)

        return tuple(results)

    async def _retrieve_subquestion(
        self,
        *,
        request: RetrievalRequest,
        subquestion: Subquestion,
    ) -> SubquestionResult:
        import logging
        logger = logging.getLogger(__name__)
        
        original_query = subquestion.text
        current_query = original_query

        latest_hits: tuple[RetrievalHit, ...] = ()
        attempts = 0

        logger.debug(f"[_retrieve_subquestion] Starting for task={subquestion.task_id}, query={original_query[:60]}")

        for attempt_index in range(
            self._policy.max_reformulations + 1
        ):
            attempts = attempt_index + 1

            query_embedding = (
                await self._embedder.embed_query(
                    current_query
                )
            )

            embedder_model_id = self._embedder.model_id
            logger.debug(f"[_retrieve_subquestion] Attempt {attempt_index+1}: embedder_model_id={embedder_model_id}, query={current_query[:60]}")

            latest_hits = (
                await self._repository.hybrid_search(
                    context=request.context,
                    task_id=subquestion.task_id,
                    subquestion_id=(
                        subquestion.subquestion_id
                    ),
                    candidate_document_ids=(
                        subquestion.candidate_document_ids
                    ),
                    query=current_query,
                    query_embedding=query_embedding,
                    embedding_model_id=(
                        embedder_model_id
                    ),
                    top_k=request.top_k,
                    keyword_weight=(
                        self._policy.keyword_weight
                    ),
                    vector_weight=(
                        self._policy.vector_weight
                    ),
                )
            )

            logger.debug(f"[_retrieve_subquestion] Attempt {attempt_index+1}: got {len(latest_hits)} hits")
            for i, hit in enumerate(latest_hits):
                logger.debug(f"  Hit {i}: evidence_id={hit.evidence_id}, hybrid_score={hit.hybrid_score:.3f}")

            strong_hits = tuple(
                hit
                for hit in latest_hits
                if hit.hybrid_score
                >= request.minimum_score
            )

            if strong_hits:
                latest_hits = strong_hits
                break

            if (
                attempt_index
                < self._policy.max_reformulations
            ):
                current_query = (
                    await self._reformulator.reformulate(
                        original=original_query,
                        previous_query=current_query,
                        attempt=attempt_index + 1,
                    )
                )

        return self._build_result(
            subquestion=subquestion,
            query_used=current_query,
            hits=latest_hits,
            attempts=attempts,
            minimum_score=request.minimum_score,
        )

    @staticmethod
    def _build_result(
        *,
        subquestion: Subquestion,
        query_used: str,
        hits: tuple[RetrievalHit, ...],
        attempts: int,
        minimum_score: float,
    ) -> SubquestionResult:
        conflict_groups: dict[str, list[UUID]] = {}

        for hit in hits:
            if hit.conflict_key is None:
                continue

            conflict_groups.setdefault(
                hit.conflict_key,
                [],
            ).append(hit.evidence_id)

        conflict_ids = tuple(
            evidence_id
            for group in conflict_groups.values()
            if len(group) > 1
            for evidence_id in group
        )

        if conflict_ids:
            status = EvidenceStatus.CONFLICT
            gap = None

        elif any(
            hit.hybrid_score >= minimum_score
            for hit in hits
        ):
            status = EvidenceStatus.SUFFICIENT
            gap = None

        elif hits:
            status = EvidenceStatus.WEAK

            gap = EvidenceGap(
                task_id=subquestion.task_id,
                subquestion_id=(
                    subquestion.subquestion_id
                ),
                reason=(
                    "Authorized evidence was found, but "
                    "it did not meet the minimum score."
                ),
                reformulations_used=attempts - 1,
            )

        else:
            status = EvidenceStatus.MISSING

            gap = EvidenceGap(
                task_id=subquestion.task_id,
                subquestion_id=(
                    subquestion.subquestion_id
                ),
                reason=(
                    "No authorized evidence was found "
                    "in the active ready-file manifest."
                ),
                reformulations_used=attempts - 1,
            )

        return SubquestionResult(
            task_id=subquestion.task_id,
            subquestion_id=subquestion.subquestion_id,
            query_used=query_used,
            status=status,
            hits=hits,
            gap=gap,
            conflicting_evidence_ids=conflict_ids,
            retrieval_attempts=attempts,
        )