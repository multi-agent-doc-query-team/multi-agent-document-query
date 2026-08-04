"""Public interfaces for authorized retrieval and citations."""

from app.retrieval.authorization import (
    AuthorizationError,
    AuthorizedContext,
    AuthorizationScope,
    ManifestRepository,
)
from app.retrieval.citations import (
    Citation,
    CitationAuthorizationError,
    CitationRepository,
    CitationResolver,
    stable_evidence_id,
)
from app.retrieval.search import (
    EvidenceGap,
    EvidenceStatus,
    HYBRID_SEARCH_SQL,
    MANIFEST_SQL,
    QueryEmbedder,
    QueryReformulator,
    RetrievalHit,
    RetrievalPolicy,
    RetrievalRepository,
    RetrievalRequest,
    RetrievalService,
    Subquestion,
    SubquestionResult,
)
from app.retrieval.adapters import (
    DeterministicHashEmbedder,
    DeterministicReformulator,
    REFERENCE_EMBEDDING_MODEL_ID,
)
from app.retrieval.postgres import PostgresRetrievalRepository

__all__ = [
    "AuthorizationError",
    "AuthorizedContext",
    "AuthorizationScope",
    "ManifestRepository",
    "Citation",
    "CitationAuthorizationError",
    "CitationRepository",
    "CitationResolver",
    "stable_evidence_id",
    "EvidenceGap",
    "EvidenceStatus",
    "HYBRID_SEARCH_SQL",
    "MANIFEST_SQL",
    "QueryEmbedder",
    "QueryReformulator",
    "RetrievalHit",
    "RetrievalPolicy",
    "RetrievalRepository",
    "RetrievalRequest",
    "RetrievalService",
    "Subquestion",
    "SubquestionResult",
    "DeterministicHashEmbedder",
    "DeterministicReformulator",
    "REFERENCE_EMBEDDING_MODEL_ID",
    "PostgresRetrievalRepository",
]
