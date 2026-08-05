"""Stable evidence IDs and authorized citation resolution.

A citation may be released only when its evidence ID still maps to
owned, ready content in the active session manifest.
"""

from __future__ import annotations

from typing import Protocol, Sequence
from uuid import UUID, uuid5

from pydantic import BaseModel, ConfigDict

from app.retrieval.authorization import AuthorizedContext
from app.retrieval.search import RetrievalHit


EVIDENCE_NAMESPACE = UUID(
    "b934f9c0-71df-43cb-aaf4-c65666429a42"
)


class CitationAuthorizationError(Exception):
    """Raised when evidence fails final reauthorization."""


class Citation(BaseModel):
    """One immutable, authorized source citation."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    evidence_id: UUID
    task_id: str
    subquestion_id: str

    user_file_id: UUID
    document_id: UUID
    source_unit_id: UUID

    locator: dict


def stable_evidence_id(
    *,
    document_id: UUID,
    source_unit_id: UUID,
    chunk_id: UUID,
    embedding_model_id: UUID,
) -> UUID:
    """Create a deterministic evidence ID.

    The same immutable database relationship always produces the
    same evidence ID. Changing the chunk or embedding model produces
    a different ID.
    """

    identity = (
        f"{document_id}:"
        f"{source_unit_id}:"
        f"{chunk_id}:"
        f"{embedding_model_id}"
    )

    return uuid5(
        EVIDENCE_NAMESPACE,
        identity,
    )


class CitationRepository(Protocol):
    """Database operations required for citation authorization."""

    async def reauthorize_evidence(
        self,
        *,
        context: AuthorizedContext,
        evidence_ids: Sequence[UUID],
    ) -> frozenset[UUID]:
        """Return evidence IDs still authorized in this context."""


class CitationResolver:
    """Reauthorizes evidence before creating citations."""

    def __init__(
        self,
        repository: CitationRepository,
    ) -> None:
        self._repository = repository

    async def resolve(
        self,
        *,
        context: AuthorizedContext,
        hits: Sequence[RetrievalHit],
    ) -> tuple[Citation, ...]:
        """Return citations only when every hit remains authorized."""

        if not hits:
            return ()

        expected = frozenset(
            hit.evidence_id
            for hit in hits
        )

        authorized = (
            await self._repository.reauthorize_evidence(
                context=context,
                evidence_ids=tuple(expected),
            )
        )

        if authorized != expected:
            rejected = expected - authorized

            rejected_text = ", ".join(
                sorted(
                    str(evidence_id)
                    for evidence_id in rejected
                )
            )

            raise CitationAuthorizationError(
                "One or more evidence IDs failed final "
                "ownership, session, ready-status, or "
                "manifest reauthorization. "
                f"Rejected IDs: "
                f"{rejected_text or 'unknown'}"
            )

        return tuple(
            Citation(
                evidence_id=hit.evidence_id,
                task_id=hit.task_id,
                subquestion_id=(
                    hit.subquestion_id
                ),
                user_file_id=hit.user_file_id,
                document_id=hit.document_id,
                source_unit_id=(
                    hit.source_unit_id
                ),
                locator=hit.citation_locator,
            )
            for hit in hits
        )