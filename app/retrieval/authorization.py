"""Immutable user/session scope and manifest authorization.

PROVISIONAL: Replace local contracts after Intern 2 freezes app.contracts.
"""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict, field_validator


class AuthorizationError(Exception):
    """Raised when identity or manifest authorization fails."""


class AuthorizedContext(BaseModel):
    """Server-provided immutable retrieval authority."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    active_user_id: UUID
    active_session_id: UUID
    authorized_manifest_user_file_ids: tuple[UUID, ...]

    @field_validator("authorized_manifest_user_file_ids")
    @classmethod
    def validate_manifest_ids(
        cls,
        value: tuple[UUID, ...],
    ) -> tuple[UUID, ...]:
        if len(value) != len(set(value)):
            raise ValueError(
                "authorized_manifest_user_file_ids contains duplicates"
            )

        return value


class ManifestRepository(Protocol):
    """Interface implemented by the PostgreSQL retrieval repository."""

    async def find_authorized_manifest_ids(
        self,
        context: AuthorizedContext,
    ) -> frozenset[UUID]:
        """Return owned, ready user-file IDs in the active session."""


class AuthorizationScope:
    """Validates immutable identity and current-session manifest scope."""

    def __init__(
        self,
        repository: ManifestRepository,
    ) -> None:
        self._repository = repository

    async def validate(
        self,
        context: AuthorizedContext,
    ) -> frozenset[UUID]:
        supplied = frozenset(
            context.authorized_manifest_user_file_ids
        )

        if not supplied:
            return frozenset()

        authorized = (
            await self._repository.find_authorized_manifest_ids(
                context
            )
        )

        if authorized != supplied:
            unauthorized = supplied - authorized
            missing = ", ".join(
                sorted(str(item) for item in unauthorized)
            )

            raise AuthorizationError(
                "The manifest contains user files that are not "
                "owned, ready, and present in the active session. "
                f"Rejected IDs: {missing or 'unknown'}"
            )

        return authorized