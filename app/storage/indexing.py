"""Transactional indexing and canonical-content reuse.

This module performs deterministic PostgreSQL indexing without LLM
decisions. Shared canonical content is accessible only through private
user and session ownership records.
"""

from __future__ import annotations

import os
import logging
from contextlib import contextmanager
from dataclasses import dataclass

logger = logging.getLogger(__name__)
from pathlib import Path
from typing import Iterator, Literal, Sequence
from uuid import UUID, uuid4

from psycopg import Connection
from psycopg.types.json import Jsonb

from app.config import settings
from app.contracts import Chunk, ParsedDocument
from app.storage.database import database_transaction
from app.storage.embeddings import (
    claim_missing_embedding_tasks,
    ensure_embedding_model,
)
from app.storage.hashing import (
    build_profile_id,
    compute_chunk_hash,
    compute_normalized_document_hash,
    compute_raw_file_hash,
    compute_unit_hash,
    normalize_payload,
    normalize_text,
)


DuplicateKind = Literal[
    "new",
    "exact_file_reuse",
    "normalized_document_reuse",
    "partial_content_reuse",
]


class IndexingError(RuntimeError):
    """Base exception for deterministic indexing failures."""


class SessionOwnershipError(IndexingError):
    """Raised when the session does not belong to the supplied user."""


class ProcessingProfileMismatch(IndexingError):
    """Raised when an exact raw file has an incompatible profile."""


@dataclass(frozen=True, slots=True)
class IndexingProfiles:
    """Versioned profiles controlling deterministic reuse."""

    processing_profile_id: str
    normalization_profile_id: str
    chunking_profile_id: str


@dataclass(frozen=True, slots=True)
class ReuseStatistics:
    """Counts of newly created and reused canonical records."""

    raw_file_reused: bool
    canonical_document_reused: bool
    ownership_reused: bool
    new_units: int
    reused_units: int
    new_chunks: int
    reused_chunks: int


@dataclass(frozen=True, slots=True)
class IndexingResult:
    """Safe indexing result returned to the application."""

    user_file_id: UUID
    canonical_document_id: UUID
    raw_file_hash: str
    duplicate_kind: DuplicateKind
    statistics: ReuseStatistics
    canonical_chunk_ids: tuple[UUID, ...]
    embedding_model_id: UUID
    claimed_embedding_chunk_ids: tuple[UUID, ...]


@dataclass(frozen=True, slots=True)
class UserSession:
    """Identifiers for one simulated user and private session."""

    user_id: UUID
    session_id: UUID


@dataclass(frozen=True, slots=True)
class _PreparedUnit:
    external_unit_id: str
    unit_kind: str
    unit_hash: str
    normalized_payload: dict[str, object]
    locator: dict[str, object]
    display_label: str


@dataclass(frozen=True, slots=True)
class _PreparedChunk:
    external_unit_id: str
    content_kind: Literal["text", "table"]
    chunk_hash: str
    normalized_text: str | None
    table_payload: object | None
    char_start: int | None
    char_end: int | None


@dataclass(frozen=True, slots=True)
class _StoredRawObject:
    object_key: str
    path: Path
    raw_file_hash: str
    created: bool


def create_simulated_user_session(display_name: str) -> UserSession:
    """Create a unique simulated user and their first private session."""

    cleaned_name = display_name.strip()

    if not cleaned_name:
        raise ValueError("display_name cannot be empty")

    with database_transaction() as connection:
        user_row = connection.execute(
            """
            INSERT INTO users (display_name)
            VALUES (%s)
            RETURNING user_id
            """,
            (cleaned_name,),
        ).fetchone()

        if user_row is None:
            raise IndexingError("Failed to create simulated user")

        session_row = connection.execute(
            """
            INSERT INTO sessions (user_id)
            VALUES (%s)
            RETURNING session_id
            """,
            (user_row["user_id"],),
        ).fetchone()

        if session_row is None:
            raise IndexingError("Failed to create private session")

    return UserSession(
        user_id=user_row["user_id"],
        session_id=session_row["session_id"],
    )


def create_private_session(user_id: UUID | str) -> UUID:
    """Create another private session for an existing simulated user."""

    normalized_user_id = _as_uuid(user_id, "user_id")

    with database_transaction() as connection:
        row = connection.execute(
            """
            INSERT INTO sessions (user_id)
            SELECT user_id
            FROM users
            WHERE user_id = %s
            RETURNING session_id
            """,
            (normalized_user_id,),
        ).fetchone()

        if row is None:
            raise IndexingError("The supplied user does not exist")

    return row["session_id"]


def build_indexing_profiles(
    parsed_document: ParsedDocument,
) -> IndexingProfiles:
    """Build deterministic profile identifiers for this document."""

    normalization_profile_id = build_profile_id(
        "normalization-v1",
        {
            "unicode": "NFKC",
            "newlines": "LF",
            "horizontal_whitespace": "collapsed",
            "empty_lines": "collapsed",
        },
    )

    chunking_profile_id = build_profile_id(
        "chunking-v1",
        {
            "chunk_size": settings.CHUNK_SIZE,
            "chunk_overlap": settings.CHUNK_OVERLAP,
            "strategy": "typed-table-or-ordered-character-window",
        },
    )

    processing_profile_id = build_profile_id(
        "processing-v1",
        {
            "parser_version": parsed_document.parser_version,
            "detected_type": parsed_document.detected_type,
            "normalization_profile_id": normalization_profile_id,
            "chunking_profile_id": chunking_profile_id,
        },
    )

    return IndexingProfiles(
        processing_profile_id=processing_profile_id,
        normalization_profile_id=normalization_profile_id,
        chunking_profile_id=chunking_profile_id,
    )


def build_default_chunks(
    parsed_document: ParsedDocument,
) -> list[Chunk]:
    """Create deterministic fallback chunks for parsed source units."""

    chunk_size = settings.CHUNK_SIZE
    chunk_overlap = settings.CHUNK_OVERLAP

    if chunk_size <= 0:
        raise ValueError("CHUNK_SIZE must be greater than zero")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "CHUNK_OVERLAP must be non-negative and smaller than CHUNK_SIZE"
        )

    step = chunk_size - chunk_overlap
    chunks: list[Chunk] = []

    for source_unit in parsed_document.source_units:
        declared_content_kind = str(
            source_unit.metadata.get("content_kind", "")
        ).strip().lower()
        table_payload = source_unit.metadata.get("table_payload")
        requires_table_payload = (
            declared_content_kind == "table"
            or source_unit.unit_type in {"sheet", "row_group"}
        )

        if requires_table_payload:
            if table_payload is None:
                raise ValueError(
                    "Structured source unit requires "
                    "metadata.table_payload: "
                    f"{source_unit.unit_id}"
                )

            normalized_table = normalize_payload(table_payload)
            stable_hash = compute_chunk_hash(
                content_kind="table",
                table_payload=normalized_table,
            )

            chunks.append(
                Chunk(
                    chunk_id=f"chunk_{stable_hash[:16]}_0",
                    unit_id=source_unit.unit_id,
                    document_id=parsed_document.document_id,
                    content=normalize_text(source_unit.content),
                    metadata={
                        "content_kind": "table",
                        "table_payload": normalized_table,
                    },
                )
            )
            continue

        content = normalize_text(source_unit.content)

        if not content:
            continue

        start = 0
        ordinal = 0

        while start < len(content):
            end = min(start + chunk_size, len(content))
            chunk_content = content[start:end]

            stable_hash = compute_chunk_hash(
                content_kind="text",
                normalized_text=chunk_content,
            )

            chunks.append(
                Chunk(
                    chunk_id=f"chunk_{stable_hash[:16]}_{ordinal}",
                    unit_id=source_unit.unit_id,
                    document_id=parsed_document.document_id,
                    content=chunk_content,
                    metadata={
                        "content_kind": "text",
                        "char_start": start,
                        "char_end": end,
                    },
                )
            )

            if end >= len(content):
                break

            start += step
            ordinal += 1

    return chunks


def index_parsed_document(
    *,
    user_id: UUID | str,
    session_id: UUID | str,
    filename: str,
    media_type: str | None,
    file_bytes: bytes,
    parsed_document: ParsedDocument,
    chunks: Sequence[Chunk] | None = None,
    profiles: IndexingProfiles | None = None,
    object_store_root: Path | None = None,
) -> IndexingResult:
    """Index one parsed file with canonical reuse and private ownership."""

    normalized_user_id = _as_uuid(user_id, "user_id")
    normalized_session_id = _as_uuid(session_id, "session_id")
    cleaned_filename = filename.strip()

    if not cleaned_filename:
        raise ValueError("filename cannot be empty")

    if not isinstance(file_bytes, bytes):
        raise TypeError("file_bytes must be bytes")






    if chunks is not None and profiles is None:
        raise ValueError(
            "profiles must be supplied when custom chunks are supplied"
        )

    if chunks is None and profiles is not None:
        raise ValueError(
            "custom profiles must be supplied together with custom chunks"
        )

    active_profiles = (
        profiles
        if profiles is not None
        else build_indexing_profiles(parsed_document)
    )

    active_chunks = (
        list(chunks)
        if chunks is not None
        else build_default_chunks(parsed_document)
    )




    prepared_units = _prepare_units(
        parsed_document,
        active_profiles,
    )
    prepared_chunks = _prepare_chunks(
        parsed_document,
        active_chunks,
    )

    raw_file_hash = compute_raw_file_hash(file_bytes)

    ordered_unit_hashes = [
        unit.unit_hash
        for unit in prepared_units
    ]

    normalized_document_hash = compute_normalized_document_hash(
        document_type=parsed_document.detected_type,
        normalized_content=(
            parsed_document.complete_normalized_content
        ),
        ordered_unit_hashes=ordered_unit_hashes,
    )

    ordered_manifest = [
        {
            "ordinal": ordinal,
            "unit_hash": unit.unit_hash,
            "unit_kind": unit.unit_kind,
        }
        for ordinal, unit in enumerate(prepared_units)
    ]

    with _authorized_object_transaction(
        user_id=normalized_user_id,
        session_id=normalized_session_id,
        raw_file_hash=raw_file_hash,
        file_bytes=file_bytes,
        object_store_root=object_store_root,
    ) as (connection, object_key):

        raw_insert = connection.execute(
            """
            INSERT INTO raw_file_objects (
                raw_file_hash,
                size_bytes,
                object_key,
                media_type,
                processing_profile_id
            )
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT DO NOTHING
            RETURNING
                raw_file_hash,
                processing_profile_id,
                canonical_document_id
            """,
            (
                raw_file_hash,
                len(file_bytes),
                object_key,
                media_type,
                active_profiles.processing_profile_id,
            ),
        ).fetchone()

        raw_file_reused = raw_insert is None
        existing_raw = raw_insert

        if existing_raw is None:
            existing_raw = connection.execute(
                """
                SELECT
                    raw_file_hash,
                    size_bytes,
                    object_key,
                    processing_profile_id,
                    canonical_document_id
                FROM raw_file_objects
                WHERE raw_file_hash = %s
                """,
                (raw_file_hash,),
            ).fetchone()

            if existing_raw is None:
                raise IndexingError(
                    "Raw-file lookup failed after conflict"
                )

            if (
                existing_raw["size_bytes"] != len(file_bytes)
                or existing_raw["object_key"] != object_key
            ):
                raise IndexingError(
                    "Existing raw-file metadata is inconsistent"
                )

        if (
            existing_raw["processing_profile_id"]
            != active_profiles.processing_profile_id
        ):
            raise ProcessingProfileMismatch(
                "The exact raw file exists under an incompatible "
                "processing profile"
            )

        document_insert = connection.execute(
            """
            INSERT INTO canonical_documents (
                normalized_document_hash,
                processing_profile_id,
                document_type,
                ordered_manifest
            )
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (
                normalized_document_hash,
                processing_profile_id
            )
            DO NOTHING
            RETURNING canonical_document_id
            """,
            (
                normalized_document_hash,
                active_profiles.processing_profile_id,
                parsed_document.detected_type,
                Jsonb(ordered_manifest),
            ),
        ).fetchone()

        canonical_document_reused = document_insert is None

        if document_insert is not None:
            canonical_document_id = document_insert[
                "canonical_document_id"
            ]
        else:
            document_row = connection.execute(
                """
                SELECT canonical_document_id
                FROM canonical_documents
                WHERE normalized_document_hash = %s
                  AND processing_profile_id = %s
                """,
                (
                    normalized_document_hash,
                    active_profiles.processing_profile_id,
                ),
            ).fetchone()

            if document_row is None:
                raise IndexingError(
                    "Canonical document lookup failed after conflict"
                )

            canonical_document_id = document_row[
                "canonical_document_id"
            ]

        if (
            existing_raw is not None
            and existing_raw["canonical_document_id"] is not None
            and existing_raw["canonical_document_id"]
            != canonical_document_id
        ):
            logger.warning(
                "Raw file points to a different canonical document (likely due to a parser update). Updating canonical document id."
            )

        connection.execute(
            """
            UPDATE raw_file_objects
            SET canonical_document_id = %s
            WHERE raw_file_hash = %s
              AND (
                  canonical_document_id IS NULL
                  OR canonical_document_id = %s
              )
            """,
            (
                canonical_document_id,
                raw_file_hash,
                canonical_document_id,
            ),
        )

        if canonical_document_reused:
            new_units = 0
            reused_units = len(prepared_units)
            new_chunks = 0
            reused_chunks = len(prepared_chunks)
            canonical_chunk_ids = _load_document_chunk_ids(
                connection,
                canonical_document_id=canonical_document_id,
                chunking_profile_id=(
                    active_profiles.chunking_profile_id
                ),
            )
        else:
            (
                new_units,
                reused_units,
                new_chunks,
                reused_chunks,
                canonical_chunk_ids,
            ) = _store_units_and_chunks(
                connection,
                canonical_document_id=canonical_document_id,
                prepared_units=prepared_units,
                prepared_chunks=prepared_chunks,
                profiles=active_profiles,
            )

        embedding_model_id = ensure_embedding_model(connection)
        claimed_embedding_tasks = claim_missing_embedding_tasks(
            connection,
            canonical_chunk_ids=canonical_chunk_ids,
            embedding_model_id=embedding_model_id,
        )
        claimed_embedding_chunk_ids = tuple(
            task.canonical_chunk_id
            for task in claimed_embedding_tasks
        )

        ownership_insert = connection.execute(
            """
            INSERT INTO user_files (
                user_id,
                canonical_document_id,
                raw_file_hash,
                original_filename,
                detected_type,
                status,
                ready_at
            )
            VALUES (
                %s,
                %s,
                %s,
                %s,
                %s,
                'ready',
                CURRENT_TIMESTAMP
            )
            ON CONFLICT DO NOTHING
            RETURNING user_file_id
            """,
            (
                normalized_user_id,
                canonical_document_id,
                raw_file_hash,
                cleaned_filename,
                parsed_document.detected_type,
            ),
        ).fetchone()

        ownership_reused = ownership_insert is None

        if ownership_insert is not None:
            user_file_id = ownership_insert["user_file_id"]
        else:
            existing_ownership = connection.execute(
                """
                SELECT
                    user_file_id,
                    raw_file_hash,
                    canonical_document_id
                FROM user_files
                WHERE user_id = %s
                  AND (
                      raw_file_hash = %s
                      OR canonical_document_id = %s
                  )
                ORDER BY
                    CASE
                        WHEN raw_file_hash = %s THEN 0
                        ELSE 1
                    END
                LIMIT 1
                """,
                (
                    normalized_user_id,
                    raw_file_hash,
                    canonical_document_id,
                    raw_file_hash,
                ),
            ).fetchone()

            if existing_ownership is None:
                raise IndexingError(
                    "Ownership lookup failed after conflict"
                )

            user_file_id = existing_ownership["user_file_id"]

            connection.execute(
                """
                UPDATE user_files
                SET
                    canonical_document_id = %s,
                    status = 'ready',
                    error_code = NULL,
                    ready_at = CURRENT_TIMESTAMP
                WHERE user_file_id = %s
                  AND user_id = %s
                """,
                (
                    canonical_document_id,
                    user_file_id,
                    normalized_user_id,
                ),
            )

        connection.execute(
            """
            INSERT INTO session_manifest_entries (
                session_id,
                user_id,
                user_file_id
            )
            VALUES (%s, %s, %s)
            ON CONFLICT (session_id, user_file_id)
            DO NOTHING
            """,
            (
                normalized_session_id,
                normalized_user_id,
                user_file_id,
            ),
        )

        duplicate_kind = _classify_duplicate(
            raw_file_reused=raw_file_reused,
            canonical_document_reused=(
                canonical_document_reused
            ),
            reused_units=reused_units,
            reused_chunks=reused_chunks,
        )

        connection.execute(
            """
            INSERT INTO audit_events (
                event_type,
                user_id,
                session_id,
                user_file_id,
                canonical_document_id,
                details
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (
                "file_indexed",
                normalized_user_id,
                normalized_session_id,
                user_file_id,
                canonical_document_id,
                Jsonb(
                    {
                        "duplicate_kind": duplicate_kind,
                        "raw_file_reused": raw_file_reused,
                        "canonical_document_reused": (
                            canonical_document_reused
                        ),
                        "ownership_reused": ownership_reused,
                        "new_units": new_units,
                        "reused_units": reused_units,
                        "new_chunks": new_chunks,
                        "reused_chunks": reused_chunks,
                        "embedding_model_id": str(
                            embedding_model_id
                        ),
                        "claimed_embeddings": len(
                            claimed_embedding_chunk_ids
                        ),
                    }
                ),
            ),
        )

    return IndexingResult(
        user_file_id=user_file_id,
        canonical_document_id=canonical_document_id,
        raw_file_hash=raw_file_hash,
        duplicate_kind=duplicate_kind,
        statistics=ReuseStatistics(
            raw_file_reused=raw_file_reused,
            canonical_document_reused=(
                canonical_document_reused
            ),
            ownership_reused=ownership_reused,
            new_units=new_units,
            reused_units=reused_units,
            new_chunks=new_chunks,
            reused_chunks=reused_chunks,
        ),
        canonical_chunk_ids=tuple(canonical_chunk_ids),
        embedding_model_id=embedding_model_id,
        claimed_embedding_chunk_ids=(
            claimed_embedding_chunk_ids
        ),
    )


def _prepare_units(
    parsed_document: ParsedDocument,
    profiles: IndexingProfiles,
) -> list[_PreparedUnit]:
    prepared: list[_PreparedUnit] = []
    seen_unit_ids: set[str] = set()

    for source_unit in parsed_document.source_units:
        external_unit_id = source_unit.unit_id

        if not external_unit_id.strip():
            raise ValueError("SourceUnit.unit_id cannot be empty")

        if external_unit_id in seen_unit_ids:
            raise ValueError(
                "Duplicate SourceUnit.unit_id detected: "
                f"{external_unit_id}"
            )

        seen_unit_ids.add(external_unit_id)

        table_payload = source_unit.metadata.get("table_payload")
        normalized_payload: dict[str, object] = {
            "content": normalize_text(source_unit.content),
        }

        if table_payload is not None:
            normalized_payload["table_payload"] = normalize_payload(
                table_payload
            )

        unit_hash = compute_unit_hash(
            unit_kind=source_unit.unit_type,
            normalized_payload=normalized_payload,
        )

        citation_metadata = {
            key: value
            for key, value in source_unit.metadata.items()
            if key != "table_payload"
        }

        locator = {
            "citation": source_unit.citation_locator,
            "metadata": normalize_payload(citation_metadata),
        }

        prepared.append(
            _PreparedUnit(
                external_unit_id=external_unit_id,
                unit_kind=source_unit.unit_type,
                unit_hash=unit_hash,
                normalized_payload=normalized_payload,
                locator=locator,
                display_label=source_unit.citation_locator,
            )
        )

    return prepared


def _prepare_chunks(
    parsed_document: ParsedDocument,
    chunks: Sequence[Chunk],
) -> list[_PreparedChunk]:
    valid_unit_ids = {
        source_unit.unit_id
        for source_unit in parsed_document.source_units
    }

    prepared: list[_PreparedChunk] = []

    for chunk in chunks:
        if chunk.unit_id not in valid_unit_ids:
            raise ValueError(
                f"Chunk references an unknown unit: {chunk.unit_id}"
            )

        if chunk.document_id != parsed_document.document_id:
            raise ValueError(
                "Chunk document_id does not match ParsedDocument"
            )

        content_kind = str(
            chunk.metadata.get("content_kind", "text")
        ).strip().lower()

        char_start = _optional_non_negative_integer(
            chunk.metadata.get("char_start"),
            "char_start",
        )
        char_end = _optional_non_negative_integer(
            chunk.metadata.get("char_end"),
            "char_end",
        )

        if (
            char_start is not None
            and char_end is not None
            and char_end < char_start
        ):
            raise ValueError(
                "char_end must be greater than or equal to char_start"
            )

        if content_kind == "text":
            normalized_chunk_text = normalize_text(chunk.content)

            chunk_hash = compute_chunk_hash(
                content_kind="text",
                normalized_text=normalized_chunk_text,
            )

            prepared.append(
                _PreparedChunk(
                    external_unit_id=chunk.unit_id,
                    content_kind="text",
                    chunk_hash=chunk_hash,
                    normalized_text=normalized_chunk_text,
                    table_payload=None,
                    char_start=char_start,
                    char_end=char_end,
                )
            )

        elif content_kind == "table":
            table_payload = chunk.metadata.get("table_payload")

            if table_payload is None:
                raise ValueError(
                    "Table chunk requires metadata.table_payload"
                )

            normalized_table = normalize_payload(table_payload)

            chunk_hash = compute_chunk_hash(
                content_kind="table",
                table_payload=normalized_table,
            )

            prepared.append(
                _PreparedChunk(
                    external_unit_id=chunk.unit_id,
                    content_kind="table",
                    chunk_hash=chunk_hash,
                    normalized_text=None,
                    table_payload=normalized_table,
                    char_start=char_start,
                    char_end=char_end,
                )
            )

        else:
            raise ValueError(
                "Chunk content_kind must be 'text' or 'table'"
            )

    return prepared


def _store_units_and_chunks(
    connection: Connection,
    *,
    canonical_document_id: UUID,
    prepared_units: Sequence[_PreparedUnit],
    prepared_chunks: Sequence[_PreparedChunk],
    profiles: IndexingProfiles,
) -> tuple[int, int, int, int, list[UUID]]:
    chunks_by_unit: dict[str, list[_PreparedChunk]] = {}

    for chunk in prepared_chunks:
        chunks_by_unit.setdefault(
            chunk.external_unit_id,
            [],
        ).append(chunk)

    new_units = 0
    reused_units = 0
    new_chunks = 0
    reused_chunks = 0
    canonical_chunk_ids: list[UUID] = []

    for unit_ordinal, unit in enumerate(prepared_units):
        unit_insert = connection.execute(
            """
            INSERT INTO source_units (
                unit_hash,
                normalization_profile_id,
                unit_kind,
                normalized_payload
            )
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (
                unit_hash,
                normalization_profile_id
            )
            DO NOTHING
            RETURNING source_unit_id
            """,
            (
                unit.unit_hash,
                profiles.normalization_profile_id,
                unit.unit_kind,
                Jsonb(unit.normalized_payload),
            ),
        ).fetchone()

        if unit_insert is not None:
            source_unit_id = unit_insert["source_unit_id"]
            new_units += 1
        else:
            unit_row = connection.execute(
                """
                SELECT source_unit_id
                FROM source_units
                WHERE unit_hash = %s
                  AND normalization_profile_id = %s
                """,
                (
                    unit.unit_hash,
                    profiles.normalization_profile_id,
                ),
            ).fetchone()

            if unit_row is None:
                raise IndexingError(
                    "Source unit lookup failed after conflict"
                )

            source_unit_id = unit_row["source_unit_id"]
            reused_units += 1

        connection.execute(
            """
            INSERT INTO document_units (
                canonical_document_id,
                source_unit_id,
                ordinal,
                locator,
                display_label
            )
            VALUES (%s, %s, %s, %s, %s)
            """,
            (
                canonical_document_id,
                source_unit_id,
                unit_ordinal,
                Jsonb(unit.locator),
                unit.display_label,
            ),
        )

        unit_chunks = chunks_by_unit.get(
            unit.external_unit_id,
            [],
        )

        for chunk_ordinal, chunk in enumerate(unit_chunks):
            chunk_insert = connection.execute(
                """
                INSERT INTO canonical_chunks (
                    chunk_hash,
                    chunking_profile_id,
                    content_kind,
                    normalized_text,
                    table_payload
                )
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (
                    chunk_hash,
                    chunking_profile_id
                )
                DO NOTHING
                RETURNING canonical_chunk_id
                """,
                (
                    chunk.chunk_hash,
                    profiles.chunking_profile_id,
                    chunk.content_kind,
                    chunk.normalized_text,
                    (
                        Jsonb(chunk.table_payload)
                        if chunk.table_payload is not None
                        else None
                    ),
                ),
            ).fetchone()

            if chunk_insert is not None:
                canonical_chunk_id = chunk_insert[
                    "canonical_chunk_id"
                ]
                new_chunks += 1
            else:
                chunk_row = connection.execute(
                    """
                    SELECT canonical_chunk_id
                    FROM canonical_chunks
                    WHERE chunk_hash = %s
                      AND chunking_profile_id = %s
                    """,
                    (
                        chunk.chunk_hash,
                        profiles.chunking_profile_id,
                    ),
                ).fetchone()

                if chunk_row is None:
                    raise IndexingError(
                        "Canonical chunk lookup failed after conflict"
                    )

                canonical_chunk_id = chunk_row[
                    "canonical_chunk_id"
                ]
                reused_chunks += 1

            canonical_chunk_ids.append(canonical_chunk_id)

            mapping_insert = connection.execute(
                """
                INSERT INTO unit_chunks (
                    source_unit_id,
                    canonical_chunk_id,
                    chunking_profile_id,
                    ordinal,
                    char_start,
                    char_end
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (
                    source_unit_id,
                    chunking_profile_id,
                    ordinal
                )
                DO NOTHING
                RETURNING
                    canonical_chunk_id,
                    char_start,
                    char_end
                """,
                (
                    source_unit_id,
                    canonical_chunk_id,
                    profiles.chunking_profile_id,
                    chunk_ordinal,
                    chunk.char_start,
                    chunk.char_end,
                ),
            ).fetchone()

            if mapping_insert is None:
                existing_mapping = connection.execute(
                    """
                    SELECT
                        canonical_chunk_id,
                        char_start,
                        char_end
                    FROM unit_chunks
                    WHERE source_unit_id = %s
                      AND chunking_profile_id = %s
                      AND ordinal = %s
                    """,
                    (
                        source_unit_id,
                        profiles.chunking_profile_id,
                        chunk_ordinal,
                    ),
                ).fetchone()

                if existing_mapping is None:
                    raise IndexingError(
                        "Unit-to-chunk mapping lookup failed "
                        "after conflict"
                    )

                if (
                    existing_mapping["canonical_chunk_id"]
                    != canonical_chunk_id
                    or existing_mapping["char_start"]
                    != chunk.char_start
                    or existing_mapping["char_end"]
                    != chunk.char_end
                ):
                    raise IndexingError(
                        "Existing unit-to-chunk mapping conflicts "
                        "with the deterministic chunk result"
                    )

    return (
        new_units,
        reused_units,
        new_chunks,
        reused_chunks,
        list(dict.fromkeys(canonical_chunk_ids)),
    )


def _load_document_chunk_ids(
    connection: Connection,
    *,
    canonical_document_id: UUID,
    chunking_profile_id: str,
) -> list[UUID]:
    rows = connection.execute(
        """
        SELECT DISTINCT unit_chunk.canonical_chunk_id
        FROM document_units AS document_unit
        JOIN unit_chunks AS unit_chunk
          ON unit_chunk.source_unit_id =
             document_unit.source_unit_id
        WHERE document_unit.canonical_document_id = %s
          AND unit_chunk.chunking_profile_id = %s
        ORDER BY unit_chunk.canonical_chunk_id
        """,
        (
            canonical_document_id,
            chunking_profile_id,
        ),
    ).fetchall()

    return [
        row["canonical_chunk_id"]
        for row in rows
    ]
def _require_session_ownership(
    connection: Connection,
    *,
    user_id: UUID,
    session_id: UUID,
) -> None:
    row = connection.execute(
        """
        SELECT 1
        FROM sessions
        WHERE session_id = %s
          AND user_id = %s
        """,
        (
            session_id,
            user_id,
        ),
    ).fetchone()

    if row is None:
        raise SessionOwnershipError(
            "The session does not belong to the supplied user"
        )


@contextmanager
def _authorized_object_transaction(
    *,
    user_id: UUID,
    session_id: UUID,
    raw_file_hash: str,
    file_bytes: bytes,
    object_store_root: Path | None,
) -> Iterator[tuple[Connection, str]]:
    """Authorize, lock, store and index one raw object safely."""

    stored_object: _StoredRawObject | None = None

    with database_transaction() as connection:
        _require_session_ownership(
            connection,
            user_id=user_id,
            session_id=session_id,
        )

        # Serialize indexing of the same exact raw-file hash. This
        # prevents two workers from racing on the filesystem and row.
        connection.execute(
            """
            SELECT pg_advisory_xact_lock(
                hashtextextended(%s, 0)
            )
            """,
            (raw_file_hash,),
        )

        stored_object = _store_raw_file_once(
            raw_file_hash=raw_file_hash,
            file_bytes=file_bytes,
            object_store_root=object_store_root,
        )

        try:
            yield connection, stored_object.object_key
        except BaseException:
            if stored_object.created:
                _remove_created_raw_file(stored_object)
            raise


def _store_raw_file_once(
    *,
    raw_file_hash: str,
    file_bytes: bytes,
    object_store_root: Path | None,
) -> _StoredRawObject:
    root = (
        object_store_root
        if object_store_root is not None
        else settings.DATA_DIR / "objects"
    )

    target_directory = root / raw_file_hash[:2]
    target_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    target_path = target_directory / raw_file_hash

    created = False

    if target_path.exists():
        existing_hash = compute_raw_file_hash(
            target_path.read_bytes()
        )

        if existing_hash != raw_file_hash:
            raise IndexingError(
                "Hash-addressed object contains unexpected data"
            )
    else:
        temporary_path = (
            target_directory
            / f".{raw_file_hash}.{uuid4().hex}.tmp"
        )

        try:
            with temporary_path.open("xb") as temporary_file:
                temporary_file.write(file_bytes)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            os.replace(temporary_path, target_path)
            created = True
        finally:
            temporary_path.unlink(missing_ok=True)

        stored_hash = compute_raw_file_hash(
            target_path.read_bytes()
        )

        if stored_hash != raw_file_hash:
            target_path.unlink(missing_ok=True)
            raise IndexingError(
                "Atomic object write failed hash verification"
            )

    try:
        object_key = target_path.relative_to(
            settings.PROJECT_ROOT
        ).as_posix()
    except ValueError:
        object_key = str(target_path.resolve())

    return _StoredRawObject(
        object_key=object_key,
        path=target_path,
        raw_file_hash=raw_file_hash,
        created=created,
    )


def _remove_created_raw_file(
    stored_object: _StoredRawObject,
) -> None:
    """Remove a newly created object after transaction failure."""

    if not stored_object.created:
        return

    if not stored_object.path.exists():
        return

    stored_hash = compute_raw_file_hash(
        stored_object.path.read_bytes()
    )

    if stored_hash != stored_object.raw_file_hash:
        raise IndexingError(
            "Refusing to remove an object with unexpected content"
        )

    stored_object.path.unlink(missing_ok=True)


def _classify_duplicate(
    *,
    raw_file_reused: bool,
    canonical_document_reused: bool,
    reused_units: int,
    reused_chunks: int,
) -> DuplicateKind:
    if raw_file_reused:
        return "exact_file_reuse"

    if canonical_document_reused:
        return "normalized_document_reuse"

    if reused_units > 0 or reused_chunks > 0:
        return "partial_content_reuse"

    return "new"


def _as_uuid(
    value: UUID | str,
    field_name: str,
) -> UUID:
    if isinstance(value, UUID):
        return value

    try:
        return UUID(str(value))
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{field_name} must be a valid UUID"
        ) from error


def _optional_non_negative_integer(
    value: object,
    field_name: str,
) -> int | None:
    if value is None:
        return None

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{field_name} must be an integer or None"
        )

    if value < 0:
        raise ValueError(
            f"{field_name} cannot be negative"
        )

    return value
