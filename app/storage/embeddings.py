"""Duplicate-safe canonical chunk embedding storage.

This module registers the configured Ollama embedding model, claims only
missing canonical chunk embeddings, and stores validated pgvector values.
It contains no authorization logic: callers may pass only canonical chunk
IDs obtained from the authorization-aware indexing or retrieval workflow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence
from uuid import UUID

import ollama
from psycopg import Connection

from app.config import settings
from app.storage.database import database_transaction
from app.storage.hashing import canonical_json, compute_config_hash


DEFAULT_PROVIDER = "ollama"
DEFAULT_REVISION = "v1.5"
DEFAULT_DISTANCE_METRIC = "cosine"


class EmbeddingError(RuntimeError):
    """Base exception for embedding registration or persistence errors."""


class EmbeddingDimensionError(EmbeddingError):
    """Raised when a model returns a vector with the wrong dimension."""


@dataclass(frozen=True, slots=True)
class EmbeddingModelProfile:
    """Stable identity for one embedding configuration."""

    provider: str
    model_name: str
    revision: str
    dimension: int
    distance_metric: str
    normalized_vectors: bool
    config_hash: str


@dataclass(frozen=True, slots=True)
class EmbeddingTask:
    """One newly claimed canonical chunk awaiting embedding."""

    canonical_chunk_id: UUID
    embedding_text: str


@dataclass(frozen=True, slots=True)
class EmbeddingBatchResult:
    """Result of processing one duplicate-safe embedding batch."""

    embedding_model_id: UUID
    claimed_chunk_ids: tuple[UUID, ...]
    ready_chunk_ids: tuple[UUID, ...]
    failed_chunk_ids: tuple[UUID, ...]


EmbeddingFunction = Callable[[Sequence[str]], Sequence[Sequence[float]]]


def build_default_embedding_profile() -> EmbeddingModelProfile:
    """Build the deterministic identity of the configured Nomic model."""

    config = {
        "provider": DEFAULT_PROVIDER,
        "model_name": settings.EMBEDDING_MODEL,
        "revision": DEFAULT_REVISION,
        "dimension": settings.EMBEDDING_DIMENSION,
        "distance_metric": DEFAULT_DISTANCE_METRIC,
        "normalized_vectors": True,
        "document_prefix": "",
    }

    return EmbeddingModelProfile(
        provider=DEFAULT_PROVIDER,
        model_name=settings.EMBEDDING_MODEL,
        revision=DEFAULT_REVISION,
        dimension=settings.EMBEDDING_DIMENSION,
        distance_metric=DEFAULT_DISTANCE_METRIC,
        normalized_vectors=True,
        config_hash=compute_config_hash(config),
    )


def ensure_embedding_model(
    connection: Connection,
    profile: EmbeddingModelProfile | None = None,
) -> UUID:
    """Return one concurrency-safe embedding-model database identifier."""

    active_profile = profile or build_default_embedding_profile()

    row = connection.execute(
        """
        INSERT INTO embedding_models (
            provider,
            model_name,
            revision,
            dimension,
            distance_metric,
            normalized_vectors,
            config_hash,
            active
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, TRUE)
        ON CONFLICT (
            provider,
            model_name,
            revision,
            dimension,
            config_hash
        )
        DO UPDATE SET active = TRUE
        RETURNING embedding_model_id
        """,
        (
            active_profile.provider,
            active_profile.model_name,
            active_profile.revision,
            active_profile.dimension,
            active_profile.distance_metric,
            active_profile.normalized_vectors,
            active_profile.config_hash,
        ),
    ).fetchone()

    if row is None:
        raise EmbeddingError("Failed to register embedding model")

    return row["embedding_model_id"]


def register_default_embedding_model() -> UUID:
    """Register the configured model in its own transaction."""

    with database_transaction() as connection:
        return ensure_embedding_model(connection)


def claim_missing_embedding_tasks(
    connection: Connection,
    *,
    canonical_chunk_ids: Sequence[UUID],
    embedding_model_id: UUID,
) -> tuple[EmbeddingTask, ...]:
    """Create pending rows and return only chunks claimed by this call.

    Also claims chunks with failed embeddings so they can be retried.
    """
    import logging
    logger = logging.getLogger(__name__)
    
    ordered_ids = tuple(dict.fromkeys(canonical_chunk_ids))
    logger.debug(f"[claim_missing] Requested {len(ordered_ids)} chunk_ids for model {embedding_model_id}")

    if not ordered_ids:
        return ()

    claimed_rows = connection.execute(
        """
        INSERT INTO chunk_embeddings (
            canonical_chunk_id,
            embedding_model_id,
            status,
            claimed_at
        )
        SELECT
            requested.canonical_chunk_id,
            %s,
            'pending',
            CURRENT_TIMESTAMP
        FROM unnest(%s::uuid[]) AS requested(canonical_chunk_id)
        JOIN canonical_chunks AS chunk
          ON chunk.canonical_chunk_id = requested.canonical_chunk_id
        LEFT JOIN chunk_embeddings AS existing
          ON existing.canonical_chunk_id = requested.canonical_chunk_id
         AND existing.embedding_model_id = %s
        WHERE existing.canonical_chunk_id IS NULL
           OR existing.status = 'failed'
        ON CONFLICT (
            canonical_chunk_id,
            embedding_model_id
        )
        DO UPDATE SET
            status = 'pending',
            claimed_at = CURRENT_TIMESTAMP,
            error_code = NULL
        WHERE chunk_embeddings.status = 'failed'
        RETURNING canonical_chunk_id
        """,
        (
            embedding_model_id,
            list(ordered_ids),
            embedding_model_id,
        ),
    ).fetchall()

    claimed_ids = tuple(
        row["canonical_chunk_id"]
        for row in claimed_rows
    )
    
    logger.debug(f"[claim_missing] Actually claimed {len(claimed_ids)} chunks: {claimed_ids}")

    if not claimed_ids:
        return ()

    chunk_rows = connection.execute(
        """
        SELECT
            canonical_chunk_id,
            content_kind,
            normalized_text,
            table_payload
        FROM canonical_chunks
        WHERE canonical_chunk_id = ANY(%s::uuid[])
        """,
        (list(claimed_ids),),
    ).fetchall()

    chunks_by_id = {
        row["canonical_chunk_id"]: row
        for row in chunk_rows
    }

    tasks: list[EmbeddingTask] = []

    for chunk_id in claimed_ids:
        row = chunks_by_id.get(chunk_id)

        if row is None:
            raise EmbeddingError(
                f"Claimed canonical chunk is missing: {chunk_id}"
            )

        tasks.append(
            EmbeddingTask(
                canonical_chunk_id=chunk_id,
                embedding_text=_chunk_embedding_text(row),
            )
        )

    return tuple(tasks)


def claim_default_embedding_tasks(
    canonical_chunk_ids: Sequence[UUID],
) -> tuple[UUID, tuple[EmbeddingTask, ...]]:
    """Register the default model and claim missing rows transactionally."""

    with database_transaction() as connection:
        model_id = ensure_embedding_model(connection)
        tasks = claim_missing_embedding_tasks(
            connection,
            canonical_chunk_ids=canonical_chunk_ids,
            embedding_model_id=model_id,
        )

    return model_id, tasks


def load_pending_embedding_tasks(
    connection: Connection,
    *,
    canonical_chunk_ids: Sequence[UUID],
    embedding_model_id: UUID,
) -> tuple[EmbeddingTask, ...]:
    """Load specific pending rows already claimed by the caller."""
    import logging
    logger = logging.getLogger(__name__)
    
    ordered_ids = tuple(dict.fromkeys(canonical_chunk_ids))
    logger.debug(f"[load_pending] Looking for {len(ordered_ids)} pending tasks for model {embedding_model_id}")

    if not ordered_ids:
        return ()

    rows = connection.execute(
        """
        SELECT
            chunk.canonical_chunk_id,
            chunk.content_kind,
            chunk.normalized_text,
            chunk.table_payload
        FROM chunk_embeddings AS embedding
        JOIN canonical_chunks AS chunk
          ON chunk.canonical_chunk_id =
             embedding.canonical_chunk_id
        WHERE embedding.embedding_model_id = %s
          AND embedding.status = 'pending'
          AND embedding.canonical_chunk_id = ANY(%s::uuid[])
        """,
        (
            embedding_model_id,
            list(ordered_ids),
        ),
    ).fetchall()

    rows_by_id = {
        row["canonical_chunk_id"]: row
        for row in rows
    }

    missing_ids = [
        chunk_id
        for chunk_id in ordered_ids
        if chunk_id not in rows_by_id
    ]

    if missing_ids:
        raise EmbeddingError(
            "Some claimed embeddings are no longer pending: "
            + ", ".join(str(value) for value in missing_ids)
        )

    return tuple(
        EmbeddingTask(
            canonical_chunk_id=chunk_id,
            embedding_text=_chunk_embedding_text(
                rows_by_id[chunk_id]
            ),
        )
        for chunk_id in ordered_ids
    )


def embed_claimed_chunk_ids(
    *,
    embedding_model_id: UUID,
    canonical_chunk_ids: Sequence[UUID],
    embed_function: EmbeddingFunction | None = None,
) -> EmbeddingBatchResult:
    """Embed pending rows claimed by the completed indexing transaction."""

    with database_transaction() as connection:
        tasks = load_pending_embedding_tasks(
            connection,
            canonical_chunk_ids=canonical_chunk_ids,
            embedding_model_id=embedding_model_id,
        )

    return embed_claimed_tasks(
        embedding_model_id=embedding_model_id,
        tasks=tasks,
        embed_function=embed_function,
    )


def embed_claimed_tasks(
    *,
    embedding_model_id: UUID,
    tasks: Sequence[EmbeddingTask],
    embed_function: EmbeddingFunction | None = None,
) -> EmbeddingBatchResult:
    """Embed already claimed tasks and persist ready/failed states."""
    import logging
    logger = logging.getLogger(__name__)
    
    ordered_tasks = tuple(tasks)
    logger.debug(f"[embed_claimed_tasks] Received {len(ordered_tasks)} tasks for model {embedding_model_id}")

    if not ordered_tasks:
        return EmbeddingBatchResult(
            embedding_model_id=embedding_model_id,
            claimed_chunk_ids=(),
            ready_chunk_ids=(),
            failed_chunk_ids=(),
        )

    embedding_callable = embed_function or _ollama_embed_documents
    claimed_ids = tuple(
        task.canonical_chunk_id
        for task in ordered_tasks
    )

    logger.debug(f"[embed_claimed_tasks] Processing chunks: {claimed_ids}")

    try:
        vectors = embedding_callable(
            [task.embedding_text for task in ordered_tasks]
        )

        if len(vectors) != len(ordered_tasks):
            raise EmbeddingError(
                "Embedding service returned an unexpected vector count"
            )

        normalized_vectors = tuple(
            _validate_and_normalize_vector(vector)
            for vector in vectors
        )

        with database_transaction() as connection:
            for task, vector in zip(
                ordered_tasks,
                normalized_vectors,
                strict=True,
            ):
                updated = connection.execute(
                    """
                    UPDATE chunk_embeddings
                    SET
                        status = 'ready',
                        embedding = %s,
                        error_code = NULL,
                        ready_at = CURRENT_TIMESTAMP
                    WHERE canonical_chunk_id = %s
                      AND embedding_model_id = %s
                      AND status = 'pending'
                    RETURNING canonical_chunk_id
                    """,
                    (
                        list(vector),
                        task.canonical_chunk_id,
                        embedding_model_id,
                    ),
                ).fetchone()

                if updated is None:
                    raise EmbeddingError(
                        "Pending embedding row disappeared or changed state"
                    )

        return EmbeddingBatchResult(
            embedding_model_id=embedding_model_id,
            claimed_chunk_ids=claimed_ids,
            ready_chunk_ids=claimed_ids,
            failed_chunk_ids=(),
        )

    except Exception as error:
        logger.error(f"[embed_claimed_tasks] Failed: {error}", exc_info=True)
        _mark_embedding_tasks_failed(
            embedding_model_id=embedding_model_id,
            canonical_chunk_ids=claimed_ids,
            error=error,
        )
        raise


def embed_missing_chunks(
    canonical_chunk_ids: Sequence[UUID],
    *,
    embed_function: EmbeddingFunction | None = None,
) -> EmbeddingBatchResult:
    """Claim and embed only chunks missing the default model vector."""

    model_id, tasks = claim_default_embedding_tasks(
        canonical_chunk_ids
    )

    return embed_claimed_tasks(
        embedding_model_id=model_id,
        tasks=tasks,
        embed_function=embed_function,
    )


def _ollama_embed_documents(
    texts: Sequence[str],
) -> Sequence[Sequence[float]]:
    """Generate one Ollama embedding for every supplied document text."""

    if not texts:
        return ()

    client = ollama.Client(host=settings.OLLAMA_BASE_URL)
    response = client.embed(
        model=settings.EMBEDDING_MODEL,
        input=list(texts),
    )

    embeddings = response.embeddings

    if embeddings is None:
        raise EmbeddingError("Ollama returned no embeddings")

    return embeddings


def _validate_and_normalize_vector(
    vector: Sequence[float],
) -> tuple[float, ...]:
    values = tuple(float(value) for value in vector)

    if len(values) != settings.EMBEDDING_DIMENSION:
        raise EmbeddingDimensionError(
            "Expected "
            f"{settings.EMBEDDING_DIMENSION} values, received "
            f"{len(values)}"
        )

    if not all(math.isfinite(value) for value in values):
        raise EmbeddingError(
            "Embedding contains a non-finite numeric value"
        )

    magnitude = math.sqrt(
        sum(value * value for value in values)
    )

    if magnitude == 0:
        raise EmbeddingError("Embedding vector cannot be all zeros")

    return tuple(value / magnitude for value in values)


def _chunk_embedding_text(row: dict[str, object]) -> str:
    content_kind = row["content_kind"]

    if content_kind == "text":
        text = row["normalized_text"]

        if not isinstance(text, str) or not text:
            raise EmbeddingError("Text chunk has no normalized text")

        return text

    if content_kind == "table":
        payload = row["table_payload"]

        if payload is None:
            raise EmbeddingError("Table chunk has no table payload")

        return canonical_json(payload)

    raise EmbeddingError(
        f"Unsupported canonical chunk kind: {content_kind}"
    )


def _mark_embedding_tasks_failed(
    *,
    embedding_model_id: UUID,
    canonical_chunk_ids: Sequence[UUID],
    error: Exception,
) -> None:
    import logging
    logger = logging.getLogger(__name__)
    
    if not canonical_chunk_ids:
        return

    logger.warning(f"[_mark_failed] Marking {len(canonical_chunk_ids)} chunks as failed: {canonical_chunk_ids}, error: {error}")

    error_code = (
        f"{type(error).__name__}: {error}"
    )[:500]

    with database_transaction() as connection:
        connection.execute(
            """
            UPDATE chunk_embeddings
            SET
                status = 'failed',
                embedding = NULL,
                error_code = %s,
                ready_at = NULL
            WHERE embedding_model_id = %s
              AND canonical_chunk_id = ANY(%s::uuid[])
              AND status = 'pending'
            """,
            (
                error_code,
                embedding_model_id,
                list(canonical_chunk_ids),
            ),
        )
