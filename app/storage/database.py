"""
PostgreSQL and pgvector connection management.

The pool is shared by the application, but it never stores user or
session state. User and session identifiers must be supplied explicitly
to authorization-aware repository queries.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from typing import Any, Iterator

from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import settings


Row = dict[str, Any]


@dataclass(frozen=True, slots=True)
class DatabaseHealth:
    """Database capabilities required by this application."""

    database: str
    user: str
    postgres_version: str
    pgvector_version: str
    embedding_column_type: str


_pool: ConnectionPool[Connection[Row]] | None = None
_pool_lock = Lock()


def build_connection_info() -> str:
    """Build a PostgreSQL connection string from application settings."""

    return make_conninfo(
        host=settings.POSTGRES_HOST,
        port=settings.POSTGRES_PORT,
        dbname=settings.POSTGRES_DB,
        user=settings.POSTGRES_USER,
        password=settings.POSTGRES_PASSWORD,
        connect_timeout=settings.POSTGRES_CONNECT_TIMEOUT_SECONDS,
        application_name="multi-agent-document-query",
    )


def _configure_connection(connection: Connection[Row]) -> None:
    """Register pgvector types on every newly created connection."""

    register_vector(connection)

    # register_vector() queries PostgreSQL type information and may start
    # a transaction. Pool configuration must leave the connection idle.
    connection.commit()


def _create_pool() -> ConnectionPool[Connection[Row]]:
    """Create a closed pool that will be opened explicitly."""

    if settings.POSTGRES_POOL_MAX_SIZE < settings.POSTGRES_POOL_MIN_SIZE:
        raise ValueError(
            "POSTGRES_POOL_MAX_SIZE must be greater than or equal to "
            "POSTGRES_POOL_MIN_SIZE"
        )

    return ConnectionPool(
        conninfo=build_connection_info(),
        min_size=settings.POSTGRES_POOL_MIN_SIZE,
        max_size=settings.POSTGRES_POOL_MAX_SIZE,
        timeout=settings.POSTGRES_POOL_TIMEOUT_SECONDS,
        kwargs={
            "autocommit": False,
            "row_factory": dict_row,
        },
        configure=_configure_connection,
        check=ConnectionPool.check_connection,
        name="document-query-postgres",
        open=False,
    )


def get_pool() -> ConnectionPool[Connection[Row]]:
    """Return the process-wide lazy connection pool."""

    global _pool

    with _pool_lock:
        if _pool is None or _pool.closed:
            _pool = _create_pool()

        return _pool


def open_pool(
    *,
    wait: bool = True,
) -> ConnectionPool[Connection[Row]]:
    """Open the pool and optionally wait for its connections."""

    pool = get_pool()

    pool.open(
        wait=wait,
        timeout=settings.POSTGRES_CONNECT_TIMEOUT_SECONDS,
    )

    return pool


def close_pool() -> None:
    """Close all connections and clear the shared pool."""

    global _pool

    with _pool_lock:
        pool = _pool
        _pool = None

    if pool is not None and not pool.closed:
        pool.close()


@contextmanager
def database_connection() -> Iterator[Connection[Row]]:
    """
    Yield a pooled database connection.

    A successful context is committed automatically. If an exception
    leaves the context, Psycopg rolls the transaction back before
    returning the connection to the pool.
    """

    pool = open_pool()

    with pool.connection(
        timeout=settings.POSTGRES_POOL_TIMEOUT_SECONDS
    ) as connection:
        yield connection


@contextmanager
def database_transaction() -> Iterator[Connection[Row]]:
    """Yield a connection inside an explicit transaction boundary."""

    with database_connection() as connection:
        with connection.transaction():
            yield connection


def check_database_health() -> DatabaseHealth:
    """
    Verify PostgreSQL, pgvector, the schema and vector dimension.

    This check fails if migration 003 has not been applied.
    """

    query = """
        SELECT
            current_database()::text AS database,
            current_user::text AS database_user,
            current_setting('server_version') AS postgres_version,
            (
                SELECT extension.extversion
                FROM pg_extension AS extension
                WHERE extension.extname = 'vector'
            ) AS pgvector_version,
            (
                SELECT format_type(
                    attribute.atttypid,
                    attribute.atttypmod
                )
                FROM pg_attribute AS attribute
                WHERE attribute.attrelid =
                    to_regclass('public.chunk_embeddings')
                  AND attribute.attname = 'embedding'
                  AND attribute.attnum > 0
                  AND NOT attribute.attisdropped
            ) AS embedding_column_type
    """

    with database_connection() as connection:
        row = connection.execute(query).fetchone()

    if row is None:
        raise RuntimeError("Database health query returned no result")

    if row["pgvector_version"] is None:
        raise RuntimeError("The pgvector extension is not installed")

    expected_type = f"vector({settings.EMBEDDING_DIMENSION})"

    if row["embedding_column_type"] != expected_type:
        raise RuntimeError(
            "Embedding column mismatch: expected "
            f"{expected_type}, "
            f"found {row['embedding_column_type']!r}"
        )

    return DatabaseHealth(
        database=row["database"],
        user=row["database_user"],
        postgres_version=row["postgres_version"],
        pgvector_version=row["pgvector_version"],
        embedding_column_type=row["embedding_column_type"],
    )
