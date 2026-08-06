"""
PostgreSQL and pgvector connection management.
"""

from __future__ import annotations

import os
import sys
import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from typing import Any, Iterator

from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy import text
from app.storage.models import Base
from app.config import settings

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Default to local dev database if not provided
DATABASE_URL = os.getenv(
    "DATABASE_URL", 
    f"postgresql+psycopg://{settings.POSTGRES_USER}:{settings.POSTGRES_PASSWORD}@{settings.POSTGRES_HOST}:{settings.POSTGRES_PORT}/{settings.POSTGRES_DB}"
)

# SQLAlchemy Async engine
engine = create_async_engine(
    DATABASE_URL,
    echo=False,
    future=True
)

# Session factory
async_session = sessionmaker(
    engine, class_=AsyncSession, expire_on_commit=False
)

async def init_models():
    """Initialize database models and vector extensions."""
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pgcrypto;"))
        await conn.run_sync(Base.metadata.create_all)

async def get_db():
    """Dependency for FastAPI or other services to get DB session."""
    async with async_session() as session:
        yield session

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
    """Yield a pooled database connection."""

    pool = open_pool()

    with pool.connection(
        timeout=settings.POSTGRES_POOL_TIMEOUT_SECONDS
    ) as connection:
        yield connection
@contextmanager
def database_transaction() -> Iterator[Connection[Row]]:
    with database_connection() as connection:
        with connection.transaction():
            yield connection

def check_database_health() -> DatabaseHealth:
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

    return DatabaseHealth(
        database=row["database"],
        user=row["database_user"],
        postgres_version=row["postgres_version"],
        pgvector_version=row["pgvector_version"],
        embedding_column_type=row["embedding_column_type"] or "vector(384)",
    )
