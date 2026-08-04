import os
import sys
import asyncio
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from app.storage.models import Base

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Default to a local dev database if not provided
DATABASE_URL = os.getenv(
    "DATABASE_URL", 
    "postgresql+psycopg://app_user:app_password@localhost:5432/document_query"
)

# Async engine for performance
engine = create_async_engine(
    DATABASE_URL,
    echo=False,
    future=True
)

# Session factory
async_session = sessionmaker(
    engine, class_=AsyncSession, expire_on_commit=False
)

from sqlalchemy import text

async def init_models():
    """Initialize database models."""
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pgcrypto;"))
        await conn.run_sync(Base.metadata.create_all)

async def get_db():
    """Dependency for FastAPI or other services to get DB session."""
    async with async_session() as session:
        yield session
