"""SQLAlchemy mappings for the PostgreSQL storage schema.

The SQL migration files remain the authoritative schema definition.
These mappings allow application code to access the migrated tables.
"""

from __future__ import annotations

from sqlalchemy import (
    BigInteger,
    Boolean,
    CHAR,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import declarative_base
from pgvector.sqlalchemy import Vector


Base = declarative_base()

EMBEDDING_DIMENSION = 768


class User(Base):
    __tablename__ = "users"

    user_id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    display_name = Column(Text, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    )


class Session(Base):
    __tablename__ = "sessions"

    session_id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    user_id = Column(
        UUID(as_uuid=True),
        ForeignKey(
            "users.user_id",
            name="fk_sessions_user",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    )

    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "user_id",
            name="uq_sessions_id_user",
        ),
    )


class CanonicalDocument(Base):
    __tablename__ = "canonical_documents"

    canonical_document_id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    normalized_document_hash = Column(CHAR(64), nullable=False)
    processing_profile_id = Column(Text, nullable=False)
    document_type = Column(Text, nullable=False)
    ordered_manifest = Column(
        JSONB,
        nullable=False,
        server_default=text("'[]'::jsonb"),
    )
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    )

    __table_args__ = (
        CheckConstraint(
            "normalized_document_hash ~ '^[0-9a-f]{64}$'",
            name="ck_canonical_document_hash",
        ),
        UniqueConstraint(
            "normalized_document_hash",
            "processing_profile_id",
            name="uq_canonical_document_hash_profile",
        ),
    )


class RawFileObject(Base):
    __tablename__ = "raw_file_objects"

    raw_file_hash = Column(CHAR(64), primary_key=True)
    size_bytes = Column(BigInteger, nullable=False)
    object_key = Column(Text, nullable=False)
    media_type = Column(Text)
    processing_profile_id = Column(Text, nullable=False)
    canonical_document_id = Column(
        UUID(as_uuid=True),
        ForeignKey(
            "canonical_documents.canonical_document_id",
            name="fk_raw_object_canonical_document",
            ondelete="SET NULL",
        ),
    )
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    )

    __table_args__ = (
        CheckConstraint(
            "raw_file_hash ~ '^[0-9a-f]{64}$'",
            name="ck_raw_file_hash",
        ),
        CheckConstraint(
            "size_bytes >= 0",
            name="ck_raw_file_size",
        ),
        UniqueConstraint(
            "object_key",
            name="uq_raw_file_objects_object_key",
        ),
    )


class UserFile(Base):
    __tablename__ = "user_files"

    user_file_id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    user_id = Column(
        UUID(as_uuid=True),
        ForeignKey(
            "users.user_id",
            name="fk_user_files_user",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    canonical_document_id = Column(
        UUID(as_uuid=True),
        ForeignKey(
            "canonical_documents.canonical_document_id",
            name="fk_user_files_canonical_document",
            ondelete="RESTRICT",
        ),
    )
    raw_file_hash = Column(
        CHAR(64),
        ForeignKey(
            "raw_file_objects.raw_file_hash",
            name="fk_user_files_raw_object",
            ondelete="RESTRICT",
        ),
        nullable=False,
    )
    original_filename = Column(Text, nullable=False)
    detected_type = Column(Text, nullable=False)
    status = Column(
        Text,
        nullable=False,
        server_default=text("'pending'"),
    )
    error_code = Column(Text)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    )
    ready_at = Column(DateTime(timezone=True))

    __table_args__ = (
        CheckConstraint(
            """
            status IN (
                'pending',
                'hashing',
                'parsing',
                'indexing',
                'ready',
                'failed'
            )
            """,
            name="ck_user_files_status",
        ),
        CheckConstraint(
            """
            status <> 'ready'
            OR (
                canonical_document_id IS NOT NULL
                AND ready_at IS NOT NULL
            )
            """,
            name="ck_ready_file_has_document",
        ),
        UniqueConstraint(
            "user_file_id",
            "user_id",
            name="uq_user_files_id_user",
        ),
        UniqueConstraint(
            "user_id",
            "raw_file_hash",
            name="uq_user_files_user_raw_hash",
        ),
        Index(
            "uq_user_files_user_document",
            "user_id",
            "canonical_document_id",
            unique=True,
            postgresql_where=text(
                "canonical_document_id IS NOT NULL"
            ),
        ),
        Index(
            "ix_user_files_authorization",
            "user_id",
            "status",
            "user_file_id",
        ),
        Index(
            "ix_user_files_canonical_document",
            "canonical_document_id",
        ),
    )


class SessionManifestEntry(Base):
    __tablename__ = "session_manifest_entries"

    session_id = Column(
        UUID(as_uuid=True),
        primary_key=True,
    )
    user_id = Column(
        UUID(as_uuid=True),
        nullable=False,
    )
    user_file_id = Column(
        UUID(as_uuid=True),
        primary_key=True,
    )
    added_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "user_id"],
            ["sessions.session_id", "sessions.user_id"],
            name="fk_manifest_session_owner",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["user_file_id", "user_id"],
            ["user_files.user_file_id", "user_files.user_id"],
            name="fk_manifest_file_owner",
            ondelete="CASCADE",
        ),
        Index(
            "ix_manifest_authorization",
            "session_id",
            "user_id",
            "user_file_id",
        ),
    )


class SourceUnit(Base):
    __tablename__ = "source_units"

    source_unit_id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    unit_hash = Column(CHAR(64), nullable=False)
    normalization_profile_id = Column(Text, nullable=False)
    unit_kind = Column(Text, nullable=False)
    normalized_payload = Column(JSONB, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    )

    __table_args__ = (
        CheckConstraint(
            "unit_hash ~ '^[0-9a-f]{64}$'",
            name="ck_source_unit_hash",
        ),
        UniqueConstraint(
            "unit_hash",
            "normalization_profile_id",
            name="uq_source_unit_hash_profile",
        ),
    )


class DocumentUnit(Base):
    __tablename__ = "document_units"

    document_unit_id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    canonical_document_id = Column(
        UUID(as_uuid=True),
        ForeignKey(
            "canonical_documents.canonical_document_id",
            name="fk_document_units_document",
            ondelete="CASCADE",
        ),
        nullable=False,
    )
    source_unit_id = Column(
        UUID(as_uuid=True),
        ForeignKey(
            "source_units.source_unit_id",
            name="fk_document_units_source_unit",
            ondelete="RESTRICT",
        ),
        nullable=False,
    )
    ordinal = Column(Integer, nullable=False)
    locator = Column(
        JSONB,
        nullable=False,
        server_default=text("'{}'::jsonb"),
    )
    display_label = Column(Text)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    )

    __table_args__ = (
        CheckConstraint(
            "ordinal >= 0",
            name="ck_document_unit_ordinal",
        ),
        UniqueConstraint(
            "canonical_document_id",
            "ordinal",
            name="uq_document_unit_ordinal",
        ),
        Index(
            "ix_document_units_source_unit",
            "source_unit_id",
        ),
    )


class CanonicalChunk(Base):
    __tablename__ = "canonical_chunks"

    canonical_chunk_id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    chunk_hash = Column(CHAR(64), nullable=False)
    chunking_profile_id = Column(Text, nullable=False)
    content_kind = Column(Text, nullable=False)
    normalized_text = Column(Text)
    table_payload = Column(JSONB)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    )

    __table_args__ = (
        CheckConstraint(
            "chunk_hash ~ '^[0-9a-f]{64}$'",
            name="ck_canonical_chunk_hash",
        ),
        CheckConstraint(
            "content_kind IN ('text', 'table')",
            name="ck_chunk_content_kind",
        ),
        CheckConstraint(
            """
            (
                content_kind = 'text'
                AND normalized_text IS NOT NULL
            )
            OR
            (
                content_kind = 'table'
                AND table_payload IS NOT NULL
            )
            """,
            name="ck_chunk_has_correct_content",
        ),
        UniqueConstraint(
            "chunk_hash",
            "chunking_profile_id",
            name="uq_chunk_hash_profile",
        ),
        UniqueConstraint(
            "canonical_chunk_id",
            "chunking_profile_id",
            name="uq_chunk_id_profile",
        ),
    )


class UnitChunk(Base):
    __tablename__ = "unit_chunks"

    source_unit_id = Column(
        UUID(as_uuid=True),
        ForeignKey(
            "source_units.source_unit_id",
            name="fk_unit_chunks_source_unit",
            ondelete="CASCADE",
        ),
        primary_key=True,
    )
    canonical_chunk_id = Column(
        UUID(as_uuid=True),
        nullable=False,
    )
    chunking_profile_id = Column(
        Text,
        primary_key=True,
    )
    ordinal = Column(
        Integer,
        primary_key=True,
    )
    char_start = Column(Integer)
    char_end = Column(Integer)
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["canonical_chunk_id", "chunking_profile_id"],
            [
                "canonical_chunks.canonical_chunk_id",
                "canonical_chunks.chunking_profile_id",
            ],
            name="fk_unit_chunks_chunk_profile",
            ondelete="RESTRICT",
        ),
        CheckConstraint(
            "ordinal >= 0",
            name="ck_unit_chunk_ordinal",
        ),
        CheckConstraint(
            """
            char_start IS NULL
            OR char_end IS NULL
            OR (
                char_start >= 0
                AND char_end >= char_start
            )
            """,
            name="ck_chunk_offsets",
        ),
        Index(
            "ix_unit_chunks_canonical_chunk",
            "canonical_chunk_id",
        ),
    )


class EmbeddingModel(Base):
    __tablename__ = "embedding_models"

    embedding_model_id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    provider = Column(Text, nullable=False)
    model_name = Column(Text, nullable=False)
    revision = Column(Text, nullable=False)
    dimension = Column(Integer, nullable=False)
    distance_metric = Column(
        Text,
        nullable=False,
        server_default=text("'cosine'"),
    )
    normalized_vectors = Column(
        Boolean,
        nullable=False,
        server_default=text("TRUE"),
    )
    config_hash = Column(CHAR(64), nullable=False)
    active = Column(
        Boolean,
        nullable=False,
        server_default=text("TRUE"),
    )
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    )

    __table_args__ = (
        CheckConstraint(
            f"dimension = {EMBEDDING_DIMENSION}",
            name="ck_embedding_dimension",
        ),
        CheckConstraint(
            "distance_metric = 'cosine'",
            name="ck_embedding_distance",
        ),
        CheckConstraint(
            "config_hash ~ '^[0-9a-f]{64}$'",
            name="ck_embedding_model_config_hash",
        ),
        UniqueConstraint(
            "provider",
            "model_name",
            "revision",
            "dimension",
            "config_hash",
            name="uq_embedding_model_identity",
        ),
    )


class ChunkEmbedding(Base):
    __tablename__ = "chunk_embeddings"

    canonical_chunk_id = Column(
        UUID(as_uuid=True),
        ForeignKey(
            "canonical_chunks.canonical_chunk_id",
            name="fk_chunk_embeddings_chunk",
            ondelete="CASCADE",
        ),
        primary_key=True,
    )
    embedding_model_id = Column(
        UUID(as_uuid=True),
        ForeignKey(
            "embedding_models.embedding_model_id",
            name="fk_chunk_embeddings_model",
            ondelete="RESTRICT",
        ),
        primary_key=True,
    )
    status = Column(
        Text,
        nullable=False,
        server_default=text("'pending'"),
    )
    embedding = Column(Vector(EMBEDDING_DIMENSION))
    error_code = Column(Text)
    claimed_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    )
    ready_at = Column(DateTime(timezone=True))

    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'ready', 'failed')",
            name="ck_embedding_status",
        ),
        CheckConstraint(
            """
            (
                status = 'ready'
                AND embedding IS NOT NULL
                AND ready_at IS NOT NULL
                AND error_code IS NULL
            )
            OR
            (
                status = 'pending'
                AND embedding IS NULL
                AND ready_at IS NULL
            )
            OR
            (
                status = 'failed'
                AND embedding IS NULL
                AND error_code IS NOT NULL
            )
            """,
            name="ck_embedding_state",
        ),
        Index(
            "ix_chunk_embeddings_model_status",
            "embedding_model_id",
            "status",
        ),
    )


class AuditEvent(Base):
    __tablename__ = "audit_events"

    event_id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    event_type = Column(Text, nullable=False)
    user_id = Column(
        UUID(as_uuid=True),
        ForeignKey(
            "users.user_id",
            name="fk_audit_user",
            ondelete="SET NULL",
        ),
    )
    session_id = Column(
        UUID(as_uuid=True),
        ForeignKey(
            "sessions.session_id",
            name="fk_audit_session",
            ondelete="SET NULL",
        ),
    )
    user_file_id = Column(
        UUID(as_uuid=True),
        ForeignKey(
            "user_files.user_file_id",
            name="fk_audit_user_file",
            ondelete="SET NULL",
        ),
    )
    canonical_document_id = Column(
        UUID(as_uuid=True),
        ForeignKey(
            "canonical_documents.canonical_document_id",
            name="fk_audit_document",
            ondelete="SET NULL",
        ),
    )
    canonical_chunk_id = Column(
        UUID(as_uuid=True),
        ForeignKey(
            "canonical_chunks.canonical_chunk_id",
            name="fk_audit_chunk",
            ondelete="SET NULL",
        ),
    )
    details = Column(
        JSONB,
        nullable=False,
        server_default=text("'{}'::jsonb"),
    )
    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    )

    __table_args__ = (
        Index(
            "ix_audit_events_created_at",
            "created_at",
        ),
    )
