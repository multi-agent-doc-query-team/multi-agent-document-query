import uuid
from datetime import datetime
from sqlalchemy import Column, String, Boolean, Integer, ForeignKey, DateTime, JSON, BigInteger, text
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import declarative_base, relationship
from pgvector.sqlalchemy import Vector

Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    user_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    display_name = Column(String, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=datetime.utcnow)

    sessions = relationship("Session", back_populates="user", cascade="all, delete-orphan")
    files = relationship("UserFile", back_populates="user", cascade="all, delete-orphan")


class Session(Base):
    __tablename__ = "sessions"
    session_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=datetime.utcnow)

    user = relationship("User", back_populates="sessions")
    manifest_entries = relationship("SessionManifestEntry", back_populates="session", cascade="all, delete-orphan")


class CanonicalDocument(Base):
    __tablename__ = "canonical_documents"
    canonical_document_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    normalized_document_hash = Column(String(64), nullable=False)
    processing_profile_id = Column(String, nullable=False)
    document_type = Column(String, nullable=False)
    ordered_manifest = Column(JSONB, nullable=False, server_default='[]')
    created_at = Column(DateTime(timezone=True), nullable=False, default=datetime.utcnow)

    raw_files = relationship("RawFileObject", back_populates="canonical_document")
    user_files = relationship("UserFile", back_populates="canonical_document")
    document_units = relationship("DocumentUnit", back_populates="canonical_document", cascade="all, delete-orphan")


class RawFileObject(Base):
    __tablename__ = "raw_file_objects"
    raw_file_hash = Column(String(64), primary_key=True)
    size_bytes = Column(BigInteger, nullable=False)
    object_key = Column(String, nullable=False, unique=True)
    media_type = Column(String)
    processing_profile_id = Column(String, nullable=False)
    canonical_document_id = Column(UUID(as_uuid=True), ForeignKey("canonical_documents.canonical_document_id", ondelete="SET NULL"))
    created_at = Column(DateTime(timezone=True), nullable=False, default=datetime.utcnow)

    canonical_document = relationship("CanonicalDocument", back_populates="raw_files")
    user_files = relationship("UserFile", back_populates="raw_file")


class UserFile(Base):
    __tablename__ = "user_files"
    user_file_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False)
    canonical_document_id = Column(UUID(as_uuid=True), ForeignKey("canonical_documents.canonical_document_id", ondelete="RESTRICT"))
    raw_file_hash = Column(String(64), ForeignKey("raw_file_objects.raw_file_hash", ondelete="RESTRICT"), nullable=False)
    original_filename = Column(String, nullable=False)
    detected_type = Column(String, nullable=False)
    status = Column(String, nullable=False, default='pending')
    error_code = Column(String)
    created_at = Column(DateTime(timezone=True), nullable=False, default=datetime.utcnow)
    ready_at = Column(DateTime(timezone=True))

    user = relationship("User", back_populates="files")
    canonical_document = relationship("CanonicalDocument", back_populates="user_files")
    raw_file = relationship("RawFileObject", back_populates="user_files")


class SessionManifestEntry(Base):
    __tablename__ = "session_manifest_entries"
    session_id = Column(UUID(as_uuid=True), ForeignKey("sessions.session_id", ondelete="CASCADE"), primary_key=True)
    user_file_id = Column(UUID(as_uuid=True), ForeignKey("user_files.user_file_id", ondelete="CASCADE"), primary_key=True)
    user_id = Column(UUID(as_uuid=True), nullable=False)
    added_at = Column(DateTime(timezone=True), nullable=False, default=datetime.utcnow)

    session = relationship("Session", back_populates="manifest_entries")


class SourceUnit(Base):
    __tablename__ = "source_units"
    source_unit_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    unit_hash = Column(String(64), nullable=False)
    normalization_profile_id = Column(String, nullable=False)
    unit_kind = Column(String, nullable=False)
    normalized_payload = Column(JSONB, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=datetime.utcnow)

    document_units = relationship("DocumentUnit", back_populates="source_unit")
    unit_chunks = relationship("UnitChunk", back_populates="source_unit", cascade="all, delete-orphan")


class DocumentUnit(Base):
    __tablename__ = "document_units"
    document_unit_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    canonical_document_id = Column(UUID(as_uuid=True), ForeignKey("canonical_documents.canonical_document_id", ondelete="CASCADE"), nullable=False)
    source_unit_id = Column(UUID(as_uuid=True), ForeignKey("source_units.source_unit_id", ondelete="RESTRICT"), nullable=False)
    ordinal = Column(Integer, nullable=False)
    locator = Column(JSONB, nullable=False, server_default='{}')
    display_label = Column(String)
    created_at = Column(DateTime(timezone=True), nullable=False, default=datetime.utcnow)

    canonical_document = relationship("CanonicalDocument", back_populates="document_units")
    source_unit = relationship("SourceUnit", back_populates="document_units")


class CanonicalChunk(Base):
    __tablename__ = "canonical_chunks"
    canonical_chunk_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chunk_hash = Column(String(64), nullable=False)
    chunking_profile_id = Column(String, nullable=False)
    content_kind = Column(String, nullable=False)
    normalized_text = Column(String)
    table_payload = Column(JSONB)
    created_at = Column(DateTime(timezone=True), nullable=False, default=datetime.utcnow)

    embeddings = relationship("ChunkEmbedding", back_populates="canonical_chunk", cascade="all, delete-orphan")


class UnitChunk(Base):
    __tablename__ = "unit_chunks"
    source_unit_id = Column(UUID(as_uuid=True), ForeignKey("source_units.source_unit_id", ondelete="CASCADE"), primary_key=True)
    canonical_chunk_id = Column(UUID(as_uuid=True), primary_key=True)
    chunking_profile_id = Column(String, primary_key=True)
    ordinal = Column(Integer, nullable=False)
    char_start = Column(Integer)
    char_end = Column(Integer)
    created_at = Column(DateTime(timezone=True), nullable=False, default=datetime.utcnow)

    source_unit = relationship("SourceUnit", back_populates="unit_chunks")


class EmbeddingModel(Base):
    __tablename__ = "embedding_models"
    embedding_model_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    provider = Column(String, nullable=False)
    model_name = Column(String, nullable=False)
    revision = Column(String, nullable=False)
    dimension = Column(Integer, nullable=False)
    distance_metric = Column(String, nullable=False, default='cosine')
    normalized_vectors = Column(Boolean, nullable=False, default=True)
    config_hash = Column(String(64), nullable=False)
    active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=datetime.utcnow)


class ChunkEmbedding(Base):
    __tablename__ = "chunk_embeddings"
    canonical_chunk_id = Column(UUID(as_uuid=True), ForeignKey("canonical_chunks.canonical_chunk_id", ondelete="CASCADE"), primary_key=True)
    embedding_model_id = Column(UUID(as_uuid=True), ForeignKey("embedding_models.embedding_model_id", ondelete="RESTRICT"), primary_key=True)
    status = Column(String, nullable=False, default='pending')
    embedding = Column(Vector(384))
    error_code = Column(String)
    claimed_at = Column(DateTime(timezone=True), nullable=False, default=datetime.utcnow)
    ready_at = Column(DateTime(timezone=True))

    canonical_chunk = relationship("CanonicalChunk", back_populates="embeddings")


class AuditEvent(Base):
    __tablename__ = "audit_events"
    event_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    event_type = Column(String, nullable=False)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.user_id", ondelete="SET NULL"))
    session_id = Column(UUID(as_uuid=True), ForeignKey("sessions.session_id", ondelete="SET NULL"))
    user_file_id = Column(UUID(as_uuid=True), ForeignKey("user_files.user_file_id", ondelete="SET NULL"))
    canonical_document_id = Column(UUID(as_uuid=True), ForeignKey("canonical_documents.canonical_document_id", ondelete="SET NULL"))
    canonical_chunk_id = Column(UUID(as_uuid=True), ForeignKey("canonical_chunks.canonical_chunk_id", ondelete="SET NULL"))
    details = Column(JSONB, nullable=False, server_default='{}')
    created_at = Column(DateTime(timezone=True), nullable=False, default=datetime.utcnow)
