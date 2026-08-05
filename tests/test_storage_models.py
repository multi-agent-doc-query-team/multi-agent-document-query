"""Tests ensuring SQLAlchemy models match the approved SQL schema."""

from sqlalchemy import ForeignKeyConstraint, UniqueConstraint

from app.storage.models import (
    Base,
    CanonicalChunk,
    CanonicalDocument,
    ChunkEmbedding,
    SessionManifestEntry,
    SourceUnit,
    UnitChunk,
    UserFile,
)


EXPECTED_TABLES = {
    "users",
    "sessions",
    "canonical_documents",
    "raw_file_objects",
    "user_files",
    "session_manifest_entries",
    "source_units",
    "document_units",
    "canonical_chunks",
    "unit_chunks",
    "embedding_models",
    "chunk_embeddings",
    "audit_events",
}


def _unique_constraint_names(table: object) -> set[str]:
    return {
        constraint.name
        for constraint in table.constraints
        if isinstance(constraint, UniqueConstraint)
        and constraint.name is not None
    }


def test_metadata_contains_all_thirteen_tables() -> None:
    assert set(Base.metadata.tables) == EXPECTED_TABLES


def test_embedding_model_uses_768_dimensions() -> None:
    embedding_type = ChunkEmbedding.__table__.c.embedding.type

    assert embedding_type.dim == 768


def test_unit_chunks_primary_key_matches_migration() -> None:
    primary_key_columns = [
        column.name
        for column in UnitChunk.__table__.primary_key.columns
    ]

    assert primary_key_columns == [
        "source_unit_id",
        "chunking_profile_id",
        "ordinal",
    ]


def test_canonical_reuse_constraints_are_present() -> None:
    document_constraints = _unique_constraint_names(
        CanonicalDocument.__table__
    )
    source_unit_constraints = _unique_constraint_names(
        SourceUnit.__table__
    )
    chunk_constraints = _unique_constraint_names(
        CanonicalChunk.__table__
    )

    assert (
        "uq_canonical_document_hash_profile"
        in document_constraints
    )
    assert (
        "uq_source_unit_hash_profile"
        in source_unit_constraints
    )
    assert "uq_chunk_hash_profile" in chunk_constraints
    assert "uq_chunk_id_profile" in chunk_constraints


def test_user_file_private_ownership_constraints_are_present() -> None:
    unique_constraints = _unique_constraint_names(
        UserFile.__table__
    )
    index_names = {
        index.name
        for index in UserFile.__table__.indexes
    }

    assert "uq_user_files_id_user" in unique_constraints
    assert "uq_user_files_user_raw_hash" in unique_constraints
    assert "uq_user_files_user_document" in index_names


def test_manifest_has_both_ownership_safe_foreign_keys() -> None:
    foreign_key_names = {
        constraint.name
        for constraint
        in SessionManifestEntry.__table__.constraints
        if isinstance(constraint, ForeignKeyConstraint)
    }

    assert "fk_manifest_session_owner" in foreign_key_names
    assert "fk_manifest_file_owner" in foreign_key_names
