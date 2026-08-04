-- 002_core_schema.sql
-- Core storage, ownership, canonical-content and embedding tables.
-- Embedding dimension: 384
-- Distance metric: cosine

BEGIN;

-- ============================================================
-- 1. SIMULATED USERS AND SESSIONS
-- ============================================================

-- Authentication is outside the project scope.
CREATE TABLE IF NOT EXISTS users (
    user_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    display_name TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- One user can have multiple sessions.
CREATE TABLE IF NOT EXISTS sessions (
    session_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_sessions_user
        FOREIGN KEY (user_id)
        REFERENCES users(user_id)
        ON DELETE CASCADE,

    -- Allows the manifest to verify that a session belongs
    -- to the supplied user.
    CONSTRAINT uq_sessions_id_user
        UNIQUE (session_id, user_id)
);

-- ============================================================
-- 2. SHARED CANONICAL DOCUMENTS
-- ============================================================

-- One normalized document is stored once.
-- This table does not grant access to any user.
CREATE TABLE IF NOT EXISTS canonical_documents (
    canonical_document_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    normalized_document_hash CHAR(64) NOT NULL,
    processing_profile_id TEXT NOT NULL,
    document_type TEXT NOT NULL,

    -- Ordered source-unit information for reconstructing the document.
    ordered_manifest JSONB NOT NULL DEFAULT '[]'::JSONB,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT ck_canonical_document_hash
        CHECK (
            normalized_document_hash ~ '^[0-9a-f]{64}$'
        ),

    CONSTRAINT uq_canonical_document_hash_profile
        UNIQUE (
            normalized_document_hash,
            processing_profile_id
        )
);

-- ============================================================
-- 3. HASH-ADDRESSED ORIGINAL FILE STORAGE
-- ============================================================

-- One record for one exact raw-file SHA-256.
-- object_key points to the file stored in hash-addressed storage.
CREATE TABLE IF NOT EXISTS raw_file_objects (
    raw_file_hash CHAR(64) PRIMARY KEY,
    size_bytes BIGINT NOT NULL,
    object_key TEXT NOT NULL UNIQUE,
    media_type TEXT,
    processing_profile_id TEXT NOT NULL,
    canonical_document_id UUID,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT ck_raw_file_hash
        CHECK (
            raw_file_hash ~ '^[0-9a-f]{64}$'
        ),

    CONSTRAINT ck_raw_file_size
        CHECK (
            size_bytes >= 0
        ),

    CONSTRAINT fk_raw_object_canonical_document
        FOREIGN KEY (canonical_document_id)
        REFERENCES canonical_documents(canonical_document_id)
        ON DELETE SET NULL
);

-- ============================================================
-- 4. PRIVATE USER OWNERSHIP
-- ============================================================

-- This is the private ownership layer.
--
-- Different users may point to the same canonical document.
-- A user can retrieve a document only through their user_files row.
CREATE TABLE IF NOT EXISTS user_files (
    user_file_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    user_id UUID NOT NULL,
    canonical_document_id UUID,
    raw_file_hash CHAR(64) NOT NULL,

    original_filename TEXT NOT NULL,
    detected_type TEXT NOT NULL,

    status TEXT NOT NULL DEFAULT 'pending',
    error_code TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    ready_at TIMESTAMPTZ,

    CONSTRAINT fk_user_files_user
        FOREIGN KEY (user_id)
        REFERENCES users(user_id)
        ON DELETE CASCADE,

    CONSTRAINT fk_user_files_canonical_document
        FOREIGN KEY (canonical_document_id)
        REFERENCES canonical_documents(canonical_document_id)
        ON DELETE RESTRICT,

    CONSTRAINT fk_user_files_raw_object
        FOREIGN KEY (raw_file_hash)
        REFERENCES raw_file_objects(raw_file_hash)
        ON DELETE RESTRICT,

    CONSTRAINT ck_user_files_status
        CHECK (
            status IN (
                'pending',
                'hashing',
                'parsing',
                'indexing',
                'ready',
                'failed'
            )
        ),

    -- A ready file must point to a canonical document.
    CONSTRAINT ck_ready_file_has_document
        CHECK (
            status <> 'ready'
            OR (
                canonical_document_id IS NOT NULL
                AND ready_at IS NOT NULL
            )
        ),

    -- Required for the ownership-safe manifest foreign key.
    CONSTRAINT uq_user_files_id_user
        UNIQUE (user_file_id, user_id),

    -- Prevents the same user from uploading the same exact
    -- raw file multiple times.
    CONSTRAINT uq_user_files_user_raw_hash
        UNIQUE (user_id, raw_file_hash)
);

-- Prevents the same user from owning the same normalized
-- canonical document more than once.
--
-- This still allows User 1 and User 2 to point to the same
-- canonical document.
CREATE UNIQUE INDEX IF NOT EXISTS uq_user_files_user_document
ON user_files (user_id, canonical_document_id)
WHERE canonical_document_id IS NOT NULL;

-- ============================================================
-- 5. CURRENT-SESSION MANIFEST
-- ============================================================

-- Contains files that are authorized in the current session.
-- Only ready files should be inserted by the application.
CREATE TABLE IF NOT EXISTS session_manifest_entries (
    session_id UUID NOT NULL,
    user_id UUID NOT NULL,
    user_file_id UUID NOT NULL,

    added_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (session_id, user_file_id),

    -- Ensures the session belongs to this user.
    CONSTRAINT fk_manifest_session_owner
        FOREIGN KEY (session_id, user_id)
        REFERENCES sessions(session_id, user_id)
        ON DELETE CASCADE,

    -- Ensures the file also belongs to this user.
    CONSTRAINT fk_manifest_file_owner
        FOREIGN KEY (user_file_id, user_id)
        REFERENCES user_files(user_file_id, user_id)
        ON DELETE CASCADE
);

-- ============================================================
-- 6. REUSABLE SOURCE UNITS
-- ============================================================

-- A source unit may be:
-- PDF page
-- PowerPoint slide
-- DOCX/HTML/XML section
-- Excel sheet or row group
-- CSV row group
-- LAS interval
CREATE TABLE IF NOT EXISTS source_units (
    source_unit_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    unit_hash CHAR(64) NOT NULL,
    normalization_profile_id TEXT NOT NULL,
    unit_kind TEXT NOT NULL,

    -- Normalized text or structured table representation.
    normalized_payload JSONB NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT ck_source_unit_hash
        CHECK (
            unit_hash ~ '^[0-9a-f]{64}$'
        ),

    CONSTRAINT uq_source_unit_hash_profile
        UNIQUE (
            unit_hash,
            normalization_profile_id
        )
);

-- ============================================================
-- 7. DOCUMENT-SPECIFIC UNIT OCCURRENCES
-- ============================================================

-- Connects a shared source unit to its occurrence in a document.
--
-- The locator holds citation information such as:
-- page number, slide number, sheet name, section or row range.
CREATE TABLE IF NOT EXISTS document_units (
    document_unit_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    canonical_document_id UUID NOT NULL,
    source_unit_id UUID NOT NULL,

    ordinal INTEGER NOT NULL,
    locator JSONB NOT NULL DEFAULT '{}'::JSONB,
    display_label TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT ck_document_unit_ordinal
        CHECK (
            ordinal >= 0
        ),

    CONSTRAINT fk_document_units_document
        FOREIGN KEY (canonical_document_id)
        REFERENCES canonical_documents(canonical_document_id)
        ON DELETE CASCADE,

    CONSTRAINT fk_document_units_source_unit
        FOREIGN KEY (source_unit_id)
        REFERENCES source_units(source_unit_id)
        ON DELETE RESTRICT,

    CONSTRAINT uq_document_unit_ordinal
        UNIQUE (
            canonical_document_id,
            ordinal
        )
);

-- ============================================================
-- 8. SHARED CANONICAL CHUNKS
-- ============================================================

-- One normalized text or table chunk is stored once.
CREATE TABLE IF NOT EXISTS canonical_chunks (
    canonical_chunk_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    chunk_hash CHAR(64) NOT NULL,
    chunking_profile_id TEXT NOT NULL,

    content_kind TEXT NOT NULL,
    normalized_text TEXT,
    table_payload JSONB,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT ck_canonical_chunk_hash
        CHECK (
            chunk_hash ~ '^[0-9a-f]{64}$'
        ),

    CONSTRAINT ck_chunk_content_kind
        CHECK (
            content_kind IN ('text', 'table')
        ),

    CONSTRAINT ck_chunk_has_correct_content
        CHECK (
            (
                content_kind = 'text'
                AND normalized_text IS NOT NULL
            )
            OR
            (
                content_kind = 'table'
                AND table_payload IS NOT NULL
            )
        ),

    CONSTRAINT uq_chunk_hash_profile
        UNIQUE (
            chunk_hash,
            chunking_profile_id
        ),

    -- Required for the profile-safe unit_chunks foreign key.
    CONSTRAINT uq_chunk_id_profile
        UNIQUE (
            canonical_chunk_id,
            chunking_profile_id
        )
);

-- ============================================================
-- 9. ORDERED UNIT-TO-CHUNK MAPPING
-- ============================================================

CREATE TABLE IF NOT EXISTS unit_chunks (
    source_unit_id UUID NOT NULL,
    canonical_chunk_id UUID NOT NULL,
    chunking_profile_id TEXT NOT NULL,

    ordinal INTEGER NOT NULL,
    char_start INTEGER,
    char_end INTEGER,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (
        source_unit_id,
        chunking_profile_id,
        ordinal
    ),

    CONSTRAINT ck_unit_chunk_ordinal
        CHECK (
            ordinal >= 0
        ),

    CONSTRAINT fk_unit_chunks_source_unit
        FOREIGN KEY (source_unit_id)
        REFERENCES source_units(source_unit_id)
        ON DELETE CASCADE,

    -- Ensures that the mapping and canonical chunk use
    -- the same chunking profile.
    CONSTRAINT fk_unit_chunks_chunk_profile
        FOREIGN KEY (
            canonical_chunk_id,
            chunking_profile_id
        )
        REFERENCES canonical_chunks (
            canonical_chunk_id,
            chunking_profile_id
        )
        ON DELETE RESTRICT,

    CONSTRAINT ck_chunk_offsets
        CHECK (
            char_start IS NULL
            OR char_end IS NULL
            OR (
                char_start >= 0
                AND char_end >= char_start
            )
        )
);

-- ============================================================
-- 10. EMBEDDING MODEL REGISTRY
-- ============================================================

-- Stores the exact embedding-model identity.
CREATE TABLE IF NOT EXISTS embedding_models (
    embedding_model_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    provider TEXT NOT NULL,
    model_name TEXT NOT NULL,
    revision TEXT NOT NULL,

    dimension INTEGER NOT NULL,
    distance_metric TEXT NOT NULL DEFAULT 'cosine',
    normalized_vectors BOOLEAN NOT NULL DEFAULT TRUE,

    config_hash CHAR(64) NOT NULL,
    active BOOLEAN NOT NULL DEFAULT TRUE,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    -- This migration is configured for a 384-dimensional model.
    CONSTRAINT ck_embedding_dimension
        CHECK (
            dimension = 384
        ),

    CONSTRAINT ck_embedding_distance
        CHECK (
            distance_metric = 'cosine'
        ),

    CONSTRAINT ck_embedding_model_config_hash
        CHECK (
            config_hash ~ '^[0-9a-f]{64}$'
        ),

    CONSTRAINT uq_embedding_model_identity
        UNIQUE (
            provider,
            model_name,
            revision,
            dimension,
            config_hash
        )
);

-- ============================================================
-- 11. SHARED CHUNK EMBEDDINGS
-- ============================================================

-- The primary key is the final database-level protection
-- against duplicate embeddings.
CREATE TABLE IF NOT EXISTS chunk_embeddings (
    canonical_chunk_id UUID NOT NULL,
    embedding_model_id UUID NOT NULL,

    status TEXT NOT NULL DEFAULT 'pending',
    embedding VECTOR(384),

    error_code TEXT,
    claimed_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    ready_at TIMESTAMPTZ,

    PRIMARY KEY (
        canonical_chunk_id,
        embedding_model_id
    ),

    CONSTRAINT fk_chunk_embeddings_chunk
        FOREIGN KEY (canonical_chunk_id)
        REFERENCES canonical_chunks(canonical_chunk_id)
        ON DELETE CASCADE,

    CONSTRAINT fk_chunk_embeddings_model
        FOREIGN KEY (embedding_model_id)
        REFERENCES embedding_models(embedding_model_id)
        ON DELETE RESTRICT,

    CONSTRAINT ck_embedding_status
        CHECK (
            status IN ('pending', 'ready', 'failed')
        ),

    CONSTRAINT ck_embedding_state
        CHECK (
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
        )
);

-- ============================================================
-- 12. AUDIT EVENTS
-- ============================================================

-- Stores compact processing and reuse events.
-- Do not store original document text or vectors in audit details.
CREATE TABLE IF NOT EXISTS audit_events (
    event_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    event_type TEXT NOT NULL,

    user_id UUID,
    session_id UUID,
    user_file_id UUID,
    canonical_document_id UUID,
    canonical_chunk_id UUID,

    details JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_audit_user
        FOREIGN KEY (user_id)
        REFERENCES users(user_id)
        ON DELETE SET NULL,

    CONSTRAINT fk_audit_session
        FOREIGN KEY (session_id)
        REFERENCES sessions(session_id)
        ON DELETE SET NULL,

    CONSTRAINT fk_audit_user_file
        FOREIGN KEY (user_file_id)
        REFERENCES user_files(user_file_id)
        ON DELETE SET NULL,

    CONSTRAINT fk_audit_document
        FOREIGN KEY (canonical_document_id)
        REFERENCES canonical_documents(canonical_document_id)
        ON DELETE SET NULL,

    CONSTRAINT fk_audit_chunk
        FOREIGN KEY (canonical_chunk_id)
        REFERENCES canonical_chunks(canonical_chunk_id)
        ON DELETE SET NULL
);

-- ============================================================
-- 13. AUTHORIZATION AND RETRIEVAL INDEXES
-- ============================================================

-- Supports:
-- WHERE user_id = ? AND status = 'ready'
CREATE INDEX IF NOT EXISTS ix_user_files_authorization
ON user_files (
    user_id,
    status,
    user_file_id
);

-- Supports current-session manifest authorization.
CREATE INDEX IF NOT EXISTS ix_manifest_authorization
ON session_manifest_entries (
    session_id,
    user_id,
    user_file_id
);

-- Supports reverse canonical document lookup.
CREATE INDEX IF NOT EXISTS ix_user_files_canonical_document
ON user_files (
    canonical_document_id
);

-- Supports document-to-source-unit traversal.
CREATE INDEX IF NOT EXISTS ix_document_units_source_unit
ON document_units (
    source_unit_id
);

-- Supports reverse chunk lookup.
CREATE INDEX IF NOT EXISTS ix_unit_chunks_canonical_chunk
ON unit_chunks (
    canonical_chunk_id
);

-- Supports model/status filtering before vector ranking.
CREATE INDEX IF NOT EXISTS ix_chunk_embeddings_model_status
ON chunk_embeddings (
    embedding_model_id,
    status
);

-- PostgreSQL full-text keyword-search index.
CREATE INDEX IF NOT EXISTS ix_canonical_chunks_keyword
ON canonical_chunks
USING GIN (
    to_tsvector(
        'simple',
        COALESCE(normalized_text, '')
    )
);

-- pgvector cosine-similarity index.
CREATE INDEX IF NOT EXISTS ix_chunk_embeddings_hnsw_cosine
ON chunk_embeddings
USING hnsw (
    embedding vector_cosine_ops
)
WHERE status = 'ready';

-- Supports chronological audit inspection.
CREATE INDEX IF NOT EXISTS ix_audit_events_created_at
ON audit_events (
    created_at
);

COMMIT;