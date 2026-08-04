-- PROVISIONAL standalone schema for Intern 5 development only.
-- Replace with Intern 4's reviewed migrations before team integration.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS users (
    user_id uuid PRIMARY KEY,
    display_name text NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    session_id uuid PRIMARY KEY,
    user_id uuid NOT NULL REFERENCES users(user_id)
);
CREATE TABLE IF NOT EXISTS canonical_documents (
    canonical_document_id uuid PRIMARY KEY,
    normalized_document_hash text NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS user_files (
    user_file_id uuid PRIMARY KEY,
    user_id uuid NOT NULL REFERENCES users(user_id),
    canonical_document_id uuid NOT NULL REFERENCES canonical_documents(canonical_document_id),
    original_filename text NOT NULL,
    status text NOT NULL CHECK (status IN ('indexing', 'ready', 'failed'))
);
CREATE TABLE IF NOT EXISTS session_manifest_entries (
    session_id uuid NOT NULL REFERENCES sessions(session_id),
    user_file_id uuid NOT NULL REFERENCES user_files(user_file_id),
    PRIMARY KEY (session_id, user_file_id)
);
CREATE TABLE IF NOT EXISTS document_units (
    id uuid PRIMARY KEY,
    canonical_document_id uuid NOT NULL REFERENCES canonical_documents(canonical_document_id),
    unit_order integer NOT NULL,
    UNIQUE (canonical_document_id, unit_order)
);
CREATE TABLE IF NOT EXISTS source_units (
    id uuid PRIMARY KEY,
    document_unit_id uuid NOT NULL REFERENCES document_units(id),
    citation_locator jsonb NOT NULL DEFAULT '{}'::jsonb,
    conflict_key text
);
CREATE TABLE IF NOT EXISTS canonical_chunks (
    id uuid PRIMARY KEY,
    normalized_chunk_hash text NOT NULL UNIQUE,
    normalized_text text NOT NULL
);
CREATE TABLE IF NOT EXISTS unit_chunks (
    source_unit_id uuid NOT NULL REFERENCES source_units(id),
    canonical_chunk_id uuid NOT NULL REFERENCES canonical_chunks(id),
    chunk_order integer NOT NULL,
    PRIMARY KEY (source_unit_id, canonical_chunk_id)
);
CREATE TABLE IF NOT EXISTS embedding_models (
    embedding_model_id uuid PRIMARY KEY,
    model_name text NOT NULL,
    vector_dimension integer NOT NULL
);
CREATE TABLE IF NOT EXISTS chunk_embeddings (
    canonical_chunk_id uuid NOT NULL REFERENCES canonical_chunks(id),
    embedding_model_id uuid NOT NULL REFERENCES embedding_models(embedding_model_id),
    embedding vector(384) NOT NULL,
    PRIMARY KEY (canonical_chunk_id, embedding_model_id)
);

CREATE INDEX IF NOT EXISTS idx_user_files_authorized
    ON user_files (user_id, status, user_file_id, canonical_document_id);
CREATE INDEX IF NOT EXISTS idx_manifest_authorized
    ON session_manifest_entries (session_id, user_file_id);
CREATE INDEX IF NOT EXISTS idx_chunks_fts
    ON canonical_chunks USING gin (to_tsvector('english', normalized_text));
