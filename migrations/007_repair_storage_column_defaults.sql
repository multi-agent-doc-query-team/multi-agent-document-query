-- 007_repair_storage_column_defaults.sql
--
-- Repair non-identifier defaults on databases whose tables were created by an
-- older schema. CREATE TABLE IF NOT EXISTS does not update existing columns,
-- so these defaults must be restored explicitly.

BEGIN;

ALTER TABLE public.users
    ALTER COLUMN created_at SET DEFAULT CURRENT_TIMESTAMP;

ALTER TABLE public.sessions
    ALTER COLUMN created_at SET DEFAULT CURRENT_TIMESTAMP;

ALTER TABLE public.canonical_documents
    ALTER COLUMN ordered_manifest SET DEFAULT '[]'::JSONB,
    ALTER COLUMN created_at SET DEFAULT CURRENT_TIMESTAMP;

ALTER TABLE public.raw_file_objects
    ALTER COLUMN created_at SET DEFAULT CURRENT_TIMESTAMP;

ALTER TABLE public.user_files
    ALTER COLUMN status SET DEFAULT 'pending',
    ALTER COLUMN created_at SET DEFAULT CURRENT_TIMESTAMP;

ALTER TABLE public.session_manifest_entries
    ALTER COLUMN added_at SET DEFAULT CURRENT_TIMESTAMP;

ALTER TABLE public.source_units
    ALTER COLUMN created_at SET DEFAULT CURRENT_TIMESTAMP;

ALTER TABLE public.document_units
    ALTER COLUMN locator SET DEFAULT '{}'::JSONB,
    ALTER COLUMN created_at SET DEFAULT CURRENT_TIMESTAMP;

ALTER TABLE public.canonical_chunks
    ALTER COLUMN created_at SET DEFAULT CURRENT_TIMESTAMP;

ALTER TABLE public.unit_chunks
    ALTER COLUMN created_at SET DEFAULT CURRENT_TIMESTAMP;

ALTER TABLE public.embedding_models
    ALTER COLUMN distance_metric SET DEFAULT 'cosine',
    ALTER COLUMN normalized_vectors SET DEFAULT TRUE,
    ALTER COLUMN active SET DEFAULT TRUE,
    ALTER COLUMN created_at SET DEFAULT CURRENT_TIMESTAMP;

ALTER TABLE public.chunk_embeddings
    ALTER COLUMN status SET DEFAULT 'pending',
    ALTER COLUMN claimed_at SET DEFAULT CURRENT_TIMESTAMP;

ALTER TABLE public.audit_events
    ALTER COLUMN details SET DEFAULT '{}'::JSONB,
    ALTER COLUMN created_at SET DEFAULT CURRENT_TIMESTAMP;

COMMIT;
