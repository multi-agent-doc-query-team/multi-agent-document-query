-- 006_repair_generated_uuid_defaults.sql
--
-- Repair legacy tables created before migration 002 declared generated UUID
-- defaults. The application intentionally omits these identifiers from INSERT
-- statements and expects PostgreSQL to generate them.

BEGIN;

ALTER TABLE public.users
    ALTER COLUMN user_id SET DEFAULT gen_random_uuid();

ALTER TABLE public.sessions
    ALTER COLUMN session_id SET DEFAULT gen_random_uuid();

ALTER TABLE public.canonical_documents
    ALTER COLUMN canonical_document_id SET DEFAULT gen_random_uuid();

ALTER TABLE public.user_files
    ALTER COLUMN user_file_id SET DEFAULT gen_random_uuid();

ALTER TABLE public.source_units
    ALTER COLUMN source_unit_id SET DEFAULT gen_random_uuid();

ALTER TABLE public.document_units
    ALTER COLUMN document_unit_id SET DEFAULT gen_random_uuid();

ALTER TABLE public.canonical_chunks
    ALTER COLUMN canonical_chunk_id SET DEFAULT gen_random_uuid();

ALTER TABLE public.embedding_models
    ALTER COLUMN embedding_model_id SET DEFAULT gen_random_uuid();

ALTER TABLE public.audit_events
    ALTER COLUMN event_id SET DEFAULT gen_random_uuid();

COMMIT;
