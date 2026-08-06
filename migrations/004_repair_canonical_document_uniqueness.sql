-- 004_repair_canonical_document_uniqueness.sql
--
-- Repair databases that created canonical_documents before migration 002
-- contained its document-hash/profile uniqueness constraint.
--
-- PostgreSQL requires this uniqueness guarantee for:
--
--   ON CONFLICT (normalized_document_hash, processing_profile_id)
--
-- Rerunning migration 002 cannot repair an existing table because
-- CREATE TABLE IF NOT EXISTS does not add newly declared constraints.

BEGIN;

LOCK TABLE public.canonical_documents
    IN SHARE ROW EXCLUSIVE MODE;

DO $migration$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint AS constraint_row
        WHERE constraint_row.conrelid =
              'public.canonical_documents'::regclass
          AND constraint_row.conname =
              'uq_canonical_document_hash_profile'
          AND constraint_row.contype = 'u'
    ) THEN
        IF EXISTS (
            SELECT 1
            FROM public.canonical_documents
            GROUP BY
                normalized_document_hash,
                processing_profile_id
            HAVING COUNT(*) > 1
        ) THEN
            RAISE EXCEPTION USING
                MESSAGE =
                    'Cannot add canonical document uniqueness constraint',
                DETAIL =
                    'Duplicate normalized_document_hash and '
                    'processing_profile_id pairs already exist.',
                HINT =
                    'Inspect duplicate canonical documents and their '
                    'dependent rows before retrying migration 004.';
        END IF;

        ALTER TABLE public.canonical_documents
            ADD CONSTRAINT uq_canonical_document_hash_profile
            UNIQUE (
                normalized_document_hash,
                processing_profile_id
            );
    END IF;
END
$migration$;

COMMIT;
