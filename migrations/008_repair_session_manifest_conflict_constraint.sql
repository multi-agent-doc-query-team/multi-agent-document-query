-- 008_repair_session_manifest_conflict_constraint.sql
--
-- Repair legacy databases that predate the uniqueness guarantee required by
-- indexing.py:
-- ON CONFLICT (session_id, user_file_id) DO NOTHING

BEGIN;

LOCK TABLE public.session_manifest_entries
    IN SHARE ROW EXCLUSIVE MODE;

DO $migration$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint AS constraint_row
        WHERE constraint_row.conrelid =
              'public.session_manifest_entries'::regclass
          AND constraint_row.contype IN ('p', 'u')
          AND pg_get_constraintdef(constraint_row.oid) IN (
              'PRIMARY KEY (session_id, user_file_id)',
              'UNIQUE (session_id, user_file_id)'
          )
    ) THEN
        IF EXISTS (
            SELECT 1
            FROM public.session_manifest_entries
            GROUP BY session_id, user_file_id
            HAVING COUNT(*) > 1
        ) THEN
            RAISE EXCEPTION USING
                MESSAGE =
                    'Cannot add session-manifest uniqueness constraint',
                DETAIL =
                    'Duplicate session_id and user_file_id pairs exist.',
                HINT =
                    'Inspect duplicate manifest entries before retrying '
                    'migration 008.';
        END IF;

        ALTER TABLE public.session_manifest_entries
            ADD CONSTRAINT uq_session_manifest_session_file
            UNIQUE (session_id, user_file_id);
    END IF;
END
$migration$;

COMMIT;
