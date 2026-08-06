-- 005_repair_indexing_conflict_constraints.sql
--
-- Repair legacy databases whose source_units, canonical_chunks and
-- unit_chunks tables predate the uniqueness guarantees now declared by
-- migration 002 and required by indexing.py ON CONFLICT clauses.

BEGIN;

LOCK TABLE
    public.source_units,
    public.canonical_chunks,
    public.unit_chunks
IN SHARE ROW EXCLUSIVE MODE;

DO $migration$
BEGIN
    -- Required by:
    -- ON CONFLICT (unit_hash, normalization_profile_id)
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint AS constraint_row
        WHERE constraint_row.conrelid = 'public.source_units'::regclass
          AND constraint_row.conname = 'uq_source_unit_hash_profile'
          AND constraint_row.contype = 'u'
    ) THEN
        IF EXISTS (
            SELECT 1
            FROM public.source_units
            GROUP BY unit_hash, normalization_profile_id
            HAVING COUNT(*) > 1
        ) THEN
            RAISE EXCEPTION USING
                MESSAGE = 'Cannot add source-unit uniqueness constraint',
                DETAIL =
                    'Duplicate unit_hash and normalization_profile_id '
                    'pairs already exist.',
                HINT =
                    'Inspect duplicate source units and dependent rows '
                    'before retrying migration 005.';
        END IF;

        ALTER TABLE public.source_units
            ADD CONSTRAINT uq_source_unit_hash_profile
            UNIQUE (unit_hash, normalization_profile_id);
    END IF;

    -- Required by:
    -- ON CONFLICT (chunk_hash, chunking_profile_id)
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint AS constraint_row
        WHERE constraint_row.conrelid = 'public.canonical_chunks'::regclass
          AND constraint_row.conname = 'uq_chunk_hash_profile'
          AND constraint_row.contype = 'u'
    ) THEN
        IF EXISTS (
            SELECT 1
            FROM public.canonical_chunks
            GROUP BY chunk_hash, chunking_profile_id
            HAVING COUNT(*) > 1
        ) THEN
            RAISE EXCEPTION USING
                MESSAGE = 'Cannot add canonical-chunk uniqueness constraint',
                DETAIL =
                    'Duplicate chunk_hash and chunking_profile_id pairs '
                    'already exist.',
                HINT =
                    'Inspect duplicate canonical chunks and dependent rows '
                    'before retrying migration 005.';
        END IF;

        ALTER TABLE public.canonical_chunks
            ADD CONSTRAINT uq_chunk_hash_profile
            UNIQUE (chunk_hash, chunking_profile_id);
    END IF;

    -- Required by:
    -- ON CONFLICT (source_unit_id, chunking_profile_id, ordinal)
    --
    -- Fresh databases already have a primary key on these columns. A legacy
    -- database may not, so accept either a matching primary key or unique
    -- constraint before deciding to add the named repair constraint.
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint AS constraint_row
        WHERE constraint_row.conrelid = 'public.unit_chunks'::regclass
          AND constraint_row.contype IN ('p', 'u')
          AND pg_get_constraintdef(constraint_row.oid) IN (
              'PRIMARY KEY (source_unit_id, chunking_profile_id, ordinal)',
              'UNIQUE (source_unit_id, chunking_profile_id, ordinal)'
          )
    ) THEN
        IF EXISTS (
            SELECT 1
            FROM public.unit_chunks
            GROUP BY source_unit_id, chunking_profile_id, ordinal
            HAVING COUNT(*) > 1
        ) THEN
            RAISE EXCEPTION USING
                MESSAGE = 'Cannot add unit-chunk uniqueness constraint',
                DETAIL =
                    'Duplicate source_unit_id, chunking_profile_id and '
                    'ordinal tuples already exist.',
                HINT =
                    'Inspect duplicate unit-to-chunk mappings before '
                    'retrying migration 005.';
        END IF;

        ALTER TABLE public.unit_chunks
            ADD CONSTRAINT uq_unit_chunk_ordinal
            UNIQUE (source_unit_id, chunking_profile_id, ordinal);
    END IF;
END
$migration$;

COMMIT;
