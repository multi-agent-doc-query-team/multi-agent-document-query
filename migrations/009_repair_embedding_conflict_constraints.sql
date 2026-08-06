-- 009_repair_embedding_conflict_constraints.sql
--
-- Repair legacy embedding tables that predate the uniqueness guarantees
-- required by app/storage/embeddings.py ON CONFLICT clauses.

BEGIN;

LOCK TABLE
    public.embedding_models,
    public.chunk_embeddings
IN SHARE ROW EXCLUSIVE MODE;

DO $migration$
BEGIN
    -- Required by:
    -- ON CONFLICT (
    --   provider, model_name, revision, dimension, config_hash
    -- )
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint AS constraint_row
        WHERE constraint_row.conrelid =
              'public.embedding_models'::regclass
          AND constraint_row.contype IN ('p', 'u')
          AND pg_get_constraintdef(constraint_row.oid) IN (
              'PRIMARY KEY (provider, model_name, revision, dimension, config_hash)',
              'UNIQUE (provider, model_name, revision, dimension, config_hash)'
          )
    ) THEN
        IF EXISTS (
            SELECT 1
            FROM public.embedding_models
            GROUP BY
                provider,
                model_name,
                revision,
                dimension,
                config_hash
            HAVING COUNT(*) > 1
        ) THEN
            RAISE EXCEPTION USING
                MESSAGE =
                    'Cannot add embedding-model uniqueness constraint',
                DETAIL =
                    'Duplicate provider, model_name, revision, dimension '
                    'and config_hash identities exist.',
                HINT =
                    'Inspect duplicate embedding-model rows before retrying '
                    'migration 009.';
        END IF;

        ALTER TABLE public.embedding_models
            ADD CONSTRAINT uq_embedding_model_identity
            UNIQUE (
                provider,
                model_name,
                revision,
                dimension,
                config_hash
            );
    END IF;

    -- Required by:
    -- ON CONFLICT (canonical_chunk_id, embedding_model_id)
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint AS constraint_row
        WHERE constraint_row.conrelid =
              'public.chunk_embeddings'::regclass
          AND constraint_row.contype IN ('p', 'u')
          AND pg_get_constraintdef(constraint_row.oid) IN (
              'PRIMARY KEY (canonical_chunk_id, embedding_model_id)',
              'UNIQUE (canonical_chunk_id, embedding_model_id)'
          )
    ) THEN
        IF EXISTS (
            SELECT 1
            FROM public.chunk_embeddings
            GROUP BY canonical_chunk_id, embedding_model_id
            HAVING COUNT(*) > 1
        ) THEN
            RAISE EXCEPTION USING
                MESSAGE =
                    'Cannot add chunk-embedding uniqueness constraint',
                DETAIL =
                    'Duplicate canonical_chunk_id and embedding_model_id '
                    'pairs exist.',
                HINT =
                    'Inspect duplicate chunk-embedding rows before retrying '
                    'migration 009.';
        END IF;

        ALTER TABLE public.chunk_embeddings
            ADD CONSTRAINT uq_chunk_embedding_identity
            UNIQUE (canonical_chunk_id, embedding_model_id);
    END IF;
END
$migration$;

COMMIT;
