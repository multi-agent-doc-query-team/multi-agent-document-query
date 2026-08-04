-- 003_nomic_embedding_dimension.sql
--
-- Changes embedding storage from 384 dimensions to 768 dimensions.
-- Required for Ollama nomic-embed-text:v1.5.
--
-- This migration preserves the canonical chunk and embedding design.
-- Only the permitted embedding dimension is changed.

BEGIN;

-- Validate the current database state before modifying the column.
DO $$
DECLARE
    current_embedding_type TEXT;
BEGIN
    SELECT format_type(attribute.atttypid, attribute.atttypmod)
    INTO current_embedding_type
    FROM pg_attribute AS attribute
    WHERE attribute.attrelid = 'chunk_embeddings'::regclass
      AND attribute.attname = 'embedding'
      AND attribute.attnum > 0
      AND NOT attribute.attisdropped;

    IF current_embedding_type IS NULL THEN
        RAISE EXCEPTION
            'The chunk_embeddings.embedding column does not exist';
    END IF;

    -- Existing 384-dimensional vectors cannot be automatically converted
    -- into valid 768-dimensional Nomic vectors.
    IF current_embedding_type = 'vector(384)' THEN
        IF EXISTS (
            SELECT 1
            FROM chunk_embeddings
            WHERE embedding IS NOT NULL
        ) THEN
            RAISE EXCEPTION
                'Cannot change from vector(384) to vector(768): existing embeddings must be regenerated';
        END IF;
    ELSIF current_embedding_type <> 'vector(768)' THEN
        RAISE EXCEPTION
            'Unexpected embedding column type: %',
            current_embedding_type;
    END IF;

    -- Prevent an incompatible registered model from remaining in the
    -- database after the dimension change.
    IF EXISTS (
        SELECT 1
        FROM embedding_models
        WHERE dimension <> 768
    ) THEN
        RAISE EXCEPTION
            'Incompatible embedding model records exist in embedding_models';
    END IF;
END
$$;

-- The vector index must be removed before changing the vector column type.
DROP INDEX IF EXISTS ix_chunk_embeddings_hnsw_cosine;

-- Replace the old 384-dimension model constraint.
ALTER TABLE embedding_models
    DROP CONSTRAINT IF EXISTS ck_embedding_dimension;

ALTER TABLE embedding_models
    ADD CONSTRAINT ck_embedding_dimension
    CHECK (dimension = 768);

-- Change the pgvector column to the Nomic embedding dimension.
ALTER TABLE chunk_embeddings
    ALTER COLUMN embedding TYPE VECTOR(768);

-- Recreate the cosine-distance HNSW index.
CREATE INDEX IF NOT EXISTS ix_chunk_embeddings_hnsw_cosine
ON chunk_embeddings
USING hnsw (
    embedding vector_cosine_ops
)
WHERE status = 'ready';

COMMIT;