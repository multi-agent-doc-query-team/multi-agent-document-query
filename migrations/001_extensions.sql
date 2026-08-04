-- 001_extensions.sql
-- Enables PostgreSQL extensions required by the storage module.

BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

COMMIT;