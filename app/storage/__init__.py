"""Public interfaces for the storage layer."""

from app.storage.database import (
    DatabaseHealth,
    build_connection_info,
    check_database_health,
    close_pool,
    database_connection,
    database_transaction,
    get_pool,
    open_pool,
)
from app.storage.hashing import (
    build_profile_id,
    canonical_json,
    compute_chunk_hash,
    compute_config_hash,
    compute_normalized_document_hash,
    compute_raw_file_hash,
    compute_unit_hash,
    is_sha256_hex,
    normalize_payload,
    normalize_text,
)

__all__ = [
    "DatabaseHealth",
    "build_connection_info",
    "build_profile_id",
    "canonical_json",
    "check_database_health",
    "close_pool",
    "compute_chunk_hash",
    "compute_config_hash",
    "compute_normalized_document_hash",
    "compute_raw_file_hash",
    "compute_unit_hash",
    "database_connection",
    "database_transaction",
    "get_pool",
    "is_sha256_hex",
    "normalize_payload",
    "normalize_text",
    "open_pool",
]
