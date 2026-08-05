"""Deterministic SHA-256 hashing utilities for canonical content reuse.

Hashing in this module contains no LLM decisions and no database access.
The same input and processing configuration always produce the same hash.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any


SHA256_HEX_LENGTH = 64
_HORIZONTAL_WHITESPACE = re.compile(r"[ \t\f\v]+")


def compute_raw_file_hash(file_bytes: bytes) -> str:
    """Return the exact SHA-256 hash of uploaded file bytes.

    Two byte-for-byte identical files produce the same hash.
    The original data is not changed or removed.
    """

    if not isinstance(file_bytes, bytes):
        raise TypeError("file_bytes must be bytes")

    return hashlib.sha256(file_bytes).hexdigest()


def normalize_text(text: str) -> str:
    """Normalize extracted text before content-level hashing.

    Normalization performs:
    - Unicode NFKC normalization
    - CRLF/CR newline conversion to LF
    - non-breaking-space conversion
    - repeated horizontal whitespace removal
    - leading and trailing whitespace removal
    - repeated empty-line removal
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00a0", " ")

    cleaned_lines: list[str] = []
    previous_line_was_empty = False

    for line in normalized.split("\n"):
        cleaned_line = _HORIZONTAL_WHITESPACE.sub(" ", line).strip()
        line_is_empty = cleaned_line == ""

        if line_is_empty and previous_line_was_empty:
            continue

        cleaned_lines.append(cleaned_line)
        previous_line_was_empty = line_is_empty

    while cleaned_lines and cleaned_lines[0] == "":
        cleaned_lines.pop(0)

    while cleaned_lines and cleaned_lines[-1] == "":
        cleaned_lines.pop()

    return "\n".join(cleaned_lines)


def normalize_payload(value: Any) -> Any:
    """Recursively normalize a JSON-compatible text/table payload.

    Dictionary keys are sorted later during JSON serialization.
    List order is preserved because row, column and unit order matter.
    """

    if isinstance(value, str):
        return normalize_text(value)

    if isinstance(value, Mapping):
        return {
            str(key): normalize_payload(item)
            for key, item in value.items()
        }

    if isinstance(value, tuple):
        return [normalize_payload(item) for item in value]

    if isinstance(value, list):
        return [normalize_payload(item) for item in value]

    if value is None or isinstance(value, (bool, int, float)):
        return value

    raise TypeError(
        "Payload contains an unsupported value type: "
        f"{type(value).__name__}"
    )


def canonical_json(value: Any) -> str:
    """Serialize JSON-compatible data in one deterministic representation."""

    normalized_value = normalize_payload(value)

    return json.dumps(
        normalized_value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def compute_config_hash(config: Mapping[str, Any]) -> str:
    """Hash a parser, normalization, chunking or embedding configuration."""

    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")

    serialized = canonical_json(config)
    return _domain_hash("configuration", serialized)


def build_profile_id(
    profile_name: str,
    config: Mapping[str, Any],
) -> str:
    """Create a readable deterministic processing-profile identifier."""

    cleaned_name = profile_name.strip().lower()

    if not cleaned_name:
        raise ValueError("profile_name cannot be empty")

    config_hash = compute_config_hash(config)
    return f"{cleaned_name}:{config_hash}"


def compute_normalized_document_hash(
    *,
    document_type: str,
    normalized_content: str,
    ordered_unit_hashes: Sequence[str] = (),
) -> str:
    """Hash a complete normalized document and its ordered units.

    Unit order is included, so a ten-page document and the same document
    with an additional eleventh page receive different document hashes.
    Their matching page/unit hashes can still be reused separately.
    """

    cleaned_document_type = document_type.strip().lower()

    if not cleaned_document_type:
        raise ValueError("document_type cannot be empty")

    _validate_hash_sequence(ordered_unit_hashes)

    payload = {
        "document_type": cleaned_document_type,
        "normalized_content": normalize_text(normalized_content),
        "ordered_unit_hashes": list(ordered_unit_hashes),
    }

    return _domain_hash("normalized-document", canonical_json(payload))


def compute_unit_hash(
    *,
    unit_kind: str,
    normalized_payload: Any,
) -> str:
    """Hash one reusable page, slide, sheet, section or row group."""

    cleaned_unit_kind = unit_kind.strip().lower()

    if not cleaned_unit_kind:
        raise ValueError("unit_kind cannot be empty")

    payload = {
        "unit_kind": cleaned_unit_kind,
        "normalized_payload": normalize_payload(normalized_payload),
    }

    return _domain_hash("source-unit", canonical_json(payload))


def compute_chunk_hash(
    *,
    content_kind: str,
    normalized_text: str | None = None,
    table_payload: Any | None = None,
) -> str:
    """Hash one reusable canonical text or table chunk."""

    cleaned_content_kind = content_kind.strip().lower()

    if cleaned_content_kind == "text":
        if normalized_text is None:
            raise ValueError("normalized_text is required for a text chunk")

        payload = {
            "content_kind": "text",
            "normalized_text": normalize_text(normalized_text),
        }

    elif cleaned_content_kind == "table":
        if table_payload is None:
            raise ValueError("table_payload is required for a table chunk")

        payload = {
            "content_kind": "table",
            "table_payload": normalize_payload(table_payload),
        }

    else:
        raise ValueError("content_kind must be either 'text' or 'table'")

    return _domain_hash("canonical-chunk", canonical_json(payload))


def is_sha256_hex(value: str) -> bool:
    """Return True when value is a lowercase 64-character SHA-256 hash."""

    if not isinstance(value, str):
        return False

    return bool(re.fullmatch(r"[0-9a-f]{64}", value))


def _domain_hash(domain: str, serialized_payload: str) -> str:
    """Hash content with domain separation to prevent type collisions."""

    encoded = f"{domain}\0{serialized_payload}".encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_hash_sequence(values: Sequence[str]) -> None:
    for value in values:
        if not is_sha256_hex(value):
            raise ValueError(
                "ordered_unit_hashes must contain lowercase "
                "64-character SHA-256 hashes"
            )
