"""Tests for deterministic hashing and duplicate identification."""

import pytest

from app.storage.hashing import (
    build_profile_id,
    canonical_json,
    compute_chunk_hash,
    compute_config_hash,
    compute_normalized_document_hash,
    compute_raw_file_hash,
    compute_unit_hash,
    is_sha256_hex,
    normalize_text,
)


pytestmark = pytest.mark.deduplication


def test_identical_raw_files_have_same_hash() -> None:
    first = compute_raw_file_hash(b"identical PDF bytes")
    second = compute_raw_file_hash(b"identical PDF bytes")

    assert first == second
    assert is_sha256_hex(first)


def test_different_raw_files_have_different_hashes() -> None:
    first = compute_raw_file_hash(b"document version one")
    second = compute_raw_file_hash(b"document version two")

    assert first != second


def test_text_normalization_removes_formatting_differences() -> None:
    first = normalize_text("Hello   world\r\n\r\nSecond line")
    second = normalize_text("Hello world\n\nSecond line")

    assert first == second


def test_normalized_units_reuse_same_hash() -> None:
    first = compute_unit_hash(
        unit_kind="page",
        normalized_payload={"text": "Revenue   was 100."},
    )
    second = compute_unit_hash(
        unit_kind="page",
        normalized_payload={"text": "Revenue was 100."},
    )

    assert first == second


def test_table_dictionary_key_order_does_not_change_hash() -> None:
    first = compute_unit_hash(
        unit_kind="sheet",
        normalized_payload={
            "columns": ["name", "amount"],
            "rows": [{"name": "A", "amount": 10}],
        },
    )
    second = compute_unit_hash(
        unit_kind="sheet",
        normalized_payload={
            "rows": [{"amount": 10, "name": "A"}],
            "columns": ["name", "amount"],
        },
    )

    assert first == second


def test_table_row_order_changes_hash() -> None:
    first = compute_unit_hash(
        unit_kind="sheet",
        normalized_payload={"rows": [["A", 10], ["B", 20]]},
    )
    second = compute_unit_hash(
        unit_kind="sheet",
        normalized_payload={"rows": [["B", 20], ["A", 10]]},
    )

    assert first != second


def test_common_pages_can_be_reused_between_documents() -> None:
    common_page = compute_unit_hash(
        unit_kind="page",
        normalized_payload={"text": "Common page"},
    )
    extra_page = compute_unit_hash(
        unit_kind="page",
        normalized_payload={"text": "Extra page"},
    )

    ten_page_document = compute_normalized_document_hash(
        document_type="pdf",
        normalized_content="Common page",
        ordered_unit_hashes=[common_page],
    )
    eleven_page_document = compute_normalized_document_hash(
        document_type="pdf",
        normalized_content="Common page\nExtra page",
        ordered_unit_hashes=[common_page, extra_page],
    )

    assert ten_page_document != eleven_page_document
    assert is_sha256_hex(common_page)


def test_equivalent_text_chunks_have_same_hash() -> None:
    first = compute_chunk_hash(
        content_kind="text",
        normalized_text="Quarterly   revenue was 100.",
    )
    second = compute_chunk_hash(
        content_kind="text",
        normalized_text="Quarterly revenue was 100.",
    )

    assert first == second


def test_text_and_table_chunks_do_not_collide() -> None:
    text_hash = compute_chunk_hash(
        content_kind="text",
        normalized_text="100",
    )
    table_hash = compute_chunk_hash(
        content_kind="table",
        table_payload={"value": "100"},
    )

    assert text_hash != table_hash


def test_configuration_hash_is_independent_of_key_order() -> None:
    first = compute_config_hash(
        {"chunk_size": 500, "chunk_overlap": 50}
    )
    second = compute_config_hash(
        {"chunk_overlap": 50, "chunk_size": 500}
    )

    assert first == second


def test_profile_id_changes_when_configuration_changes() -> None:
    first = build_profile_id(
        "chunking-v1",
        {"chunk_size": 500},
    )
    second = build_profile_id(
        "chunking-v1",
        {"chunk_size": 700},
    )

    assert first != second


def test_canonical_json_is_stable() -> None:
    first = canonical_json({"b": 2, "a": 1})
    second = canonical_json({"a": 1, "b": 2})

    assert first == second
    assert first == '{"a":1,"b":2}'


def test_raw_hash_rejects_non_bytes() -> None:
    with pytest.raises(TypeError):
        compute_raw_file_hash("not bytes")  # type: ignore[arg-type]


def test_invalid_chunk_kind_is_rejected() -> None:
    with pytest.raises(ValueError):
        compute_chunk_hash(
            content_kind="image",
            normalized_text="unsupported",
        )
