"""Focused tests for deterministic indexing input preparation."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence
from uuid import UUID
from uuid import uuid4

import pytest

from app.contracts import Chunk, ParsedDocument, SourceUnit
from app.storage.indexing import (
    IndexingResult,
    SessionOwnershipError,
    _prepare_units,
    build_default_chunks,
    build_indexing_profiles,
    create_simulated_user_session,
    index_parsed_document,
)
from app.storage.database import database_transaction


def _text_document() -> ParsedDocument:
    return ParsedDocument(
        document_id="document-text-1",
        detected_type="application/pdf",
        parser_version="pytest-parser-v1",
        complete_normalized_content="First page",
        source_units=[
            SourceUnit(
                unit_id="page-1",
                unit_type="page",
                content="First page",
                citation_locator="Page 1",
            )
        ],
    )


def _table_document() -> ParsedDocument:
    return ParsedDocument(
        document_id="document-table-1",
        detected_type="text/csv",
        parser_version="pytest-table-parser-v1",
        complete_normalized_content="Product,Quantity",
        source_units=[
            SourceUnit(
                unit_id="sheet-1",
                unit_type="sheet",
                content="Product,Quantity\nLaptop,2",
                metadata={
                    "content_kind": "table",
                    "sheet_name": "Sales",
                    "table_payload": {
                        "sheet_name": "Sales",
                        "columns": ["Product", "Quantity"],
                        "rows": [["Laptop", 2]],
                    },
                },
                citation_locator="Sheet Sales",
            )
        ],
    )


def _unique_page_document(
    marker: str,
    page_texts: Sequence[str],
) -> ParsedDocument:
    units = [
        SourceUnit(
            unit_id=f"{marker}-page-{ordinal}",
            unit_type="page",
            content=text,
            metadata={"page_number": ordinal},
            citation_locator=f"Page {ordinal}",
        )
        for ordinal, text in enumerate(page_texts, start=1)
    ]

    return ParsedDocument(
        document_id=f"document-{marker}",
        detected_type="application/pdf",
        parser_version=f"pytest-parser-{marker}",
        complete_normalized_content="\n\n".join(page_texts),
        source_units=units,
    )


def _require_local_postgres() -> None:
    if os.getenv("RUN_POSTGRES_TESTS") != "1":
        pytest.skip(
            "Set RUN_POSTGRES_TESTS=1 to run PostgreSQL tests"
        )


def _cleanup_indexing_results(
    *,
    user_ids: Sequence[UUID],
    results: Sequence[IndexingResult],
) -> None:
    document_ids = tuple(
        dict.fromkeys(
            result.canonical_document_id
            for result in results
        )
    )
    chunk_ids = tuple(
        dict.fromkeys(
            chunk_id
            for result in results
            for chunk_id in result.canonical_chunk_ids
        )
    )
    raw_hashes = tuple(
        dict.fromkeys(result.raw_file_hash for result in results)
    )

    with database_transaction() as connection:
        source_rows = connection.execute(
            """
            SELECT DISTINCT source_unit_id
            FROM document_units
            WHERE canonical_document_id = ANY(%s::uuid[])
            """,
            (list(document_ids),),
        ).fetchall()
        source_unit_ids = [
            row["source_unit_id"]
            for row in source_rows
        ]

        connection.execute(
            "DELETE FROM users WHERE user_id = ANY(%s::uuid[])",
            (list(user_ids),),
        )
        connection.execute(
            """
            DELETE FROM audit_events
            WHERE canonical_document_id = ANY(%s::uuid[])
            """,
            (list(document_ids),),
        )
        connection.execute(
            """
            DELETE FROM raw_file_objects
            WHERE raw_file_hash = ANY(%s::text[])
            """,
            (list(raw_hashes),),
        )
        connection.execute(
            """
            DELETE FROM canonical_documents
            WHERE canonical_document_id = ANY(%s::uuid[])
            """,
            (list(document_ids),),
        )

        if source_unit_ids:
            connection.execute(
                """
                DELETE FROM unit_chunks
                WHERE source_unit_id = ANY(%s::uuid[])
                """,
                (source_unit_ids,),
            )

        if chunk_ids:
            connection.execute(
                """
                DELETE FROM canonical_chunks
                WHERE canonical_chunk_id = ANY(%s::uuid[])
                """,
                (list(chunk_ids),),
            )

        if source_unit_ids:
            connection.execute(
                """
                DELETE FROM source_units
                WHERE source_unit_id = ANY(%s::uuid[])
                """,
                (source_unit_ids,),
            )


def test_default_table_chunk_preserves_structured_payload() -> None:
    chunks = build_default_chunks(_table_document())

    assert len(chunks) == 1
    assert chunks[0].metadata["content_kind"] == "table"
    assert chunks[0].metadata["table_payload"] == {
        "sheet_name": "Sales",
        "columns": ["Product", "Quantity"],
        "rows": [["Laptop", 2]],
    }
    assert "char_start" not in chunks[0].metadata


def test_structured_unit_without_table_payload_is_rejected() -> None:
    document = ParsedDocument(
        document_id="bad-table",
        detected_type="text/csv",
        parser_version="pytest-table-parser-v1",
        complete_normalized_content="A,B",
        source_units=[
            SourceUnit(
                unit_id="rows-1",
                unit_type="row_group",
                content="A,B",
                citation_locator="Rows 1-1",
            )
        ],
    )

    with pytest.raises(ValueError, match="table_payload"):
        build_default_chunks(document)


def test_duplicate_source_unit_ids_are_rejected() -> None:
    document = _text_document()
    document.source_units.append(
        SourceUnit(
            unit_id="page-1",
            unit_type="page",
            content="Second occurrence",
            citation_locator="Page 2",
        )
    )

    profiles = build_indexing_profiles(document)

    with pytest.raises(
        ValueError,
        match="Duplicate SourceUnit.unit_id",
    ):
        _prepare_units(document, profiles)


def test_custom_chunks_require_explicit_profiles() -> None:
    document = _text_document()
    custom_chunk = Chunk(
        chunk_id="custom-1",
        unit_id="page-1",
        document_id=document.document_id,
        content="First page",
        metadata={"content_kind": "text"},
    )

    with pytest.raises(
        ValueError,
        match="profiles must be supplied",
    ):
        index_parsed_document(
            user_id=uuid4(),
            session_id=uuid4(),
            filename="sample.pdf",
            media_type="application/pdf",
            file_bytes=b"sample",
            parsed_document=document,
            chunks=[custom_chunk],
        )


def test_table_payload_participates_in_unit_hash() -> None:
    first = _table_document()
    second = _table_document().model_copy(deep=True)
    second.source_units[0].metadata["table_payload"]["rows"] = [
        ["Laptop", 3]
    ]

    first_units = _prepare_units(
        first,
        build_indexing_profiles(first),
    )
    second_units = _prepare_units(
        second,
        build_indexing_profiles(second),
    )

    assert first_units[0].unit_hash != second_units[0].unit_hash


@pytest.mark.integration
def test_exact_file_is_reused_across_two_private_users(
    tmp_path: Path,
) -> None:
    _require_local_postgres()
    marker = uuid4().hex
    document = _unique_page_document(marker, [f"Shared {marker}"])
    first_session = create_simulated_user_session("pytest-user-one")
    second_session = create_simulated_user_session("pytest-user-two")
    results: list[IndexingResult] = []

    try:
        first = index_parsed_document(
            user_id=first_session.user_id,
            session_id=first_session.session_id,
            filename="shared.pdf",
            media_type="application/pdf",
            file_bytes=f"raw-{marker}".encode(),
            parsed_document=document,
            object_store_root=tmp_path,
        )
        results.append(first)

        second = index_parsed_document(
            user_id=second_session.user_id,
            session_id=second_session.session_id,
            filename="shared.pdf",
            media_type="application/pdf",
            file_bytes=f"raw-{marker}".encode(),
            parsed_document=document,
            object_store_root=tmp_path,
        )
        results.append(second)

        assert first.canonical_document_id == second.canonical_document_id
        assert first.canonical_chunk_ids == second.canonical_chunk_ids
        assert second.duplicate_kind == "exact_file_reuse"
        assert len(first.claimed_embedding_chunk_ids) == 1
        assert second.claimed_embedding_chunk_ids == ()
        assert first.user_file_id != second.user_file_id

    finally:
        if results:
            _cleanup_indexing_results(
                user_ids=[
                    first_session.user_id,
                    second_session.user_id,
                ],
                results=results,
            )


@pytest.mark.integration
def test_extended_document_reuses_common_pages(
    tmp_path: Path,
) -> None:
    _require_local_postgres()
    marker = uuid4().hex
    common_pages = [
        f"Common first page {marker}",
        f"Common second page {marker}",
    ]
    first_document = _unique_page_document(marker, common_pages)
    extended_document = _unique_page_document(
        marker,
        [*common_pages, f"New third page {marker}"],
    )
    session = create_simulated_user_session("pytest-partial-user")
    results: list[IndexingResult] = []

    try:
        first = index_parsed_document(
            user_id=session.user_id,
            session_id=session.session_id,
            filename="two-pages.pdf",
            media_type="application/pdf",
            file_bytes=f"two-{marker}".encode(),
            parsed_document=first_document,
            object_store_root=tmp_path,
        )
        results.append(first)

        second = index_parsed_document(
            user_id=session.user_id,
            session_id=session.session_id,
            filename="three-pages.pdf",
            media_type="application/pdf",
            file_bytes=f"three-{marker}".encode(),
            parsed_document=extended_document,
            object_store_root=tmp_path,
        )
        results.append(second)

        assert first.canonical_document_id != second.canonical_document_id
        assert second.duplicate_kind == "partial_content_reuse"
        assert second.statistics.reused_units == 2
        assert second.statistics.new_units == 1
        assert second.statistics.reused_chunks == 2
        assert second.statistics.new_chunks == 1

    finally:
        if results:
            _cleanup_indexing_results(
                user_ids=[session.user_id],
                results=results,
            )


@pytest.mark.integration
def test_unauthorized_session_writes_nothing(
    tmp_path: Path,
) -> None:
    _require_local_postgres()
    marker = uuid4().hex
    session = create_simulated_user_session("pytest-auth-user")
    document = _unique_page_document(marker, [f"Private {marker}"])

    try:
        with pytest.raises(SessionOwnershipError):
            index_parsed_document(
                user_id=session.user_id,
                session_id=uuid4(),
                filename="private.pdf",
                media_type="application/pdf",
                file_bytes=f"private-{marker}".encode(),
                parsed_document=document,
                object_store_root=tmp_path,
            )

        assert list(tmp_path.rglob("*")) == []

    finally:
        with database_transaction() as connection:
            connection.execute(
                "DELETE FROM users WHERE user_id = %s",
                (session.user_id,),
            )


@pytest.mark.integration
def test_concurrent_exact_uploads_do_not_violate_uniqueness(
    tmp_path: Path,
) -> None:
    _require_local_postgres()
    marker = uuid4().hex
    session = create_simulated_user_session("pytest-concurrent-user")
    document = _unique_page_document(marker, [f"Concurrent {marker}"])
    raw_bytes = f"concurrent-{marker}".encode()

    def upload_once() -> IndexingResult:
        return index_parsed_document(
            user_id=session.user_id,
            session_id=session.session_id,
            filename="concurrent.pdf",
            media_type="application/pdf",
            file_bytes=raw_bytes,
            parsed_document=document,
            object_store_root=tmp_path,
        )

    results: list[IndexingResult] = []

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda _: upload_once(), range(2)))

        assert len(results) == 2
        assert len({result.user_file_id for result in results}) == 1
        assert len(
            {result.canonical_document_id for result in results}
        ) == 1

    finally:
        if results:
            _cleanup_indexing_results(
                user_ids=[session.user_id],
                results=results,
            )
