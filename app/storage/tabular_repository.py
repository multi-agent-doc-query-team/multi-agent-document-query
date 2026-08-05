"""Authorization-aware access to normalized canonical table data."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid5

from app.storage.database import database_connection


TABULAR_ROW_NAMESPACE = UUID(
    "d9980470-a8b1-4bea-9ec4-cb5978222e62"
)


class TabularRepositoryError(Exception):
    """Base exception for tabular storage access."""


class TabularAuthorizationError(TabularRepositoryError):
    """Raised when a requested table is outside the active scope."""


class TabularPayloadError(TabularRepositoryError):
    """Raised when persisted structured table data is invalid."""


@dataclass(frozen=True, slots=True)
class TabularColumn:
    """One normalized column in an authorized table."""

    name: str
    data_type: str
    unit: str | None


@dataclass(frozen=True, slots=True)
class TabularRow:
    """One normalized row with a deterministic canonical identity."""

    row_id: UUID
    row_number: int
    values: dict[str, object]


@dataclass(frozen=True, slots=True)
class AuthorizedTableSummary:
    """Safe metadata for one table occurrence in an authorized file."""

    user_file_id: UUID
    table_id: UUID
    canonical_table_id: UUID
    filename: str
    detected_type: str
    sheet_name: str
    citation_locator: dict[str, object]
    row_count: int
    columns: tuple[TabularColumn, ...]


@dataclass(frozen=True, slots=True)
class AuthorizedTable:
    """Complete normalized table returned after authorization."""

    user_file_id: UUID
    table_id: UUID
    canonical_table_id: UUID
    filename: str
    detected_type: str
    sheet_name: str
    citation_locator: dict[str, object]
    columns: tuple[TabularColumn, ...]
    rows: tuple[TabularRow, ...]


_AUTHORIZED_TABLE_SQL = """
    SELECT
        files.user_file_id,
        files.original_filename,
        files.detected_type,
        occurrences.document_unit_id AS table_id,
        occurrences.source_unit_id AS canonical_table_id,
        occurrences.ordinal AS table_ordinal,
        occurrences.locator,
        occurrences.display_label,
        units.unit_kind,
        units.normalized_payload -> 'table_payload'
            AS table_payload
    FROM session_manifest_entries AS manifest
    INNER JOIN user_files AS files
        ON files.user_file_id = manifest.user_file_id
       AND files.user_id = manifest.user_id
    INNER JOIN document_units AS occurrences
        ON occurrences.canonical_document_id
         = files.canonical_document_id
    INNER JOIN source_units AS units
        ON units.source_unit_id = occurrences.source_unit_id
    WHERE manifest.user_id = %s
      AND manifest.session_id = %s
      AND manifest.user_file_id = %s
      AND files.status = 'ready'
      AND units.unit_kind IN (
          'sheet',
          'row_group',
          'las_interval'
      )
      AND units.normalized_payload ? 'table_payload'
"""


def stable_tabular_row_id(
    canonical_table_id: UUID | str,
    row_ordinal: int,
) -> UUID:
    """Return a stable row ID for a canonical table and row position."""

    normalized_table_id = _as_uuid(
        canonical_table_id,
        "canonical_table_id",
    )

    if isinstance(row_ordinal, bool) or not isinstance(
        row_ordinal,
        int,
    ):
        raise TypeError("row_ordinal must be an integer")

    if row_ordinal < 0:
        raise ValueError("row_ordinal cannot be negative")

    return uuid5(
        TABULAR_ROW_NAMESPACE,
        f"{normalized_table_id}:row:{row_ordinal}",
    )


def list_authorized_tables(
    *,
    user_id: UUID | str,
    session_id: UUID | str,
    user_file_id: UUID | str,
) -> tuple[AuthorizedTableSummary, ...]:
    """List structured tables reachable through the active manifest."""

    normalized_user_id = _as_uuid(user_id, "user_id")
    normalized_session_id = _as_uuid(session_id, "session_id")
    normalized_user_file_id = _as_uuid(
        user_file_id,
        "user_file_id",
    )

    query = _AUTHORIZED_TABLE_SQL + " ORDER BY occurrences.ordinal"

    with database_connection() as connection:
        records = connection.execute(
            query,
            (
                normalized_user_id,
                normalized_session_id,
                normalized_user_file_id,
            ),
        ).fetchall()

    return tuple(
        _build_summary(record)
        for record in records
    )


def load_authorized_table(
    *,
    user_id: UUID | str,
    session_id: UUID | str,
    user_file_id: UUID | str,
    table_id: UUID | str,
) -> AuthorizedTable:
    """Load one normalized table only after ownership authorization."""

    normalized_user_id = _as_uuid(user_id, "user_id")
    normalized_session_id = _as_uuid(session_id, "session_id")
    normalized_user_file_id = _as_uuid(
        user_file_id,
        "user_file_id",
    )
    normalized_table_id = _as_uuid(table_id, "table_id")

    query = (
        _AUTHORIZED_TABLE_SQL
        + " AND occurrences.document_unit_id = %s"
        + " ORDER BY occurrences.ordinal LIMIT 1"
    )

    with database_connection() as connection:
        record = connection.execute(
            query,
            (
                normalized_user_id,
                normalized_session_id,
                normalized_user_file_id,
                normalized_table_id,
            ),
        ).fetchone()

    if record is None:
        raise TabularAuthorizationError(
            "The requested table is not available in the active "
            "user and session manifest"
        )

    return _build_authorized_table(record)


def _build_summary(record: Mapping[str, Any]) -> AuthorizedTableSummary:
    table = _build_authorized_table(record)

    return AuthorizedTableSummary(
        user_file_id=table.user_file_id,
        table_id=table.table_id,
        canonical_table_id=table.canonical_table_id,
        filename=table.filename,
        detected_type=table.detected_type,
        sheet_name=table.sheet_name,
        citation_locator=table.citation_locator,
        row_count=len(table.rows),
        columns=table.columns,
    )


def _build_authorized_table(
    record: Mapping[str, Any],
) -> AuthorizedTable:
    payload = record["table_payload"]

    if not isinstance(payload, Mapping):
        raise TabularPayloadError(
            "Persisted table_payload must be a JSON object"
        )

    locator_value = record["locator"]
    locator = (
        dict(locator_value)
        if isinstance(locator_value, Mapping)
        else {}
    )

    columns = _parse_columns(payload)
    rows = _parse_rows(
        payload=payload,
        columns=columns,
        canonical_table_id=record["canonical_table_id"],
    )

    return AuthorizedTable(
        user_file_id=record["user_file_id"],
        table_id=record["table_id"],
        canonical_table_id=record["canonical_table_id"],
        filename=record["original_filename"],
        detected_type=record["detected_type"],
        sheet_name=_resolve_sheet_name(
            payload=payload,
            locator=locator,
            display_label=record["display_label"],
            table_ordinal=record["table_ordinal"],
        ),
        citation_locator=locator,
        columns=columns,
        rows=rows,
    )


def _parse_columns(
    payload: Mapping[str, Any],
) -> tuple[TabularColumn, ...]:
    raw_columns = payload.get("columns")

    if not isinstance(raw_columns, Sequence) or isinstance(
        raw_columns,
        (str, bytes),
    ):
        raise TabularPayloadError(
            "table_payload.columns must be an ordered list"
        )

    raw_units = payload.get("units", {})
    units = raw_units if isinstance(raw_units, Mapping) else {}

    parsed: list[TabularColumn] = []
    seen_names: set[str] = set()

    for raw_column in raw_columns:
        if isinstance(raw_column, str):
            name = raw_column.strip()
            data_type = "unknown"
            unit_value = units.get(name)
        elif isinstance(raw_column, Mapping):
            name = str(raw_column.get("name", "")).strip()
            data_type = str(
                raw_column.get(
                    "data_type",
                    raw_column.get("type", "unknown"),
                )
            ).strip().lower()
            unit_value = raw_column.get(
                "unit",
                units.get(name),
            )
        else:
            raise TabularPayloadError(
                "Each table column must be a name or schema object"
            )

        if not name:
            raise TabularPayloadError(
                "Table column names cannot be empty"
            )

        if name in seen_names:
            raise TabularPayloadError(
                f"Duplicate table column: {name}"
            )

        if not data_type:
            data_type = "unknown"

        unit = None
        if unit_value is not None:
            cleaned_unit = str(unit_value).strip()
            unit = cleaned_unit or None

        parsed.append(
            TabularColumn(
                name=name,
                data_type=data_type,
                unit=unit,
            )
        )
        seen_names.add(name)

    if not parsed:
        raise TabularPayloadError(
            "A structured table must contain at least one column"
        )

    return tuple(parsed)


def _parse_rows(
    *,
    payload: Mapping[str, Any],
    columns: tuple[TabularColumn, ...],
    canonical_table_id: UUID,
) -> tuple[TabularRow, ...]:
    raw_rows = payload.get("rows")

    if not isinstance(raw_rows, Sequence) or isinstance(
        raw_rows,
        (str, bytes),
    ):
        raise TabularPayloadError(
            "table_payload.rows must be an ordered list"
        )

    column_names = tuple(column.name for column in columns)
    expected_names = set(column_names)
    parsed: list[TabularRow] = []

    for ordinal, raw_row in enumerate(raw_rows):
        if isinstance(raw_row, Mapping):
            extra_names = {
                str(key)
                for key in raw_row.keys()
            } - expected_names

            if extra_names:
                raise TabularPayloadError(
                    "Row contains columns outside the declared schema: "
                    + ", ".join(sorted(extra_names))
                )

            values = {
                name: raw_row.get(name)
                for name in column_names
            }
        elif isinstance(raw_row, Sequence) and not isinstance(
            raw_row,
            (str, bytes),
        ):
            if len(raw_row) != len(column_names):
                raise TabularPayloadError(
                    "Row value count does not match the table schema"
                )

            values = dict(zip(column_names, raw_row, strict=True))
        else:
            raise TabularPayloadError(
                "Each table row must be an object or ordered list"
            )

        parsed.append(
            TabularRow(
                row_id=stable_tabular_row_id(
                    canonical_table_id,
                    ordinal,
                ),
                row_number=ordinal + 1,
                values=values,
            )
        )

    return tuple(parsed)


def _resolve_sheet_name(
    *,
    payload: Mapping[str, Any],
    locator: Mapping[str, Any],
    display_label: str | None,
    table_ordinal: int,
) -> str:
    candidates: list[object] = [payload.get("sheet_name")]

    locator_metadata = locator.get("metadata")
    if isinstance(locator_metadata, Mapping):
        candidates.append(locator_metadata.get("sheet_name"))

    candidates.extend(
        [
            display_label,
            locator.get("citation"),
        ]
    )

    for value in candidates:
        if value is None:
            continue

        cleaned = str(value).strip()
        if cleaned:
            return cleaned

    return f"Table {table_ordinal + 1}"


def _as_uuid(value: UUID | str, field_name: str) -> UUID:
    if isinstance(value, UUID):
        return value

    try:
        return UUID(str(value))
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError(
            f"{field_name} must be a valid UUID"
        ) from exc
