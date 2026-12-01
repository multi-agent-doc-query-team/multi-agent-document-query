import io
import os
import csv
import hashlib
import json
import re
from datetime import date, datetime
from typing import List, Dict, Any, Optional
import pandas as pd
from pydantic import BaseModel, Field
import charset_normalizer
import lasio

from app.contracts import ParsedDocument, SourceUnit

class ParserError(Exception):
    """Standard exception for unrecoverable parsing errors."""
    pass


class RowLimitExceededError(ParserError):
    """Structured parser error used by the public upload validation boundary."""

    def __init__(
        self,
        format_name: str,
        filename: str,
        row_count: int,
        max_rows: int,
        count_kind: str = "data rows",
    ) -> None:
        self.format_name = format_name
        self.filename = filename
        self.row_count = row_count
        self.max_rows = max_rows
        self.count_kind = count_kind
        super().__init__(
            f"{format_name} file {filename} has {row_count} {count_kind}, "
            f"which exceeds the limit of {max_rows} rows."
        )



class TabularColumnSchema(BaseModel):
    name: str
    data_type: str
    units: Optional[str] = None
    unit_source: str = "unspecified"


class TabularRowSchema(BaseModel):
    row_id: str
    row_number: int
    values: Dict[str, Any]
    citation_locator: str


class FormulaCellMetadata(BaseModel):
    coordinate: str
    physical_row: int
    normalized_column_name: str
    expression: str
    cached_displayed_value: Any = None
    displayed_value_available: bool


class ExcelColumnHeader(BaseModel):
    column_index: int
    column_letter: str
    normalized_name: str
    source_cells: List[str] = Field(default_factory=list)
    merged_ranges: List[str] = Field(default_factory=list)


class ExcelPhysicalRow(BaseModel):
    row_number: int
    hidden: bool = False
    empty: bool = False


class ExcelSheetStructure(BaseModel):
    merged_ranges: List[str] = Field(default_factory=list)
    hidden_rows: List[int] = Field(default_factory=list)
    empty_rows: List[int] = Field(default_factory=list)
    header_rows: List[int] = Field(default_factory=lambda: [1])
    merged_header_ranges: List[str] = Field(default_factory=list)
    normalized_headers: List[ExcelColumnHeader] = Field(default_factory=list)
    physical_data_rows: List[ExcelPhysicalRow] = Field(default_factory=list)
    handling_policy: str = "preserve_values_and_record_structure"


class TabularMetadata(BaseModel):
    table_id: str
    file_name: str
    sheet_name: Optional[str] = None
    row_count: int
    physical_row_count: Optional[int] = None
    non_empty_row_count: Optional[int] = None
    column_count: int
    columns: List[TabularColumnSchema]
    rows: List[TabularRowSchema] = Field(default_factory=list)
    formula_policy: Dict[str, Any] = Field(default_factory=dict)
    formula_cells: List[FormulaCellMetadata] = Field(default_factory=list)
    excel_structure: Optional[ExcelSheetStructure] = None


EXCEL_FORMULA_POLICY: Dict[str, Any] = {
    "execute_formulas": False,
    "value_source": "cached_displayed_value",
    "missing_cached_value_behavior": "reject_calculation",
    "policy_version": "1.0",
}


def _generate_deterministic_id(prefix: str, content: str) -> str:
    """Generates a stable ID based on content hash."""
    content_hash = hashlib.sha256(content.encode('utf-8')).hexdigest()
    return f"{prefix}_{content_hash[:16]}"


_HEADER_UNIT_PATTERN = re.compile(
    r"^.+?\s*(?:\[\s*(?P<bracket>[^\[\]]+)\s*\]|\(\s*(?P<paren>[^()]+)\s*\))\s*$"
)


def _column_schema(name: Any, data_type: Any) -> TabularColumnSchema:
    """Build column metadata, accepting units only when declared in the header."""
    column_name = str(name)
    # Pandas 3 reports inferred text columns as ``str`` while Pandas 2 used
    # ``object``.  Keep the shared tabular-v1 contract independent of the
    # installed pandas version so ingestion and storage produce identical
    # schemas across supported environments.
    normalized_data_type = str(data_type)
    if normalized_data_type == "str":
        normalized_data_type = "object"
    match = _HEADER_UNIT_PATTERN.match(column_name)
    declared_unit = None
    if match:
        declared_unit = (match.group("bracket") or match.group("paren") or "").strip()
    return TabularColumnSchema(
        name=column_name,
        data_type=normalized_data_type,
        units=declared_unit or None,
        unit_source="header" if declared_unit else "unspecified",
    )


def _generate_table_id(table_kind: str, table_name: str, df: pd.DataFrame) -> str:
    """Return a stable table identity derived from its name, schema, and values."""
    normalized_table = df.to_json(
        orient="split",
        date_format="iso",
        date_unit="us",
        default_handler=str,
    )
    identity_content = f"{table_kind}\n{table_name}\n{normalized_table}"
    return _generate_deterministic_id("table", identity_content)


def _normalized_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert DataFrame values into deterministic, JSON-safe row dictionaries."""
    return json.loads(
        df.to_json(
            orient="records",
            date_format="iso",
            date_unit="us",
            default_handler=str,
        )
    )


def _build_row_metadata(
    df: pd.DataFrame,
    table_id: str,
    citation_prefix: str,
    first_source_row: int = 2,
    locator_values: Optional[List[Any]] = None,
    source_row_numbers: Optional[List[int]] = None,
) -> List[TabularRowSchema]:
    """Build stable row identities and source locators for normalized table rows."""
    rows: List[TabularRowSchema] = []
    records = _normalized_records(df)
    for offset, values in enumerate(records):
        row_number = source_row_numbers[offset] if source_row_numbers is not None else first_source_row + offset
        normalized_values = json.dumps(
            values,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        row_id = _generate_deterministic_id(
            "row",
            f"{table_id}\n{row_number}\n{normalized_values}",
        )
        locator_value = locator_values[offset] if locator_values is not None else row_number
        rows.append(
            TabularRowSchema(
                row_id=row_id,
                row_number=row_number,
                values=values,
                citation_locator=f"{citation_prefix}{locator_value}",
            )
        )
    return rows


def _source_unit_row_metadata(rows: List[TabularRowSchema]) -> List[Dict[str, Any]]:
    """Serialize normalized rows at the shared SourceUnit integration boundary."""
    return [row.model_dump(mode="json") for row in rows]


def _shared_tabular_schema(table_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Return the stable, JSON-safe boundary consumed by storage/calculations."""
    schema = {
        "schema_version": "tabular-v1",
        "table_id": table_meta["table_id"],
        "file_name": table_meta["file_name"],
        "sheet_name": table_meta.get("sheet_name"),
        "row_count": table_meta["row_count"],
        "column_count": table_meta["column_count"],
        "columns": table_meta["columns"],
        "rows": table_meta["rows"],
        "formula_policy": table_meta.get("formula_policy", {}),
        "formula_cells": table_meta.get("formula_cells", []),
        "agent3_argument_contract": {
            "file_id": "authorized user_file_id",
            "column": "primary/value/curve column",
            "group_by": "grouping or first comparison column",
            "start_row_id": "percentage-change starting source row",
            "start_column": "percentage-change starting source column",
            "end_row_id": "percentage-change ending source row",
            "end_column": "percentage-change ending source column",
            "depth_start": "LAS interval start",
            "depth_end": "LAS interval end",
        },
    }
    for key in ("physical_row_count", "non_empty_row_count"):
        if table_meta.get(key) is not None:
            schema[key] = table_meta[key]
    for key in (
        "csv_dialect",
        "depth_column",
        "depth_unit",
        "null_value",
        "curve_metadata",
        "excel_structure",
        "excel_row_metadata",
    ):
        if key in table_meta:
            schema[key] = table_meta[key]
    return schema


def _storage_table_payload(table_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Build Intern 4's canonical persistence payload from rich table metadata."""
    payload = {
        "sheet_name": table_meta.get("sheet_name") or "Sheet 1",
        "columns": [
            {
                "name": column["name"],
                "data_type": column["data_type"],
                "unit": column.get("units"),
            }
            for column in table_meta["columns"]
        ],
        # Storage assigns canonical UUID row IDs. Parser-specific row identity
        # and citations remain available separately in tabular_schema.
        "rows": [row["values"] for row in table_meta["rows"]],
        "formula_cells": list(table_meta.get("formula_cells", [])),
        "formula_policy": dict(table_meta.get("formula_policy") or {}),
    }
    for key in ("depth_column", "depth_unit", "null_value"):
        if key in table_meta:
            payload[key] = table_meta[key]
    return payload


def _decode_text_strict(file_bytes: bytes, filename: str) -> tuple[str, str, List[str]]:
    """Decode without replacement characters and report any encoding fallback."""
    detection = charset_normalizer.from_bytes(file_bytes).best()
    detected_encoding = detection.encoding if detection and detection.encoding else None
    candidates = [detected_encoding, "utf-8-sig", "utf-8", "latin-1"]
    attempted: List[str] = []

    for encoding in candidates:
        if not encoding or encoding.lower() in attempted:
            continue
        attempted.append(encoding.lower())
        try:
            decoded = file_bytes.decode(encoding, errors="strict")
        except (UnicodeDecodeError, LookupError):
            continue

        warnings: List[str] = []
        if detected_encoding and encoding.lower() != detected_encoding.lower():
            warnings.append(
                f"Encoding detection suggested '{detected_encoding}' but strict decoding failed; "
                f"decoded {filename} as '{encoding}' without replacing bytes."
            )
        elif not detected_encoding:
            warnings.append(
                f"Encoding could not be detected confidently; decoded {filename} as '{encoding}' "
                "without replacing bytes."
            )
        return decoded, encoding, warnings

    raise ParserError(
        f"Could not decode {filename} without data loss; attempted encodings: {', '.join(attempted)}."
    )


def _detect_csv_dialect(text: str, filename: str) -> tuple[str, bool]:
    """Detect an approved delimiter and whether the first record is a header."""
    sample_lines = [line for line in text.splitlines() if line.strip()][:20]
    if not sample_lines:
        raise ParserError(f"CSV file {filename} contains no readable records.")
    sample = "\n".join(sample_lines)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        has_header = csv.Sniffer().has_header(sample)
    except csv.Error as exc:
        # A valid one-column CSV has no delimiter to sniff. Treat it as a
        # comma dialect while still applying header detection.
        if not any(delimiter in sample for delimiter in (",", ";", "\t", "|")):
            try:
                return ",", csv.Sniffer().has_header(sample)
            except csv.Error:
                return ",", True
        raise ParserError(
            f"Could not detect a supported CSV delimiter in {filename}; "
            "supported delimiters are comma, semicolon, tab and pipe."
        ) from exc
    return dialect.delimiter, has_header


def _json_safe_scalar(value: Any) -> Any:
    """Normalize an Excel cached value for metadata serialization."""
    if value is None:
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "item"):
        value = value.item()
    return value


def _normalize_excel_merged_headers(
    sheet: Any,
) -> tuple[Optional[List[str]], int, List[ExcelColumnHeader], List[str], List[str]]:
    """Normalize a rectangular merged header block anchored in the true worksheet header row."""
    from openpyxl.utils import get_column_letter

    all_ranges = sorted(sheet.merged_cells.ranges, key=lambda item: str(item))
    
    # A merged range anchored on row 1 is itself strong evidence that row 1 is
    # the header, even though only the anchor cell contains a value. Falling
    # through to the first row with multiple values would incorrectly promote
    # the first data row to a header for layouts such as A1:B1="Measurements".
    top_anchored_ranges = [cell_range for cell_range in all_ranges if cell_range.min_row == 1]
    start_row = 1
    if not top_anchored_ranges:
        for row in range(1, min(10, sheet.max_row + 1)):
            non_empty_count = sum(
                1 for col in range(1, sheet.max_column + 1)
                if sheet.cell(row=row, column=col).value is not None
                and str(sheet.cell(row=row, column=col).value).strip()
            )
            if non_empty_count > 1:
                start_row = row
                break

    top_ranges = [cell_range for cell_range in all_ranges if cell_range.min_row == start_row]
    
    if not top_ranges:
        header_depth = start_row
        normalized_headers = []
        base_names = []
        for col in range(1, sheet.max_column + 1):
            cell = sheet.cell(row=header_depth, column=col)
            val = cell.value
            base_name = str(val).strip() if val is not None and str(val).strip() else f"Column {get_column_letter(col)}"
            base_names.append(base_name)
            normalized_headers.append(
                ExcelColumnHeader(
                    column_index=col,
                    column_letter=get_column_letter(col),
                    normalized_name=base_name,
                    source_cells=[cell.coordinate],
                    merged_ranges=[]
                )
            )
        counts = {}
        unique_names = []
        warnings = []
        for index, base_name in enumerate(base_names):
            counts[base_name] = counts.get(base_name, 0) + 1
            occurrence = counts[base_name]
            unique_name = base_name if occurrence == 1 else f"{base_name} | {occurrence}"
            unique_names.append(unique_name)
            normalized_headers[index].normalized_name = unique_name
            if occurrence > 1:
                warnings.append(f"Header '{base_name}' is repeated; renamed to '{unique_name}'.")
                
        return unique_names, header_depth, normalized_headers, [], warnings

    header_depth = max(cell_range.max_row for cell_range in top_ranges)
    max_column = sheet.max_column

    # A horizontal parent header commonly uses the next row for child labels.
    if header_depth == start_row and any(cell_range.max_col > cell_range.min_col for cell_range in top_ranges):
        next_row = [sheet.cell(row=start_row + 1, column=column).value for column in range(1, max_column + 1)]
        if next_row and all(isinstance(value, str) and value.strip() for value in next_row):
            header_depth = start_row + 1

    header_ranges = [
        cell_range
        for cell_range in all_ranges
        if cell_range.min_row <= header_depth and cell_range.max_row >= 1
    ]
    header_range_names = [str(cell_range) for cell_range in header_ranges]
    warnings: List[str] = []
    normalized_headers: List[ExcelColumnHeader] = []
    base_names: List[str] = []

    def resolved_header_cell(row: int, column: int) -> tuple[Any, str, Optional[str]]:
        for cell_range in header_ranges:
            if cell_range.min_row <= row <= cell_range.max_row and cell_range.min_col <= column <= cell_range.max_col:
                anchor = sheet.cell(row=cell_range.min_row, column=cell_range.min_col)
                return anchor.value, anchor.coordinate, str(cell_range)
        cell = sheet.cell(row=row, column=column)
        return cell.value, cell.coordinate, None

    for column in range(1, max_column + 1):
        levels: List[str] = []
        source_cells: List[str] = []
        source_ranges: List[str] = []
        for row in range(1, header_depth + 1):
            value, source_cell, source_range = resolved_header_cell(row, column)
            if value is None or not str(value).strip():
                continue
            label = str(value).strip()
            if not levels or levels[-1] != label:
                levels.append(label)
            if source_cell not in source_cells:
                source_cells.append(source_cell)
            if source_range and source_range not in source_ranges:
                source_ranges.append(source_range)

        if levels:
            base_name = " | ".join(levels)
        else:
            base_name = f"Column {get_column_letter(column)}"
            warnings.append(
                f"Column {get_column_letter(column)} has no resolvable label in merged header rows "
                f"1-{header_depth}; assigned deterministic name '{base_name}'."
            )
        base_names.append(base_name)
        normalized_headers.append(
            ExcelColumnHeader(
                column_index=column,
                column_letter=get_column_letter(column),
                normalized_name=base_name,
                source_cells=source_cells,
                merged_ranges=source_ranges,
            )
        )

    counts: Dict[str, int] = {}
    unique_names: List[str] = []
    for index, base_name in enumerate(base_names):
        counts[base_name] = counts.get(base_name, 0) + 1
        occurrence = counts[base_name]
        unique_name = base_name if occurrence == 1 else f"{base_name} | {occurrence}"
        unique_names.append(unique_name)
        normalized_headers[index].normalized_name = unique_name
        if occurrence > 1:
            warnings.append(
                f"Merged header label '{base_name}' is repeated; column "
                f"{normalized_headers[index].column_letter} was renamed to '{unique_name}'."
            )

    return unique_names, header_depth, normalized_headers, header_range_names, warnings


def _extract_excel_formula_metadata(
    file_bytes: bytes,
) -> tuple[
    Dict[str, List[FormulaCellMetadata]],
    Dict[str, ExcelSheetStructure],
    List[str],
]:
    """Read formulas and cached displayed values without evaluating workbook code."""
    try:
        from openpyxl import load_workbook

        formula_book = load_workbook(
            io.BytesIO(file_bytes),
            data_only=False,
            read_only=False,
            keep_links=False,
        )
        value_book = load_workbook(
            io.BytesIO(file_bytes),
            data_only=True,
            read_only=True,
            keep_links=False,
        )
    except Exception as exc:
        return {}, {}, [f"Excel formula and structure metadata unavailable: {exc}"]

    formulas_by_sheet: Dict[str, List[FormulaCellMetadata]] = {}
    structures_by_sheet: Dict[str, ExcelSheetStructure] = {}
    warnings: List[str] = []
    try:
        for sheet_name in formula_book.sheetnames:
            formula_sheet = formula_book[sheet_name]
            value_sheet = value_book[sheet_name]
            formula_cells: List[FormulaCellMetadata] = []
            merged_ranges = sorted(str(cell_range) for cell_range in formula_sheet.merged_cells.ranges)
            hidden_rows = sorted(
                row_number
                for row_number, dimension in formula_sheet.row_dimensions.items()
                if dimension.hidden
            )
            empty_rows = []
            for row_number in range(1, formula_sheet.max_row + 1):
                if all(
                    formula_sheet.cell(row=row_number, column=column_number).value is None
                    for column_number in range(1, formula_sheet.max_column + 1)
                ):
                    empty_rows.append(row_number)
            normalized_names, header_depth, normalized_headers, merged_header_ranges, header_warnings = (
                _normalize_excel_merged_headers(formula_sheet)
            )
            if normalized_names:
                normalized_column_names = normalized_names
            else:
                normalized_column_names = []
                for column_number in range(1, formula_sheet.max_column + 1):
                    header_value = formula_sheet.cell(row=header_depth, column=column_number).value
                    normalized_column_names.append(
                        str(header_value).strip()
                        if header_value is not None and str(header_value).strip()
                        else f"Column {column_number}"
                    )
            warnings.extend(f"Sheet '{sheet_name}': {warning}" for warning in header_warnings)
            structures_by_sheet[sheet_name] = ExcelSheetStructure(
                merged_ranges=merged_ranges,
                hidden_rows=hidden_rows,
                empty_rows=empty_rows,
                header_rows=list(range(1, header_depth + 1)),
                merged_header_ranges=merged_header_ranges,
                normalized_headers=normalized_headers,
                physical_data_rows=[
                    ExcelPhysicalRow(
                        row_number=row_number,
                        hidden=row_number in hidden_rows,
                        empty=row_number in empty_rows,
                    )
                    for row_number in range(header_depth + 1, formula_sheet.max_row + 1)
                ],
            )
            if merged_ranges:
                warnings.append(
                    f"Sheet '{sheet_name}' contains merged ranges {merged_ranges}; header values are normalized "
                    "from their anchor cells and original ranges remain in excel_structure metadata."
                )
            if hidden_rows:
                warnings.append(
                    f"Sheet '{sheet_name}' contains hidden rows {hidden_rows}; their values remain included."
                )
            if empty_rows:
                warnings.append(
                    f"Sheet '{sheet_name}' contains empty rows {empty_rows}; their positions are recorded."
                )
            for row in formula_sheet.iter_rows():
                for cell in row:
                    if cell.data_type != "f":
                        continue
                    displayed_value = _json_safe_scalar(value_sheet[cell.coordinate].value)
                    available = displayed_value is not None
                    formula_cells.append(
                        FormulaCellMetadata(
                            coordinate=cell.coordinate,
                            physical_row=cell.row,
                            normalized_column_name=normalized_column_names[cell.column - 1],
                            expression=str(cell.value),
                            cached_displayed_value=displayed_value,
                            displayed_value_available=available,
                        )
                    )
                    if not available:
                        warnings.append(
                            f"Sheet '{sheet_name}' formula cell {cell.coordinate} has no cached displayed value."
                        )
            formulas_by_sheet[sheet_name] = formula_cells
    finally:
        formula_book.close()
        value_book.close()
    return formulas_by_sheet, structures_by_sheet, warnings


class CSVParser:
    """
    Parser for CSV files.
    Decodes text, validates row count limit (<= 5,000), and generates a ParsedDocument.
    """
    def __init__(self, max_rows: int = 5000):
        self.parser_version = "pandas-csv-1.0"
        self.max_rows = max_rows

    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        if not file_bytes:
            raise ParserError(f"CSV file {filename} is empty.")

        text_content, encoding, warnings = _decode_text_strict(file_bytes, filename)
        delimiter, header_detected = _detect_csv_dialect(text_content, filename)
        try:
            df = pd.read_csv(io.StringIO(text_content), sep=delimiter, header=0 if header_detected else None)
        except Exception as exc:
            raise ParserError(f"Failed to parse CSV file {filename}: {str(exc)}") from exc

        if not header_detected:
            warnings.append(
                f"No header row was detected in {filename}; deterministic column names were generated by pandas."
            )

        row_count = len(df)
        if row_count > self.max_rows:
            raise RowLimitExceededError("CSV", filename, row_count, self.max_rows)

        col_schemas = [
            _column_schema(col, df[col].dtype)
            for col in df.columns
        ]

        table_id = _generate_table_id("csv", "default_sheet", df)
        rows = _build_row_metadata(df, table_id, "CSV row ")

        table_meta = TabularMetadata(
            table_id=table_id,
            file_name=filename,
            row_count=row_count,
            column_count=len(df.columns),
            columns=col_schemas,
            rows=rows,
        ).model_dump()
        table_meta["csv_dialect"] = {
            "delimiter": delimiter,
            "encoding": encoding,
            "header_detected": header_detected,
        }

        # Markdown representation of the tabular data
        table_md = df.to_markdown(index=False) if not df.empty else "[EMPTY TABLE]"
        content_summary = f"--- CSV Table ---\nRows: {row_count}, Columns: {len(df.columns)}\n\n{table_md}"

        unit_id = _generate_deterministic_id("unit_csv", content_summary)
        citation = f"Sheet 1 (Rows 1-{row_count})" if row_count > 0 else "Sheet 1 (Empty)"

        unit = SourceUnit(
            unit_id=unit_id,
            unit_type="sheet",
            content=content_summary,
            metadata={
                "filename": filename,
                "table_id": table_id,
                "row_count": row_count,
                "column_count": len(df.columns),
                "rows": _source_unit_row_metadata(rows),
                "csv_dialect": table_meta["csv_dialect"],
                "tabular_schema": _shared_tabular_schema(table_meta),
                "content_kind": "table",
                "table_payload": _storage_table_payload(table_meta),
            },
            citation_locator=citation
        )

        doc_id = _generate_deterministic_id("doc_csv", content_summary)
        if df.empty:
            warnings.append(f"CSV file {filename} contains no data rows.")

        return ParsedDocument(
            document_id=doc_id,
            detected_type="text/csv",
            parser_version=self.parser_version,
            complete_normalized_content=content_summary,
            source_units=[unit],
            table_metadata={"default_sheet": table_meta},
            warnings=warnings
        )


class ExcelParser:
    """
    Parser for Excel files (.xlsx, .xls).
    Parses multi-sheet workbooks, enforces cumulative/per-sheet 5,000 row limits,
    and extracts cached values/formulas.
    """
    def __init__(self, max_rows: int = 5000):
        self.parser_version = "pandas-openpyxl-1.0"
        self.max_rows = max_rows

    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        if not file_bytes:
            raise ParserError(f"Excel file {filename} is empty.")

        try:
            excel_file = pd.ExcelFile(io.BytesIO(file_bytes))
        except Exception as e:
            raise ParserError(f"Failed to open Excel file {filename}: {str(e)}") from e

        source_units: List[SourceUnit] = []
        full_content_blocks: List[str] = []
        table_metadata: Dict[str, Any] = {}
        warnings: List[str] = []
        total_data_rows = 0
        formulas_by_sheet, structures_by_sheet, formula_warnings = _extract_excel_formula_metadata(file_bytes)
        warnings.extend(formula_warnings)

        for sheet_name in excel_file.sheet_names:
            try:
                structure = structures_by_sheet.get(sheet_name)
                normalized_headers = structure.normalized_headers if structure else []
                if normalized_headers:
                    header_depth = len(structure.header_rows)
                    df = pd.read_excel(excel_file, sheet_name=sheet_name, header=None, skiprows=header_depth)
                    if len(df.columns) != len(normalized_headers):
                        raise ParserError(
                            f"Merged header layout in sheet '{sheet_name}' of {filename} is ambiguous: "
                            f"resolved {len(normalized_headers)} headers for {len(df.columns)} data columns. "
                            "Use a rectangular merged header block beginning in row 1."
                        )
                    df.columns = [header.normalized_name for header in normalized_headers]
                    first_source_row = header_depth + 1
                else:
                    df = pd.read_excel(excel_file, sheet_name=sheet_name)
                    first_source_row = 2

                physical_rows = structure.physical_data_rows if structure else []
                if physical_rows:
                    if len(df) > len(physical_rows):
                        raise ParserError(
                            f"Excel row mapping in sheet '{sheet_name}' of {filename} is ambiguous: "
                            f"parsed {len(df)} rows but found {len(physical_rows)} physical worksheet rows."
                        )
                    if len(df) < len(physical_rows):
                        # pandas may trim trailing blank worksheet rows. Restore
                        # them so every physical row remains addressable.
                        df = df.reindex(range(len(physical_rows)))
                    source_row_numbers = [row.row_number for row in physical_rows]
                else:
                    source_row_numbers = list(range(first_source_row, first_source_row + len(df)))
            except Exception as e:
                if isinstance(e, ParserError):
                    raise
                warnings.append(f"Could not parse sheet '{sheet_name}' in {filename}: {str(e)}")
                continue

            sheet_rows = len(df)
            if physical_rows:
                non_empty_sheet_rows = sum(not row.empty for row in physical_rows)
            else:
                non_empty_sheet_rows = int(df.notna().any(axis=1).sum())
            total_data_rows += non_empty_sheet_rows
            if total_data_rows > self.max_rows:
                raise RowLimitExceededError(
                    "Excel",
                    filename,
                    total_data_rows,
                    self.max_rows,
                    count_kind="cumulative non-empty data rows",
                )

            col_schemas = [
                _column_schema(col, df[col].dtype)
                for col in df.columns
            ]

            table_id = _generate_table_id("excel", sheet_name, df)
            rows = _build_row_metadata(
                df,
                table_id,
                f"Sheet '{sheet_name}' row ",
                first_source_row=first_source_row,
                source_row_numbers=source_row_numbers,
            )

            table_meta = TabularMetadata(
                table_id=table_id,
                file_name=filename,
                sheet_name=sheet_name,
                row_count=sheet_rows,
                physical_row_count=sheet_rows,
                non_empty_row_count=non_empty_sheet_rows,
                column_count=len(df.columns),
                columns=col_schemas,
                rows=rows,
                formula_policy=dict(EXCEL_FORMULA_POLICY),
                formula_cells=formulas_by_sheet.get(sheet_name, []),
                excel_structure=structures_by_sheet.get(sheet_name),
            ).model_dump()
            row_state_by_number = {
                row.row_number: row
                for row in (structure.physical_data_rows if structure else [])
            }
            table_meta["excel_row_metadata"] = [
                {
                    "row_id": row.row_id,
                    "row_number": row.row_number,
                    "citation_locator": row.citation_locator,
                    "hidden": row_state_by_number.get(row.row_number).hidden
                    if row.row_number in row_state_by_number else False,
                    "empty": row_state_by_number.get(row.row_number).empty
                    if row.row_number in row_state_by_number else False,
                }
                for row in rows
            ]

            table_metadata[sheet_name] = table_meta

            table_md = df.to_markdown(index=False) if not df.empty else "[EMPTY SHEET]"
            sheet_content = f"--- Sheet: {sheet_name} ---\nRows: {sheet_rows}, Columns: {len(df.columns)}\n\n{table_md}"
            full_content_blocks.append(sheet_content)

            unit_id = _generate_deterministic_id("unit_excel", sheet_content)
            citation = f"Sheet '{sheet_name}' (Rows 1-{sheet_rows})" if sheet_rows > 0 else f"Sheet '{sheet_name}' (Empty)"

            unit = SourceUnit(
                unit_id=unit_id,
                unit_type="sheet",
                content=sheet_content,
                metadata={
                    "filename": filename,
                    "table_id": table_id,
                    "sheet_name": sheet_name,
                    "row_count": sheet_rows,
                    "physical_row_count": sheet_rows,
                    "non_empty_row_count": non_empty_sheet_rows,
                    "rows": _source_unit_row_metadata(rows),
                    "excel_row_metadata": table_meta["excel_row_metadata"],
                    "tabular_schema": _shared_tabular_schema(table_meta),
                    "content_kind": "table",
                    "table_payload": _storage_table_payload(table_meta),
                },
                citation_locator=citation
            )
            source_units.append(unit)

        complete_content = "\n\n".join(full_content_blocks) if full_content_blocks else "[EMPTY WORKBOOK]"
        doc_id = _generate_deterministic_id("doc_excel", complete_content)

        extension = os.path.splitext(filename)[1].casefold()
        detected_type = (
            "application/vnd.ms-excel"
            if extension == ".xls"
            else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        return ParsedDocument(
            document_id=doc_id,
            detected_type=detected_type,
            parser_version=self.parser_version,
            complete_normalized_content=complete_content,
            source_units=source_units,
            table_metadata=table_metadata,
            warnings=warnings
        )


class LASParser:
    """
    Parser for LAS (Log ASCII Standard) well-log files using lasio.
    Extracts curve metadata, units, well header parameters, depth intervals, and null markers.
    """
    def __init__(self, max_rows: int = 5000):
        self.parser_version = "lasio-1.1"
        self.max_rows = max_rows

    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        if not file_bytes:
            raise ParserError(f"LAS file {filename} is empty.")

        try:
            # Decode LAS bytes
            detection = charset_normalizer.from_bytes(file_bytes).best()
            encoding = detection.encoding if detection and detection.encoding else 'utf-8'
            text_content = file_bytes.decode(encoding, errors='replace')
        except Exception as e:
            text_content = file_bytes.decode('latin-1', errors='replace')

        try:
            las = lasio.read(io.StringIO(text_content))
        except Exception as e:
            raise ParserError(f"lasio failed to parse LAS file {filename}: {str(e)}") from e

        df = las.df()
        row_count = len(df)
        if row_count > self.max_rows:
            raise RowLimitExceededError(
                "LAS", filename, row_count, self.max_rows, count_kind="depth records"
            )

        # Collect Header & Curve Information
        header_info: List[str] = ["--- LAS Header Information ---"]
        if hasattr(las, 'well') and las.well:
            for item in las.well:
                unit_str = f" {item.unit}" if item.unit else ""
                header_info.append(f"{item.descr} ({item.mnemonic}): {item.value}{unit_str}")
                
        if hasattr(las, 'params') and las.params:
            header_info.append("\n--- LAS Parameters ---")
            for item in las.params:
                unit_str = f" {item.unit}" if item.unit else ""
                header_info.append(f"{item.descr} ({item.mnemonic}): {item.value}{unit_str}")
                
        if hasattr(las, 'other') and las.other:
            header_info.append("\n--- LAS Other Information ---")
            header_info.append(str(las.other).strip())

        curves_info: List[str] = ["\n--- LAS Curve Metadata ---"]
        col_schemas: List[TabularColumnSchema] = []
        for curve in las.curves:
            api_code = getattr(curve, 'API_code', getattr(curve, 'api_code', ''))
            curves_info.append(f"Curve {curve.mnemonic} [{curve.unit}]: {curve.descr} (API: {api_code})")
            col_schemas.append(
                TabularColumnSchema(
                    name=curve.mnemonic,
                    data_type="float64",
                    units=curve.unit if curve.unit else None,
                    unit_source="las_curve" if curve.unit else "unspecified",
                )
            )

        # Depth Interval & Summary
        index_name = las.curves[0].mnemonic if las.curves else "INDEX"
        start_depth = las.well.STRT.value if hasattr(las.well, 'STRT') and las.well.STRT else (df.index.min() if not df.empty else 0)
        stop_depth = las.well.STOP.value if hasattr(las.well, 'STOP') and las.well.STOP else (df.index.max() if not df.empty else 0)
        strt_unit = getattr(las.well.STRT, 'unit', '') if hasattr(las.well, 'STRT') and las.well.STRT else ''
        curve_unit = las.curves[0].unit if las.curves and hasattr(las.curves[0], 'unit') else ''
        depth_unit = strt_unit.strip() or curve_unit.strip() or None
        warnings: List[str] = []
        if depth_unit is None:
            warnings.append(
                f"LAS file {filename} does not declare a depth unit; "
                "depth values and citations are preserved without assuming a unit."
            )

        depth_range_unit = f" {depth_unit}" if depth_unit else ""

        header_content = (
            "--- LAS Well Log ---\n"
            + "\n".join(header_info) + "\n"
            + "\n".join(curves_info) + "\n\n"
            + f"Depth Range: {start_depth} - {stop_depth}{depth_range_unit} ({row_count} samples)\n"
        )
        
        data_md = df.to_markdown() if not df.empty else "[NO LOG DATA]"
        table_content = f"Depth Range: {start_depth} - {stop_depth}{depth_range_unit} ({row_count} samples)\n\n" + data_md

        complete_content = header_content + "\n" + table_content

        # LAS is one logical depth interval. Keep its header/curve metadata and
        # records in a single source unit so retrieval cannot separate the data
        # from the units and well context needed to interpret it correctly.
        table_unit_content = header_content + "\n" + table_content
        table_unit_id = _generate_deterministic_id("unit_las_table", table_unit_content)
        table_citation = f"Depth Interval {start_depth}-{stop_depth}{depth_range_unit}"
        
        las_table_df = df.reset_index()
        table_id = _generate_table_id("las", "las_data", las_table_df)
        depth_values = list(df.index)
        rows = _build_row_metadata(
            las_table_df,
            table_id,
            f"Depth {depth_unit} " if depth_unit else "Depth ",
            first_source_row=1,
            locator_values=depth_values,
        )

        table_unit = SourceUnit(
            unit_id=table_unit_id,
            unit_type="las_interval",
            content=table_unit_content,
            metadata={
                "filename": filename,
                "table_id": table_id,
                "start_depth": start_depth,
                "stop_depth": stop_depth,
                "depth_unit": depth_unit,
                "row_count": row_count,
                "null_value": las.well.NULL.value if hasattr(las.well, 'NULL') else -999.25,
                "rows": _source_unit_row_metadata(rows),
            },
            citation_locator=table_citation
        )

        doc_id = _generate_deterministic_id("doc_las", complete_content)

        table_meta = TabularMetadata(
            table_id=table_id,
            file_name=filename,
            row_count=row_count,
            column_count=len(las.curves),
            columns=col_schemas,
            rows=rows,
        ).model_dump()
        table_meta.update(
            {
                "depth_column": index_name,
                "depth_unit": depth_unit,
                "null_value": las.well.NULL.value if hasattr(las.well, "NULL") else -999.25,
                "curve_metadata": [column.model_dump(mode="json") for column in col_schemas],
            }
        )

        table_unit.metadata["tabular_schema"] = _shared_tabular_schema(table_meta)
        table_unit.metadata["content_kind"] = "table"
        table_unit.metadata["table_payload"] = _storage_table_payload(table_meta)

        return ParsedDocument(
            document_id=doc_id,
            detected_type="application/vnd.las",
            parser_version=self.parser_version,
            complete_normalized_content=complete_content,
            source_units=[table_unit],
            table_metadata={"las_data": table_meta},
            warnings=warnings
        )
