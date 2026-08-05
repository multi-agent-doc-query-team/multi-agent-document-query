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
    cell: str
    formula: str
    displayed_value: Any = None
    displayed_value_available: bool


class ExcelSheetStructure(BaseModel):
    merged_ranges: List[str] = Field(default_factory=list)
    hidden_rows: List[int] = Field(default_factory=list)
    empty_rows: List[int] = Field(default_factory=list)
    handling_policy: str = "preserve_values_and_record_structure"


class TabularMetadata(BaseModel):
    table_id: str
    file_name: str
    sheet_name: Optional[str] = None
    row_count: int
    column_count: int
    columns: List[TabularColumnSchema]
    rows: List[TabularRowSchema] = Field(default_factory=list)
    formula_policy: str = "not_applicable"
    formula_cells: List[FormulaCellMetadata] = Field(default_factory=list)
    excel_structure: Optional[ExcelSheetStructure] = None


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
) -> List[TabularRowSchema]:
    """Build stable row identities and source locators for normalized table rows."""
    rows: List[TabularRowSchema] = []
    records = _normalized_records(df)
    for offset, values in enumerate(records):
        row_number = first_source_row + offset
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
        "formula_policy": table_meta.get("formula_policy", "not_applicable"),
        "agent3_argument_contract": {
            "file_id": "authorized user_file_id",
            "column": "primary/value/curve column",
            "group_by": "grouping or first comparison column",
            "value_a": "percentage-change starting value",
            "value_b": "percentage-change ending value",
            "depth_start": "LAS interval start",
            "depth_end": "LAS interval end",
        },
    }
    for key in ("csv_dialect", "depth_column", "depth_unit", "null_value", "curve_metadata"):
        if key in table_meta:
            schema[key] = table_meta[key]
    return schema


def _storage_table_payload(table_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Build Intern 4's canonical persistence payload from rich table metadata."""
    return {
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
    }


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
            structures_by_sheet[sheet_name] = ExcelSheetStructure(
                merged_ranges=merged_ranges,
                hidden_rows=hidden_rows,
                empty_rows=empty_rows,
            )
            if merged_ranges:
                warnings.append(
                    f"Sheet '{sheet_name}' contains merged ranges {merged_ranges}; values are preserved at their anchor cells."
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
                            cell=cell.coordinate,
                            formula=str(cell.value),
                            displayed_value=displayed_value,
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
            raise ParserError(
                f"CSV file {filename} has {row_count} rows, which exceeds the limit of {self.max_rows} rows."
            )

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
        content_summary = f"--- CSV File: {filename} ---\nRows: {row_count}, Columns: {len(df.columns)}\n\n{table_md}"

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
        total_rows = 0
        formulas_by_sheet, structures_by_sheet, formula_warnings = _extract_excel_formula_metadata(file_bytes)
        warnings.extend(formula_warnings)

        for sheet_name in excel_file.sheet_names:
            try:
                df = pd.read_excel(excel_file, sheet_name=sheet_name)
            except Exception as e:
                warnings.append(f"Could not parse sheet '{sheet_name}' in {filename}: {str(e)}")
                continue

            sheet_rows = len(df)
            total_rows += sheet_rows
            if total_rows > self.max_rows:
                raise ParserError(
                    f"Excel file {filename} total rows ({total_rows}) exceeds the limit of {self.max_rows} rows."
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
            )

            table_meta = TabularMetadata(
                table_id=table_id,
                file_name=filename,
                sheet_name=sheet_name,
                row_count=sheet_rows,
                column_count=len(df.columns),
                columns=col_schemas,
                rows=rows,
                formula_policy="cached_displayed_values_no_formula_execution",
                formula_cells=formulas_by_sheet.get(sheet_name, []),
                excel_structure=structures_by_sheet.get(sheet_name),
            ).model_dump()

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
                    "rows": _source_unit_row_metadata(rows),
                    "tabular_schema": _shared_tabular_schema(table_meta),
                    "content_kind": "table",
                    "table_payload": _storage_table_payload(table_meta),
                },
                citation_locator=citation
            )
            source_units.append(unit)

        complete_content = "\n\n".join(full_content_blocks) if full_content_blocks else "[EMPTY WORKBOOK]"
        doc_id = _generate_deterministic_id("doc_excel", complete_content)

        return ParsedDocument(
            document_id=doc_id,
            detected_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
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
        self.parser_version = "lasio-1.0"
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
            raise ParserError(
                f"LAS file {filename} record count ({row_count}) exceeds maximum allowed limit of {self.max_rows} rows."
            )

        # Collect Header & Curve Information
        header_info: List[str] = ["--- LAS Header Information ---"]
        if hasattr(las, 'well') and las.well:
            for item in las.well:
                header_info.append(f"Well {item.mnemonic} ({item.descr}): {item.value} {item.unit}")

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
        depth_unit = (strt_unit.strip() or curve_unit.strip() or "FT")

        # The normalized document must contain every accepted LAS record. Truncating
        # this representation would make later records unavailable to hashing,
        # storage, retrieval, and calculations.
        data_md = df.to_markdown() if not df.empty else "[NO LOG DATA]"
        complete_content = (
            f"--- LAS File: {filename} ---\n"
            + "\n".join(header_info) + "\n"
            + "\n".join(curves_info) + "\n\n"
            + f"Depth Range: {start_depth} - {stop_depth} {depth_unit} ({row_count} samples)\n\n"
            + data_md
        )

        unit_id = _generate_deterministic_id("unit_las", complete_content)
        citation = f"Depth Interval {start_depth}-{stop_depth} {depth_unit}"
        las_table_df = df.reset_index()
        table_id = _generate_table_id("las", "las_data", las_table_df)
        depth_values = list(df.index)
        rows = _build_row_metadata(
            las_table_df,
            table_id,
            f"Depth {depth_unit} ",
            first_source_row=1,
            locator_values=depth_values,
        )

        unit = SourceUnit(
            unit_id=unit_id,
            unit_type="las_interval",
            content=complete_content,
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
            citation_locator=citation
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

        unit.metadata["tabular_schema"] = _shared_tabular_schema(table_meta)
        unit.metadata["content_kind"] = "table"
        unit.metadata["table_payload"] = _storage_table_payload(table_meta)

        return ParsedDocument(
            document_id=doc_id,
            detected_type="application/vnd.las",
            parser_version=self.parser_version,
            complete_normalized_content=complete_content,
            source_units=[unit],
            table_metadata={"las_data": table_meta},
            warnings=[]
        )
