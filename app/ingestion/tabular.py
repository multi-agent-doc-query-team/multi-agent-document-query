import io
import os
import hashlib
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


class TabularMetadata(BaseModel):
    file_name: str
    sheet_name: Optional[str] = None
    row_count: int
    column_count: int
    columns: List[TabularColumnSchema]
    formula_policy: str = "cached_displayed_values"


def _generate_deterministic_id(prefix: str, content: str) -> str:
    """Generates a stable ID based on content hash."""
    content_hash = hashlib.sha256(content.encode('utf-8')).hexdigest()
    return f"{prefix}_{content_hash[:16]}"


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

        # Detect encoding
        detection = charset_normalizer.from_bytes(file_bytes).best()
        encoding = detection.encoding if detection and detection.encoding else 'utf-8'

        try:
            string_io = io.StringIO(file_bytes.decode(encoding, errors='replace'))
            df = pd.read_csv(string_io)
        except Exception as e:
            try:
                # Fallback decoding with latin-1
                string_io = io.StringIO(file_bytes.decode('latin-1', errors='replace'))
                df = pd.read_csv(string_io)
            except Exception as ex:
                raise ParserError(f"Failed to parse CSV file {filename}: {str(ex)}") from ex

        row_count = len(df)
        if row_count > self.max_rows:
            raise ParserError(
                f"CSV file {filename} has {row_count} rows, which exceeds the limit of {self.max_rows} rows."
            )

        col_schemas = [
            TabularColumnSchema(name=str(col), data_type=str(df[col].dtype))
            for col in df.columns
        ]

        table_meta = TabularMetadata(
            file_name=filename,
            row_count=row_count,
            column_count=len(df.columns),
            columns=col_schemas
        ).model_dump()

        # Markdown representation of the tabular data
        table_md = df.to_markdown(index=False) if not df.empty else "[EMPTY TABLE]"
        content_summary = f"--- CSV File: {filename} ---\nRows: {row_count}, Columns: {len(df.columns)}\n\n{table_md}"

        unit_id = _generate_deterministic_id("unit_csv", content_summary)
        citation = f"Sheet 1 (Rows 1-{row_count})" if row_count > 0 else "Sheet 1 (Empty)"

        unit = SourceUnit(
            unit_id=unit_id,
            unit_type="sheet",
            content=content_summary,
            metadata={"filename": filename, "row_count": row_count, "column_count": len(df.columns)},
            citation_locator=citation
        )

        doc_id = _generate_deterministic_id("doc_csv", content_summary)
        warnings = []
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
                TabularColumnSchema(name=str(col), data_type=str(df[col].dtype))
                for col in df.columns
            ]

            table_meta = TabularMetadata(
                file_name=filename,
                sheet_name=sheet_name,
                row_count=sheet_rows,
                column_count=len(df.columns),
                columns=col_schemas,
                formula_policy="cached_displayed_values"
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
                metadata={"filename": filename, "sheet_name": sheet_name, "row_count": sheet_rows},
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
                    units=curve.unit if curve.unit else None
                )
            )

        # Depth Interval & Summary
        index_name = las.curves[0].mnemonic if las.curves else "INDEX"
        start_depth = las.well.STRT.value if hasattr(las.well, 'STRT') and las.well.STRT else (df.index.min() if not df.empty else 0)
        stop_depth = las.well.STOP.value if hasattr(las.well, 'STOP') and las.well.STOP else (df.index.max() if not df.empty else 0)
        strt_unit = getattr(las.well.STRT, 'unit', '') if hasattr(las.well, 'STRT') and las.well.STRT else ''
        curve_unit = las.curves[0].unit if las.curves and hasattr(las.curves[0], 'unit') else ''
        depth_unit = (strt_unit.strip() or curve_unit.strip() or "FT")

        data_md = df.head(100).to_markdown() if not df.empty else "[NO LOG DATA]"
        complete_content = (
            f"--- LAS File: {filename} ---\n"
            + "\n".join(header_info) + "\n"
            + "\n".join(curves_info) + "\n\n"
            + f"Depth Range: {start_depth} - {stop_depth} {depth_unit} ({row_count} samples)\n\n"
            + data_md
        )

        unit_id = _generate_deterministic_id("unit_las", complete_content)
        citation = f"Depth Interval {start_depth}-{stop_depth} {depth_unit}"

        unit = SourceUnit(
            unit_id=unit_id,
            unit_type="las_interval",
            content=complete_content,
            metadata={
                "filename": filename,
                "start_depth": start_depth,
                "stop_depth": stop_depth,
                "depth_unit": depth_unit,
                "row_count": row_count,
                "null_value": las.well.NULL.value if hasattr(las.well, 'NULL') else -999.25
            },
            citation_locator=citation
        )

        doc_id = _generate_deterministic_id("doc_las", complete_content)

        table_meta = TabularMetadata(
            file_name=filename,
            row_count=row_count,
            column_count=len(las.curves),
            columns=col_schemas
        ).model_dump()

        return ParsedDocument(
            document_id=doc_id,
            detected_type="application/vnd.las",
            parser_version=self.parser_version,
            complete_normalized_content=complete_content,
            source_units=[unit],
            table_metadata={"las_data": table_meta},
            warnings=[]
        )
