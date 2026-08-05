import hashlib
import os
import io
from typing import List, Dict, Any
from app.contracts import ParsedDocument, SourceUnit

class TabularParser:
    """
    Safe, deterministic parser for CSV, Excel, and LAS tabular files.
    """
    def __init__(self):
        self.parser_version = "tabular-parser-1.0"

    def _generate_deterministic_id(self, prefix: str, content: str) -> str:
        content_hash = hashlib.sha256(content.encode('utf-8')).hexdigest()
        return f"{prefix}_{content_hash[:16]}"

    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        source_units: List[SourceUnit] = []
        warnings: List[str] = []
        _, ext = os.path.splitext(filename.lower())
        
        normalized = ""
        table_metadata = {}
        
        if ext == '.csv':
            content_str = file_bytes.decode('utf-8', errors='ignore')
            normalized = content_str
            unit_id = self._generate_deterministic_id("unit_csv", normalized)
            source_units.append(SourceUnit(
                unit_id=unit_id,
                unit_type="sheet",
                content=normalized,
                metadata={"rows": len(content_str.splitlines())},
                citation_locator="CSV Sheet"
            ))
            table_metadata["table_0"] = {
                "rows": len(content_str.splitlines()),
                "columns": len(content_str.splitlines()[0].split(",")) if content_str.splitlines() else 0
            }
        elif ext in ['.xls', '.xlsx']:
            import openpyxl
            wb = openpyxl.load_workbook(io.BytesIO(file_bytes), data_only=True)
            sheet_contents = []
            for sheet_name in wb.sheetnames:
                sheet = wb[sheet_name]
                rows = []
                for r in sheet.iter_rows(values_only=True):
                    if any(val is not None for val in r):
                        rows.append(",".join([str(val) if val is not None else "" for val in r]))
                sheet_text = f"--- Sheet {sheet_name} ---\n" + "\n".join(rows)
                sheet_contents.append(sheet_text)
                
                unit_id = self._generate_deterministic_id(f"unit_xls_{sheet_name}", sheet_text)
                source_units.append(SourceUnit(
                    unit_id=unit_id,
                    unit_type="sheet",
                    content=sheet_text,
                    metadata={"sheet_name": sheet_name, "rows": len(rows)},
                    citation_locator=f"Sheet - {sheet_name}"
                ))
            normalized = "\n\n".join(sheet_contents)
        elif ext == '.las':
            content_str = file_bytes.decode('utf-8', errors='ignore')
            normalized = content_str
            unit_id = self._generate_deterministic_id("unit_las", normalized)
            source_units.append(SourceUnit(
                unit_id=unit_id,
                unit_type="las_interval",
                content=normalized,
                metadata={},
                citation_locator="LAS Data"
            ))
        else:
            normalized = file_bytes.decode('utf-8', errors='ignore')
            unit_id = self._generate_deterministic_id("unit_text", normalized)
            source_units.append(SourceUnit(
                unit_id=unit_id,
                unit_type="row_group",
                content=normalized,
                metadata={},
                citation_locator="Tabular Data"
            ))

        doc_id = self._generate_deterministic_id("doc_tabular", normalized)
        return ParsedDocument(
            document_id=doc_id,
            detected_type=f"text/{ext.lstrip('.')}" if ext == '.csv' else "application/vnd.ms-excel",
            parser_version=self.parser_version,
            complete_normalized_content=normalized,
            source_units=source_units,
            table_metadata=table_metadata,
            warnings=warnings
        )
