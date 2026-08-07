import os
from typing import Protocol, Dict, Optional, Any
import mimetypes

# We import the ParsedDocument contract from Intern 2's contracts module
from app.contracts import ParsedDocument

class ParserAdapter(Protocol):
    """
    Protocol defining the expected interface for all format-specific parsers.
    """
    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        ...

class ParserError(Exception):
    """Standard exception for unrecoverable parsing errors."""
    pass

class ParserRegistry:
    """
    Central registry for detecting file formats and routing them to the appropriate 
    deterministic adapter.
    """
    def __init__(self):
        self._adapters: Dict[str, ParserAdapter] = {}

    def register_adapter(self, mime_type: str, adapter: ParserAdapter):
        """Registers a parser adapter for a specific MIME type."""
        self._adapters[mime_type] = adapter

    def detect_format(self, file_bytes: bytes, filename: str) -> str:
        """
        Detects actual formats using content signatures/magic numbers first,
        falling back to mimetypes extension matching.
        """
        # 1. Content Signature Check (Magic Numbers)
        if file_bytes.startswith(b"%PDF-"):
            return "application/pdf"
            
        # ZIP-based Office docs (DOCX, PPTX, XLSX) all start with PK\x03\x04
        if file_bytes.startswith(b"PK\x03\x04"):
            _, ext = os.path.splitext(filename.lower())
            if ext == '.docx':
                return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            if ext == '.pptx':
                return "application/vnd.openxmlformats-officedocument.presentationml.presentation"
            if ext == '.xlsx':
                return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            
            mime, _ = mimetypes.guess_type(filename)
            if mime in ["application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"]:
                return mime
            return "application/zip" # Fallback if extension doesn't match office docs
            
        # Legacy Office docs (DOC, PPT, XLS) - OLECF signature
        if file_bytes.startswith(b"\xD0\xCF\x11\xE0"):
            _, ext = os.path.splitext(filename.lower())
            if ext == '.doc':
                return "application/msword"
            if ext == '.ppt':
                return "application/vnd.ms-powerpoint"
            if ext == '.xls':
                return "application/vnd.ms-excel"
                
            mime, _ = mimetypes.guess_type(filename)
            valid_legacy = [
                "application/msword",
                "application/vnd.ms-powerpoint",
                "application/vnd.ms-excel"
            ]
            if mime in valid_legacy:
                return mime
            return "application/octet-stream"

        # LAS files usually have a specific text header (e.g. ~Version)
        # Check first 50 bytes for safety
        header_sample = file_bytes[:50].decode('ascii', errors='ignore')
        if "~V" in header_sample or "~Version" in header_sample:
            return "application/vnd.las" # Custom mime for LAS

        # 2. Extension Fallback (for plain text formats like CSV, HTML, XML)
        mime, _ = mimetypes.guess_type(filename)
        
        # Override mimetypes defaults for some common text formats just in case
        _, ext = os.path.splitext(filename.lower())
        if ext == '.csv':
            return "text/csv"
        if ext in ['.xml']:
            return "application/xml"
        if ext in ['.htm', '.html']:
            return "text/html"

        return mime or "application/octet-stream"

    def parse_file(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        """
        Detects the format, finds the registered adapter, and parses the file,
        standardizing errors and warnings.
        """
        mime_type = self.detect_format(file_bytes, filename)
        
        if mime_type not in self._adapters:
            raise ParserError(f"No parser registered for detected format: {mime_type}")
            
        adapter = self._adapters[mime_type]
        
        try:
            # We enforce deterministic parsing without executing code/instructions
            parsed_doc = adapter.parse(file_bytes, filename)
            
            def _sanitize_nulls(data: Any) -> Any:
                if isinstance(data, str):
                    return data.replace("\x00", "")
                if isinstance(data, dict):
                    return {k: _sanitize_nulls(v) for k, v in data.items()}
                if isinstance(data, list):
                    return [_sanitize_nulls(v) for v in data]
                return data

            if parsed_doc.complete_normalized_content:
                parsed_doc.complete_normalized_content = _sanitize_nulls(parsed_doc.complete_normalized_content)
            
            parsed_doc.table_metadata = _sanitize_nulls(parsed_doc.table_metadata)
            parsed_doc.warnings = _sanitize_nulls(parsed_doc.warnings)

            for unit in parsed_doc.source_units:
                if unit.content:
                    unit.content = _sanitize_nulls(unit.content)
                unit.metadata = _sanitize_nulls(unit.metadata)
                if getattr(unit, "citation_locator", None):
                    unit.citation_locator = _sanitize_nulls(unit.citation_locator)
                    
            return parsed_doc
        except Exception as e:
            # Standard error mapping
            raise ParserError(f"Failed to parse {filename} ({mime_type}): {str(e)}") from e

# Initialize the global registry instance
registry = ParserRegistry()

# Automatically register Intern 2 document adapters
from app.ingestion.documents import PDFParser, PPTXParser, DOCXParser

registry.register_adapter("application/pdf", PDFParser())
registry.register_adapter("application/vnd.openxmlformats-officedocument.presentationml.presentation", PPTXParser())
registry.register_adapter("application/vnd.ms-powerpoint", PPTXParser())
registry.register_adapter("application/vnd.openxmlformats-officedocument.wordprocessingml.document", DOCXParser())

# Register Intern 1's HTML and XML adapters centrally.
# html_xml.py defines TWO separate classes — HTMLParser and XMLParser.
# There is NO HTMLXMLParser class. Registration is done here (not in
# html_xml.py) to avoid circular imports and duplicate registration.
from app.ingestion.html_xml import HTMLParser, XMLParser

registry.register_adapter("text/html", HTMLParser())
registry.register_adapter("application/xml", XMLParser())
registry.register_adapter("text/xml", XMLParser())

# Register Intern 3's Tabular adapters centrally.
from app.config import settings
from app.ingestion import tabular as tabular_module

if all(
    hasattr(tabular_module, parser_name)
    for parser_name in ("CSVParser", "ExcelParser", "LASParser")
):
    csv_parser = tabular_module.CSVParser(max_rows=settings.MAX_TABLE_ROWS)
    excel_parser = tabular_module.ExcelParser(max_rows=settings.MAX_TABLE_ROWS)
    las_parser = tabular_module.LASParser(max_rows=settings.MAX_TABLE_ROWS)
elif hasattr(tabular_module, "TabularParser"):
    # Compatibility for the legacy combined parser while feature branches merge.
    csv_parser = tabular_module.TabularParser()
    excel_parser = tabular_module.TabularParser()
    las_parser = tabular_module.TabularParser()
else:
    raise ImportError("No CSV, Excel, or LAS parser implementation is available.")

registry.register_adapter("text/csv", csv_parser)
registry.register_adapter("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", excel_parser)
registry.register_adapter("application/vnd.ms-excel", excel_parser)
registry.register_adapter("application/vnd.las", las_parser)

