import os
from typing import Protocol, Dict, Optional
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
            return adapter.parse(file_bytes, filename)
        except Exception as e:
            # Standard error mapping
            raise ParserError(f"Failed to parse {filename} ({mime_type}): {str(e)}") from e

# Initialize the global registry instance
registry = ParserRegistry()

# Automatically register Intern 2 document adapters
from app.ingestion.documents import PDFParser, PPTXParser, DOCXParser
from app.ingestion.html_xml import HTMLXMLParser
from app.ingestion.tabular import TabularParser

registry.register_adapter("application/pdf", PDFParser())
registry.register_adapter("application/vnd.openxmlformats-officedocument.presentationml.presentation", PPTXParser())
registry.register_adapter("application/vnd.ms-powerpoint", PPTXParser())
registry.register_adapter("application/vnd.openxmlformats-officedocument.wordprocessingml.document", DOCXParser())

# HTML & XML
html_xml_parser = HTMLXMLParser()
registry.register_adapter("text/html", html_xml_parser)
registry.register_adapter("application/xml", html_xml_parser)

# Tabular (CSV, Excel, LAS)
tabular_parser = TabularParser()
registry.register_adapter("text/csv", tabular_parser)
registry.register_adapter("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", tabular_parser)
registry.register_adapter("application/vnd.ms-excel", tabular_parser)
registry.register_adapter("application/vnd.las", tabular_parser)

