import hashlib
from typing import List, Dict, Any
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from app.contracts import ParsedDocument, SourceUnit

class HTMLXMLParser:
    """
    Safe, deterministic parser for HTML and XML files.
    """
    def __init__(self):
        self.parser_version = "html-xml-parser-1.0"

    def _generate_deterministic_id(self, prefix: str, content: str) -> str:
        content_hash = hashlib.sha256(content.encode('utf-8')).hexdigest()
        return f"{prefix}_{content_hash[:16]}"

    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        source_units: List[SourceUnit] = []
        warnings: List[str] = []
        content_str = file_bytes.decode('utf-8', errors='ignore')
        
        is_xml = filename.lower().endswith('.xml') or (content_str.strip().startswith('<?xml') or content_str.strip().startswith('<')) and not content_str.strip().startswith('<!DOCTYPE html') and not content_str.strip().startswith('<html')

        if is_xml:
            try:
                # Parse XML safely without external entities
                root = ET.fromstring(file_bytes)
                text_parts = []
                for elem in root.iter():
                    if elem.text and elem.text.strip():
                        text_parts.append(f"{elem.tag}: {elem.text.strip()}")
                normalized = "\n".join(text_parts)
                unit_id = self._generate_deterministic_id("unit_xml", normalized)
                unit = SourceUnit(
                    unit_id=unit_id,
                    unit_type="section",
                    content=normalized,
                    metadata={"tag": root.tag},
                    citation_locator="XML Root"
                )
                source_units.append(unit)
            except Exception as e:
                warnings.append(f"XML parse failed: {str(e)}")
                normalized = content_str
                unit_id = self._generate_deterministic_id("unit_xml_fallback", normalized)
                source_units.append(SourceUnit(
                    unit_id=unit_id,
                    unit_type="section",
                    content=normalized,
                    metadata={},
                    citation_locator="Raw XML"
                ))
        else:
            # HTML Parser
            class MyHTMLParser(HTMLParser):
                def __init__(self):
                    super().__init__()
                    self.text_parts = []
                def handle_data(self, data):
                    if data.strip():
                        self.text_parts.append(data.strip())
            try:
                parser = MyHTMLParser()
                parser.feed(content_str)
                normalized = "\n".join(parser.text_parts)
                unit_id = self._generate_deterministic_id("unit_html", normalized)
                unit = SourceUnit(
                    unit_id=unit_id,
                    unit_type="section",
                    content=normalized,
                    metadata={},
                    citation_locator="HTML Document"
                )
                source_units.append(unit)
            except Exception as e:
                warnings.append(f"HTML parse failed: {str(e)}")
                normalized = content_str
                unit_id = self._generate_deterministic_id("unit_html_fallback", normalized)
                source_units.append(SourceUnit(
                    unit_id=unit_id,
                    unit_type="section",
                    content=normalized,
                    metadata={},
                    citation_locator="Raw HTML"
                ))
                
        doc_id = self._generate_deterministic_id("doc_html_xml", normalized)
        return ParsedDocument(
            document_id=doc_id,
            detected_type="text/html" if not is_xml else "application/xml",
            parser_version=self.parser_version,
            complete_normalized_content=normalized,
            source_units=source_units,
            table_metadata={},
            warnings=warnings
        )
