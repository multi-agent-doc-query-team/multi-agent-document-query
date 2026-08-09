import hashlib
import re
from typing import List, Dict, Any, Optional

from bs4 import BeautifulSoup, Tag
from defusedxml import ElementTree as DefusedET

from app.contracts import ParsedDocument, SourceUnit

# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def _normalize_whitespace(text: str) -> str:
    """Collapses repeated whitespace/newlines into single spaces and trims."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def _generate_deterministic_id(prefix: str, content: str) -> str:
    """
    Generates a stable, SHA-256-based ID from a prefix and content string.
    Identical inputs always produce identical IDs across runs and processes.
    Extracted here so both HTMLParser and XMLParser share the same implementation.
    """
    content_hash = hashlib.sha256(content.encode('utf-8')).hexdigest()
    return f"{prefix}_{content_hash[:16]}"


class HTMLParser:
    """
    Parser for HTML files using BeautifulSoup (lxml backend).
    Extracts headings, paragraphs, lists, links, and tables into normalized
    SourceUnits. Scripts and styles are stripped and never executed.
    """

    def __init__(self):
        self.parser_version = "beautifulsoup4-lxml-1.0"

    def _extract_table(self, table_tag: Tag, table_idx: int, section_title: str) -> Dict[str, Any]:
        """
        Extracts rows/columns/headers from a <table> tag.
        Returns a dict with 'text_repr' and 'summary' keys.
        """
        headers: List[str] = []
        header_row = table_tag.find("thead")
        if header_row:
            header_cells = header_row.find_all(["th", "td"])
            headers = [_normalize_whitespace(cell.get_text(" ")) for cell in header_cells]
        else:
            first_row = table_tag.find("tr")
            if first_row and first_row.find("th"):
                headers = [_normalize_whitespace(cell.get_text(" ")) for cell in first_row.find_all(["th", "td"])]

        rows_data: List[List[str]] = []
        body = table_tag.find("tbody") or table_tag
        for row in body.find_all("tr"):
            cells = row.find_all(["td", "th"])
            if not cells:
                continue
            row_values = [_normalize_whitespace(cell.get_text(" ")) for cell in cells]
            if headers and row_values == headers:
                # Skip the header row if it was picked up again from tbody-less tables
                continue
            rows_data.append(row_values)

        csv_lines = []
        if headers:
            csv_lines.append(",".join(headers))
        for row_values in rows_data:
            csv_lines.append(",".join(row_values))
        text_repr = f"--- Table {table_idx + 1} in Section - {section_title} ---\n" + "\n".join(csv_lines)

        summary = {
            "section": section_title,
            "rows": len(rows_data),
            "columns": len(headers) if headers else (len(rows_data[0]) if rows_data else 0),
            "headers": headers,
        }

        return {"text_repr": text_repr, "summary": summary}

    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        source_units: List[SourceUnit] = []
        warnings: List[str] = []
        full_text_blocks: List[str] = []
        table_metadata: Dict[str, Any] = {}

        MAX_HTML_SIZE = 20 * 1024 * 1024  # 20 MB

        if len(file_bytes) > MAX_HTML_SIZE:
            raise Exception(f"{filename} exceeds maximum supported HTML size.")

        if not file_bytes or not file_bytes.strip():
            warnings.append(f"{filename} is empty or contains no content.")
            doc_id = _generate_deterministic_id("doc_html", filename)
            return ParsedDocument(
                document_id=doc_id,
                detected_type="text/html",
                parser_version=self.parser_version,
                complete_normalized_content="",
                source_units=source_units,
                table_metadata=table_metadata,
                warnings=warnings
            )

        try:
            html = file_bytes.decode("utf-8", errors="replace")

            try:
                soup = BeautifulSoup(html, "lxml")
            except Exception as e:
                warnings.append(f"lxml parsing encountered issues, falling back to html.parser: {str(e)}")
                soup = BeautifulSoup(html, "html.parser")

            # Never execute scripts; strip script/style entirely.
            for unwanted in soup(["script", "style"]):
                unwanted.decompose()

            body = soup.body or soup

            current_section_title = "Document Start"
            current_section_content: List[str] = []
            table_idx = 0
            heading_tags = {"h1", "h2", "h3", "h4", "h5", "h6"}

            def finalize_section():
                nonlocal current_section_content
                content_str = "\n".join([c for c in current_section_content if c]).strip()
                if content_str:
                    unit_id = _generate_deterministic_id(
                        "unit_html_sec", f"{current_section_title}_{content_str}"
                    )
                    citation = f"Section: {current_section_title}"
                    unit = SourceUnit(
                        unit_id=unit_id,
                        unit_type="section",
                        content=content_str,
                        metadata={"heading": current_section_title},
                        citation_locator=citation
                    )
                    source_units.append(unit)
                    full_text_blocks.append(content_str)
                current_section_content = []

            top_level_elements = list(body.find_all(
                heading_tags | {"p", "ul", "ol", "table", "a"}, recursive=True
            )) if body else []

            if not top_level_elements:
                warnings.append(f"{filename} contains no recognizable content elements (headings, paragraphs, lists, tables).")

            # Avoid double-processing nested tags (e.g. <a> or <li> inside a <p>)
            processed_ids = set()

            def already_inside_processed(tag: Tag) -> bool:
                parent = tag.parent
                while parent is not None:
                    if id(parent) in processed_ids:
                        return True
                    parent = parent.parent
                return False

            for element in top_level_elements:
                if already_inside_processed(element):
                    continue

                tag_name = element.name.lower()

                if tag_name in heading_tags:
                    finalize_section()
                    heading_text = _normalize_whitespace(element.get_text(" ")) or "Untitled Heading"
                    current_section_title = heading_text
                    current_section_content.append(heading_text)
                    processed_ids.add(id(element))

                elif tag_name == "p":
                    text = _normalize_whitespace(element.get_text(" "))
                    if text:
                        current_section_content.append(text)
                    processed_ids.add(id(element))

                elif tag_name in ("ul", "ol"):
                    list_items = element.find_all("li", recursive=False)
                    prefix_type = "ordered" if tag_name == "ol" else "unordered"
                    list_lines = []
                    for i, li in enumerate(list_items):
                        li_text = _normalize_whitespace(li.get_text(" "))
                        if not li_text:
                            continue
                        if prefix_type == "ordered":
                            list_lines.append(f"{i + 1}. {li_text}")
                        else:
                            list_lines.append(f"- {li_text}")
                    if list_lines:
                        current_section_content.append("\n".join(list_lines))
                    else:
                        warnings.append(
                            f"List found in section '{current_section_title}' contained no extractable items."
                        )
                    processed_ids.add(id(element))

                elif tag_name == "a":
                    link_text = _normalize_whitespace(element.get_text(" "))
                    href = element.get("href", "")
                    if link_text or href:
                        current_section_content.append(f"[Link: {link_text}]({href})")
                    processed_ids.add(id(element))

                elif tag_name == "table":
                    finalize_section()
                    try:
                        extracted = self._extract_table(element, table_idx, current_section_title)
                    except Exception as e:
                        warnings.append(
                            f"Table extraction failed for table {table_idx + 1} in section "
                            f"'{current_section_title}': {str(e)}"
                        )
                        table_idx += 1
                        processed_ids.add(id(element))
                        continue

                    table_text = extracted["text_repr"]
                    table_unit_id = _generate_deterministic_id("unit_html_tab", table_text)
                    table_citation = f"Table {table_idx + 1} in Section: {current_section_title}"

                    # unit_type is intentionally "section" because the SourceUnit
                    # contract (contracts.py) does not include a "table" literal.
                    # Tables are distinguished by the is_table=True metadata flag
                    # and by the structured citation_locator format
                    # ("Table N in Section: ..."), which Intern 5 uses for citation
                    # resolution.
                    unit = SourceUnit(
                        unit_id=table_unit_id,
                        unit_type="section",
                        content=table_text,
                        metadata={
                            "section": current_section_title,
                            "table_index": table_idx + 1,
                            "is_table": True
                        },
                        citation_locator=table_citation
                    )
                    source_units.append(unit)
                    full_text_blocks.append(table_text)

                    table_id = f"table_h_{table_idx}"
                    table_metadata[table_id] = extracted["summary"]
                    table_idx += 1
                    processed_ids.add(id(element))

            finalize_section()

            if not source_units:
                warnings.append(f"{filename} produced no extractable content after parsing.")

        except Exception as e:
            raise Exception(f"BeautifulSoup failed to parse {filename}: {str(e)}") from e

        complete_content = "\n\n".join(full_text_blocks)
        doc_id = _generate_deterministic_id("doc_html", complete_content or filename)

        return ParsedDocument(
            document_id=doc_id,
            detected_type="text/html",
            parser_version=self.parser_version,
            complete_normalized_content=complete_content,
            source_units=source_units,
            table_metadata=table_metadata,
            warnings=warnings
        )



class XMLParser:
    """
    Parser for XML files using defusedxml.ElementTree.
    Guards against XXE, entity expansion, and other unsafe XML parsing
    behaviors while supporting namespaces, nested elements, and repeated
    records.
    """

    def __init__(self):
        self.parser_version = "defusedxml-etree-1.0"
        self._witsml_expansions = {
            "inclMx": "maximum inclination",
            "inclMn": "minimum inclination",
            "inclStart": "starting inclination",
            "inclStop": "stopping inclination",
            "wobMx": "maximum weight on bit",
            "wobAv": "average weight on bit",
            "ropAv": "average rate of penetration",
            "rpmMx": "maximum RPM",
            "rpmAv": "average RPM",
            "cTimCirc": "circulation time",
            "flowratePump": "pump flow rate",
            "wtMud": "mud weight",
            "tqOnBotMx": "maximum torque on bottom",
            "tqOnBotAv": "average torque on bottom",
            "dTimStartDrilling": "drilling start time",
            "dTimStopDrilling": "drilling stop time",
            "nameWellbore": "well bore name",
            "nameWell": "well name",
        }

    def _strip_namespace(self, tag: str) -> str:
        """Strips the '{namespace}' prefix from an ElementTree tag name."""
        if tag.startswith("{"):
            return tag.split("}", 1)[1]
        return tag

    def _build_path(self, ancestor_names: List[str], tag: str, index: Optional[int] = None) -> str:
        """Builds a slash-delimited element path for citation locators."""
        parts = ancestor_names + [tag if index is None else f"{tag}[{index}]"]
        return "/" + "/".join(parts)

    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        source_units: List[SourceUnit] = []
        warnings: List[str] = []
        full_text_blocks: List[str] = []
        table_metadata: Dict[str, Any] = {}

        MAX_XML_SIZE = 20 * 1024 * 1024  # 20 MB — matches the HTML size guard

        if len(file_bytes) > MAX_XML_SIZE:
            raise Exception(f"{filename} exceeds maximum supported XML size (20 MB).")

        if not file_bytes or not file_bytes.strip():
            warnings.append(f"{filename} is empty or contains no content.")
            doc_id = _generate_deterministic_id("doc_xml", filename)
            return ParsedDocument(
                document_id=doc_id,
                detected_type="application/xml",
                parser_version=self.parser_version,
                complete_normalized_content="",
                source_units=source_units,
                table_metadata=table_metadata,
                warnings=warnings
            )

        try:
            try:
                # defusedxml disallows DTDs, external entities, and entity
                # expansion bombs by default, preventing XXE attacks.
                root = DefusedET.fromstring(file_bytes)
            except DefusedET.EntitiesForbidden as e:
                raise Exception(f"XML entity expansion is not permitted in {filename}: {str(e)}") from e
            except DefusedET.ParseError as e:
                raise Exception(f"Malformed XML in {filename}: {str(e)}") from e

            # Track sibling occurrence counts per parent path to disambiguate
            # repeated records (e.g. multiple <record> elements).
            sibling_counters: Dict[str, int] = {}

            def walk(element, ancestor_names: List[str], depth: int):
                MAX_XML_DEPTH = 100

                if depth > MAX_XML_DEPTH:
                    warnings.append(
                        f"Maximum XML depth exceeded at {'/'.join(ancestor_names)}"
                    )
                    return

                tag_name = self._strip_namespace(element.tag)
                parent_key = "/".join(ancestor_names)
                counter_key = f"{parent_key}::{tag_name}"
                sibling_counters[counter_key] = sibling_counters.get(counter_key, 0) + 1
                occurrence = sibling_counters[counter_key]

                element_path = self._build_path(ancestor_names, tag_name, occurrence)

                own_text = _normalize_whitespace(element.text or "")
                attributes = dict(element.attrib) if element.attrib else {}

                children = list(element)

                if own_text:
                    expanded = self._witsml_expansions.get(tag_name, "")
                    tag_desc = f"{tag_name} ({expanded})" if expanded else tag_name
                    unit_content_parts = [f"{tag_desc}: {own_text}"]
                    if attributes:
                        attr_str = ", ".join(f"{k}={v}" for k, v in attributes.items())
                        unit_content_parts.append(f"(attributes: {attr_str})")
                    unit_content = " ".join(unit_content_parts)

                    unit_id = _generate_deterministic_id(
                        "unit_xml_el", f"{element_path}_{unit_content}"
                    )
                    citation = f"Element: {element_path}"

                    unit = SourceUnit(
                        unit_id=unit_id,
                        unit_type="section",
                        content=unit_content,
                        metadata={
                            "tag": tag_name,
                            "attributes": attributes,
                            "depth": depth,
                            "path": element_path
                        },
                        citation_locator=citation
                    )
                    source_units.append(unit)
                    full_text_blocks.append(unit_content)
                elif not children and not attributes:
                    pass

                new_ancestors = ancestor_names + [f"{tag_name}[{occurrence}]"]
                for child in children:
                    walk(child, new_ancestors, depth + 1)

            walk(root, [], 0)

            if not source_units:
                warnings.append(f"{filename} produced no extractable content after parsing.")

        except Exception as e:
            if "failed to parse" in str(e).lower() or "not permitted" in str(e).lower() or "Malformed" in str(e) or "exceeds maximum" in str(e).lower():
                raise
            raise Exception(f"defusedxml failed to parse {filename}: {str(e)}") from e

        complete_content = "\n\n".join(full_text_blocks)
        doc_id = _generate_deterministic_id("doc_xml", complete_content or filename)

        return ParsedDocument(
            document_id=doc_id,
            detected_type="application/xml",
            parser_version=self.parser_version,
            complete_normalized_content=complete_content,
            source_units=source_units,
            table_metadata=table_metadata,
            warnings=warnings
        )
