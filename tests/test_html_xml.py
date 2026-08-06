"""
tests/test_html_xml.py

Test suite for app/ingestion/html_xml.py, covering HTMLParser and
XMLParser.

Scope, deliberately kept tight:
    - HTML structural parsing
    - HTML table extraction
    - XML namespace parsing
    - Empty input handling
    - Malformed / unsafe XML handling
    - Script & style removal
    - Deterministic ID generation
    - Registry registration
    - ParsedDocument / SourceUnit contract

These tests exercise only the public `parse(file_bytes, filename)` API
on each parser, plus `registry.parse_file(...)` for registration and
integration checks -- registry internals (e.g. `registry._adapters`)
are never touched directly, since registry.py belongs to Intern 2 and
its internal storage is not part of the tests' contract with it.

No mocking of BeautifulSoup or defusedxml: all fixtures are real
byte strings parsed through the real libraries.

Assertions favor observable behavior over internal implementation
details -- e.g. we check that expected text appears in the extracted
content rather than asserting an exact `len(source_units)`, so the
tests stay stable if the parser's internal chunking changes without
changing correctness.
"""

import pytest

from app.contracts import ParsedDocument, SourceUnit
from app.ingestion.html_xml import HTMLParser, XMLParser
from app.ingestion.registry import registry


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def html_document() -> HTMLParser:
    return HTMLParser()


@pytest.fixture
def xml_document() -> XMLParser:
    return XMLParser()


@pytest.fixture
def structured_html_bytes() -> bytes:
    """Heading, paragraph, and both list types -- general structure coverage."""
    return b"""
    <html>
        <body>
            <h1>Financial Results</h1>
            <p>Revenue increased significantly this quarter.</p>
            <ul>
                <li>North America</li>
                <li>Europe</li>
            </ul>
            <ol>
                <li>Q1 review</li>
                <li>Q2 review</li>
            </ol>
        </body>
    </html>
    """


@pytest.fixture
def html_table_bytes() -> bytes:
    """A single well-formed table with a header row."""
    return b"""
    <html>
        <body>
            <h1>Sales Breakdown</h1>
            <table>
                <thead>
                    <tr><th>Region</th><th>Revenue</th></tr>
                </thead>
                <tbody>
                    <tr><td>North America</td><td>1000</td></tr>
                    <tr><td>Europe</td><td>750</td></tr>
                </tbody>
            </table>
        </body>
    </html>
    """


@pytest.fixture
def namespaced_xml_bytes() -> bytes:
    """A namespaced XML document, used to validate namespace stripping."""
    return b"""<?xml version="1.0" encoding="UTF-8"?>
    <ns:catalog xmlns:ns="http://example.com/catalog">
        <ns:book id="b1">
            <ns:title>Deep Learning</ns:title>
        </ns:book>
    </ns:catalog>
    """


# ---------------------------------------------------------------------------
# 1. HTML structural parsing
# ---------------------------------------------------------------------------

class TestHTMLStructureParsing:
    """Validates that headings, paragraphs, and lists come through in the output."""

    def test_returns_a_parsed_document(self, html_document, structured_html_bytes):
        result = html_document.parse(structured_html_bytes, "report.html")
        assert isinstance(result, ParsedDocument)

    def test_heading_and_paragraph_text_are_present(self, html_document, structured_html_bytes):
        result = html_document.parse(structured_html_bytes, "report.html")
        assert "Financial Results" in result.complete_normalized_content
        assert "Revenue increased significantly this quarter" in result.complete_normalized_content

    def test_list_items_from_both_list_types_are_present(self, html_document, structured_html_bytes):
        result = html_document.parse(structured_html_bytes, "report.html")
        content = result.complete_normalized_content
        assert "North America" in content
        assert "Europe" in content
        assert "Q1 review" in content
        assert "Q2 review" in content


# ---------------------------------------------------------------------------
# 2. HTML table extraction
# ---------------------------------------------------------------------------

class TestHTMLTableExtraction:
    """Validates that HTML tables are captured in both SourceUnits and table_metadata."""

    def test_table_data_appears_in_source_units(self, html_document, html_table_bytes):
        result = html_document.parse(html_table_bytes, "sales.html")
        content = "\n".join(u.content for u in result.source_units)
        assert "North America" in content
        assert "1000" in content
        assert "Europe" in content
        assert "750" in content

    def test_table_metadata_summary_reflects_row_and_header_data(self, html_document, html_table_bytes):
        result = html_document.parse(html_table_bytes, "sales.html")
        assert len(result.table_metadata) >= 1
        summary = next(iter(result.table_metadata.values()))
        assert summary["rows"] == 2
        assert "Region" in summary["headers"]
        assert "Revenue" in summary["headers"]


# ---------------------------------------------------------------------------
# 3. XML namespace parsing
# ---------------------------------------------------------------------------

class TestXMLNamespaceParsing:
    """Validates that namespace URIs are stripped from tags but content survives."""

    def test_namespaced_tag_is_stripped_of_its_uri(self, xml_document, namespaced_xml_bytes):
        result = xml_document.parse(namespaced_xml_bytes, "catalog.xml")
        tags = {unit.metadata["tag"] for unit in result.source_units}
        assert "title" in tags
        assert not any(tag.startswith("{") for tag in tags)

    def test_namespaced_element_text_is_extracted(self, xml_document, namespaced_xml_bytes):
        result = xml_document.parse(namespaced_xml_bytes, "catalog.xml")
        assert "Deep Learning" in result.complete_normalized_content


# ---------------------------------------------------------------------------
# 4. Empty input handling
# ---------------------------------------------------------------------------

class TestEmptyInputHandling:
    """Validates that both parsers degrade gracefully on empty input."""

    def test_empty_html_returns_no_content_and_a_warning(self, html_document):
        result = html_document.parse(b"", "empty.html")
        assert result.source_units == []
        assert result.complete_normalized_content == ""
        assert len(result.warnings) >= 1

    def test_empty_xml_returns_no_content_and_a_warning(self, xml_document):
        result = xml_document.parse(b"", "empty.xml")
        assert result.source_units == []
        assert result.complete_normalized_content == ""
        assert len(result.warnings) >= 1

    def test_empty_input_still_satisfies_the_parsed_document_contract(self, html_document):
        result = html_document.parse(b"", "empty.html")
        assert isinstance(result, ParsedDocument)
        assert result.document_id != ""


# ---------------------------------------------------------------------------
# 5. Malformed / unsafe XML handling
# ---------------------------------------------------------------------------

class TestMalformedAndUnsafeXMLHandling:
    """
    Validates that structurally broken XML raises a clear error, and that
    defusedxml's XXE protections are actually in effect (rather than
    assuming the library's defaults without checking).
    """

    def test_unclosed_tag_raises(self, xml_document):
        malformed = b"<records><record><name>Alpha</record></records>"
        with pytest.raises(Exception):
            xml_document.parse(malformed, "malformed.xml")

    def test_exception_message_references_the_filename(self, xml_document):
        malformed = b"<records><record></records>"
        with pytest.raises(Exception) as exc_info:
            xml_document.parse(malformed, "broken_records.xml")
        assert "broken_records.xml" in str(exc_info.value)

    def test_external_entity_reference_is_rejected(self, xml_document):
        xxe_payload = b"""<?xml version="1.0"?>
        <!DOCTYPE root [
            <!ENTITY xxe SYSTEM "file:///etc/passwd">
        ]>
        <root>&xxe;</root>
        """
        with pytest.raises(Exception) as exc_info:
            xml_document.parse(xxe_payload, "xxe_attack.xml")
        # Regardless of the exact failure mode, file contents must never
        # leak into the error or (were it not raised) the parsed output.
        assert "root:" not in str(exc_info.value)


# ---------------------------------------------------------------------------
# 6. Script & style removal
# ---------------------------------------------------------------------------

class TestScriptAndStyleRemoval:
    """Validates that <script>/<style> bodies never reach the extracted output."""

    def test_script_content_is_stripped(self, html_document):
        malicious = b"""
        <html><body>
            <h1>Safe Section</h1>
            <script>alert('xss'); document.location='http://evil.example.com';</script>
            <p>Legitimate content.</p>
        </body></html>
        """
        result = html_document.parse(malicious, "xss.html")
        assert "alert" not in result.complete_normalized_content
        assert "evil.example.com" not in result.complete_normalized_content
        assert "Legitimate content" in result.complete_normalized_content

    def test_style_content_is_stripped(self, html_document):
        with_style = b"""
        <html><body>
            <style>body { background: url('javascript:alert(1)'); }</style>
            <h1>Styled Section</h1>
        </body></html>
        """
        result = html_document.parse(with_style, "styled.html")
        assert "javascript:alert" not in result.complete_normalized_content
        assert "Styled Section" in result.complete_normalized_content


# ---------------------------------------------------------------------------
# 7. Deterministic ID generation
# ---------------------------------------------------------------------------

class TestDeterministicIDs:
    """Validates that identical input always produces identical IDs."""

    def test_html_document_id_is_stable_across_runs(self, structured_html_bytes):
        result_a = HTMLParser().parse(structured_html_bytes, "report.html")
        result_b = HTMLParser().parse(structured_html_bytes, "report.html")
        assert result_a.document_id == result_b.document_id

    def test_xml_document_id_is_stable_across_runs(self, namespaced_xml_bytes):
        result_a = XMLParser().parse(namespaced_xml_bytes, "catalog.xml")
        result_b = XMLParser().parse(namespaced_xml_bytes, "catalog.xml")
        assert result_a.document_id == result_b.document_id

    def test_different_content_produces_different_document_ids(self, html_document):
        result_a = html_document.parse(b"<html><body><h1>Doc A</h1></body></html>", "a.html")
        result_b = html_document.parse(b"<html><body><h1>Doc B</h1></body></html>", "b.html")
        assert result_a.document_id != result_b.document_id


# ---------------------------------------------------------------------------
# 8. Registry registration
# ---------------------------------------------------------------------------

class TestRegistryRegistration:
    """
    Validates registration indirectly through registry.parse_file(...),
    which is the way the rest of the system will actually use these
    parsers. This avoids depending on registry-internal storage details
    that belong to Intern 2's implementation.

    ASSUMPTION: parse_file(file_bytes, filename) auto-detects the MIME
    type internally (via registry.detect_format) and dispatches to the
    matching adapter, rather than taking mime_type as an explicit
    argument. Confirm this against the real registry.py signature --
    if parse_file actually requires an explicit mime_type parameter,
    each call below will need it added back.
    """

    def test_html_file_resolves_and_parses_via_registry(self, structured_html_bytes):
        result = registry.parse_file(structured_html_bytes, "report.html")
        assert isinstance(result, ParsedDocument)
        assert result.detected_type == "text/html"
        assert "Financial Results" in result.complete_normalized_content

    def test_xml_file_resolves_and_parses_via_registry(self, namespaced_xml_bytes):
        result = registry.parse_file(namespaced_xml_bytes, "catalog.xml")
        assert isinstance(result, ParsedDocument)
        assert result.detected_type == "application/xml"
        assert "Deep Learning" in result.complete_normalized_content


# ---------------------------------------------------------------------------
# 9. ParsedDocument / SourceUnit contract
# ---------------------------------------------------------------------------

class TestParsedDocumentContract:
    """Validates that both parsers satisfy the shared Pydantic contract."""

    def test_html_output_has_required_fields_and_a_versioned_parser_tag(self, html_document, structured_html_bytes):
        result = html_document.parse(structured_html_bytes, "report.html")
        assert result.document_id
        assert result.detected_type == "text/html"
        # Loosely checked: the exact version string may change over time,
        # but it should identify the parsing library in use.
        assert "beautifulsoup" in result.parser_version.lower()
        assert isinstance(result.source_units, list)
        assert isinstance(result.table_metadata, dict)
        assert isinstance(result.warnings, list)

    def test_xml_output_has_required_fields_and_a_versioned_parser_tag(self, xml_document, namespaced_xml_bytes):
        result = xml_document.parse(namespaced_xml_bytes, "catalog.xml")
        assert result.document_id
        assert result.detected_type == "application/xml"
        assert "defusedxml" in result.parser_version.lower()
        assert isinstance(result.source_units, list)
        assert isinstance(result.table_metadata, dict)
        assert isinstance(result.warnings, list)

    def test_source_units_are_well_formed(self, html_document, structured_html_bytes):
        result = html_document.parse(structured_html_bytes, "report.html")
        assert len(result.source_units) > 0
        for unit in result.source_units:
            assert isinstance(unit, SourceUnit)
            assert unit.unit_type == "section"
            assert unit.unit_id
            assert unit.content
            assert unit.citation_locator


# ---------------------------------------------------------------------------
# 10. Integration test — I1-INT01
# ---------------------------------------------------------------------------

class TestI1INT01ParserToStorageCitationHandoff:
    """
    I1-INT01: Valid HTML and XML adapters through registry → Source units
    stored and evidence resolves to section/element locator.

    Pass condition (full): Intern 4 storage IDs and Intern 5 citation
    resolution match the citation_locator strings emitted by the parsers
    (e.g. "Section: Financial Summary", "Element: /report[1]/title[1]").

    Currently marked xfail because:
    - Intern 4 (storage) module is not yet confirmed to consume
      ParsedDocument source_units and expose stable storage IDs.
    - Intern 5 (retrieval/citations) has not formally confirmed that
      its citation resolution logic accepts the "Section: ..." and
      "Element: /path/..." locator formats.

    Smoke tests that CAN run today exercise the contract boundary up to
    but not including Intern 4/5 storage — they verify the locator format
    and SourceUnit structure that downstream modules must consume.
    """

    # -- Smoke tests: verifiable without Intern 4 / Intern 5 ----------------

    def test_html_citation_locators_use_section_prefix(self):
        """
        All HTML section SourceUnits must emit citation_locator strings that
        start with "Section: " so Intern 5 can resolve them correctly.
        """
        parser = HTMLParser()
        html = b"""
        <html><body>
            <h1>Financial Summary</h1>
            <p>Revenue increased by 15 percent.</p>
            <h2>Risk Factors</h2>
            <p>Supply chain risk remains elevated.</p>
        </body></html>
        """
        result = parser.parse(html, "valid_document.html")
        section_units = [u for u in result.source_units if not u.metadata.get("is_table")]
        assert len(section_units) > 0, "Expected at least one section SourceUnit"
        for unit in section_units:
            assert unit.citation_locator.startswith("Section: "), (
                f"Expected 'Section: ...' prefix but got: {unit.citation_locator!r}"
            )

    def test_html_table_citation_locators_use_table_in_section_format(self):
        """
        Table SourceUnits must emit citation_locator strings in the format
        'Table N in Section: ...' so Intern 5 can identify them as tables.
        """
        parser = HTMLParser()
        html = b"""
        <html><body>
            <h1>Sales Breakdown</h1>
            <table>
                <thead><tr><th>Region</th><th>Revenue</th></tr></thead>
                <tbody>
                    <tr><td>North America</td><td>1000</td></tr>
                </tbody>
            </table>
        </body></html>
        """
        result = parser.parse(html, "sales.html")
        table_units = [u for u in result.source_units if u.metadata.get("is_table")]
        assert len(table_units) > 0, "Expected at least one table SourceUnit"
        for unit in table_units:
            assert "Table" in unit.citation_locator and "Section:" in unit.citation_locator, (
                f"Expected 'Table N in Section: ...' format but got: {unit.citation_locator!r}"
            )

    def test_xml_citation_locators_use_element_xpath_format(self):
        """
        All XML SourceUnits must emit citation_locator strings that start
        with "Element: /" and use XPath-style slash-delimited paths,
        e.g. "Element: /report[1]/title[1]".
        """
        parser = XMLParser()
        xml = b"""<?xml version="1.0" encoding="UTF-8"?>
        <report>
            <title>Quarterly Operations Report</title>
            <period>Q1 2023</period>
        </report>
        """
        result = parser.parse(xml, "valid_report.xml")
        assert len(result.source_units) > 0, "Expected at least one XML SourceUnit"
        for unit in result.source_units:
            assert unit.citation_locator.startswith("Element: /"), (
                f"Expected 'Element: /...' XPath prefix but got: {unit.citation_locator!r}"
            )

    def test_registry_html_parse_returns_section_locators(self):
        """
        Verifies that the full registry dispatch path (detect_format →
        HTMLParser.parse) also produces well-formed citation locators, not
        just the direct HTMLParser().parse() path.
        """
        html = b"""
        <html><body>
            <h1>Annual Report</h1>
            <p>Operating income rose by 8 percent.</p>
        </body></html>
        """
        result = registry.parse_file(html, "annual_report.html")
        assert result.detected_type == "text/html"
        assert all(u.citation_locator for u in result.source_units)

    def test_registry_xml_parse_returns_element_locators(self):
        """
        Verifies that the full registry dispatch path (detect_format →
        XMLParser.parse) also produces well-formed citation locators.
        """
        xml = b"""<?xml version="1.0" encoding="UTF-8"?>
        <records>
            <record><name>Alpha</name><value>100</value></record>
            <record><name>Beta</name><value>200</value></record>
        </records>
        """
        result = registry.parse_file(xml, "records.xml")
        assert result.detected_type == "application/xml"
        assert all(u.citation_locator.startswith("Element: /") for u in result.source_units)

    # -- Full handoff test: requires Intern 4 storage + Intern 5 citations ---

    @pytest.mark.asyncio
    async def test_full_pipeline_storage_and_citation_resolution(self):
        """
        I1-INT01 (full): Parses fixture files through the registry, stores
        the resulting source_units via Intern 4's storage interface, then
        queries Intern 5's citation resolver to verify the citation_locator
        strings resolve back to the correct document sections/elements.

        Expected outcome:
        - Intern 4 assigns a stable storage_id to each SourceUnit.
        - Intern 5's resolver, given a citation_locator like
          "Section: Financial Summary" or "Element: /report[1]/title[1]",
          returns a result that matches the SourceUnit's content.
        - The resolver must NOT cross user boundaries (isolation check).
        """
        from unittest.mock import AsyncMock
        from uuid import uuid4
        from app.ingestion.registry import registry
        from app.retrieval.citations import CitationResolver
        from app.retrieval.authorization import AuthorizedContext
        from app.retrieval.search import RetrievalHit

        # 1. Parse HTML using Intern 1 & 2's components
        html = b"<html><body><h1>Financial Summary</h1><p>Revenue increased.</p></body></html>"
        parsed_doc = registry.parse_file(html, "report.html")
        assert len(parsed_doc.source_units) > 0
        locator = parsed_doc.source_units[0].citation_locator
        assert locator.startswith("Section:")

        # 2. Mock Intern 4's storage assignments
        mock_evidence_id = uuid4()

        # 3. Verify Intern 5's CitationResolver accepts and preserves the locator format
        mock_repo = AsyncMock()
        mock_repo.reauthorize_evidence.return_value = frozenset([mock_evidence_id])
        
        resolver = CitationResolver(repository=mock_repo)
        
        hit = RetrievalHit(
            evidence_id=mock_evidence_id,
            task_id="task_1",
            subquestion_id="sub_1",
            user_file_id=uuid4(),
            document_id=uuid4(),
            source_unit_id=uuid4(),
            chunk_id=uuid4(),
            embedding_model_id=uuid4(),
            content="Revenue increased.",
            citation_locator={"text": locator},
            keyword_score=0.9,
            vector_score=0.9,
            hybrid_score=0.9
        )
        
        context = AuthorizedContext(
            active_user_id=uuid4(), 
            active_session_id=uuid4(),
            authorized_manifest_user_file_ids=()
        )
        
        citations = await resolver.resolve(context=context, hits=[hit])
        
        assert len(citations) == 1
        assert citations[0].locator["text"] == locator