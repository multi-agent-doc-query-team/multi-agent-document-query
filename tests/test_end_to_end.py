"""
tests/test_end_to_end.py

End-to-end test suite spanning the full multi-agent document query pipeline.

## Ownership & scope

Each intern is responsible for placing their E2E test stub here and upgrading
it from xfail to a passing test as their upstream / downstream dependencies
become available.

## Current stubs

| Test ID   | Owner    | Status   | Blocker                                      |
|-----------|----------|----------|----------------------------------------------|
| I1-E2E01  | Intern 1 | xfail    | Requires full pipeline (Intern 4 storage,    |
|           |          |          | Intern 5 retrieval, Intern 6 LangGraph,      |
|           |          |          | Intern 7 synthesis, Intern 8 validation)     |

## Running these tests

    .venv\\Scripts\\pytest tests/test_end_to_end.py -v

xfail tests will show as XFAIL (expected failure) — this is correct and
expected until the pipeline is fully assembled.
"""

from pathlib import Path

import pytest

from app.contracts import ParsedDocument, SourceUnit
from app.ingestion.html_xml import HTMLParser, XMLParser
from app.ingestion.registry import registry

# Resolve the fixtures directory relative to this file so tests work
# regardless of the working directory pytest is invoked from.
_FIXTURES = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# I1-E2E01 — HTML + XML upload → synthesis answer with citations
# ---------------------------------------------------------------------------

class TestI1E2E01HTMLXMLEndToEnd:
    """
    I1-E2E01: User A uploads an HTML document and an XML report, then asks
    a synthesis question. The verified answer must cite the correct HTML
    section and the correct XML element path.

    Full E2E pass condition:
      1. HTML file is uploaded via the file-upload flow → Intern 4 stores it.
      2. XML file is uploaded → Intern 4 stores it.
      3. User A asks: "What was the defect rate and what is the financial
         summary?" (a question whose answer spans both files).
      4. The LangGraph pipeline (Intern 6) runs Agents 1–5.
      5. FinalAnswer.citations contains references that match:
         - An HTML citation locator: "Section: Financial Summary"
         - An XML citation locator: "Element: /report[1]/section[1]/metric[3]"
           (or similar, depending on fixture content).
      6. FinalAnswer.decision == "PASS".
      7. No evidence from User B's files leaks into the answer.

    Currently xfail because:
    - Intern 4 (storage) interface is not yet confirmed to accept
      ParsedDocument and return stable storage IDs.
    - Intern 5 (retrieval) citation resolution is not yet confirmed to
      accept "Section: ..." / "Element: /..." locator formats.
    - Intern 6 (LangGraph) graph.invoke() requires a running Ollama
      instance or a confirmed deterministic-fallback path.
    - Intern 8 (validation) gate integration is not yet verified E2E.
    """

    # -- Smoke test: verifiable today without a running pipeline -------------

    def test_html_and_xml_parse_successfully_through_registry(self):
        """
        Pre-condition for I1-E2E01: both fixture files parse without errors
        through the registry and produce non-empty, contract-valid output.
        This confirms Intern 1's output is ready for downstream consumption.
        """
        html_bytes = (_FIXTURES / "valid_document.html").read_bytes()
        xml_bytes = (_FIXTURES / "valid_report.xml").read_bytes()

        html_result = registry.parse_file(html_bytes, "valid_document.html")
        xml_result = registry.parse_file(xml_bytes, "valid_report.xml")

        # Both parse results must satisfy the ParsedDocument contract
        assert isinstance(html_result, ParsedDocument)
        assert isinstance(xml_result, ParsedDocument)

        # Both must have content
        assert html_result.complete_normalized_content, (
            "HTML fixture produced empty normalized content"
        )
        assert xml_result.complete_normalized_content, (
            "XML fixture produced empty normalized content"
        )

        # Both must have at least one SourceUnit (required by downstream interns)
        assert len(html_result.source_units) > 0, (
            "HTML fixture produced no SourceUnits"
        )
        assert len(xml_result.source_units) > 0, (
            "XML fixture produced no SourceUnits"
        )

        # All SourceUnits must have non-empty citation_locators
        for unit in html_result.source_units:
            assert unit.citation_locator, (
                f"HTML SourceUnit {unit.unit_id} has an empty citation_locator"
            )
        for unit in xml_result.source_units:
            assert unit.citation_locator, (
                f"XML SourceUnit {unit.unit_id} has an empty citation_locator"
            )

    def test_html_fixture_contains_expected_content(self):
        """Verifies the HTML fixture exposes the expected content to downstream."""
        html_bytes = (_FIXTURES / "valid_document.html").read_bytes()
        result = registry.parse_file(html_bytes, "valid_document.html")
        assert "Financial Summary" in result.complete_normalized_content
        assert "Q1 2023" in result.complete_normalized_content

    def test_xml_fixture_contains_expected_content(self):
        """Verifies the XML fixture exposes the expected content to downstream."""
        xml_bytes = (_FIXTURES / "valid_report.xml").read_bytes()
        result = registry.parse_file(xml_bytes, "valid_report.xml")
        assert "12500" in result.complete_normalized_content  # units_produced
        assert "0.8" in result.complete_normalized_content    # defect_rate_pct

    def test_html_fixture_section_locator_matches_expected_format(self):
        """
        The HTML fixture's section locators must match the format that
        Intern 5's citation resolver expects: "Section: <heading text>".
        """
        html_bytes = (_FIXTURES / "valid_document.html").read_bytes()
        result = registry.parse_file(html_bytes, "valid_document.html")
        locators = [u.citation_locator for u in result.source_units]
        # At least one locator should reference the "Financial Summary" section
        assert any("Financial Summary" in loc for loc in locators), (
            f"Expected a 'Section: Financial Summary' locator among: {locators}"
        )

    def test_xml_fixture_element_locators_match_xpath_format(self):
        """
        The XML fixture's element locators must match the XPath format
        "Element: /root[1]/child[n]" that Intern 5's citation resolver expects.
        """
        xml_bytes = (_FIXTURES / "valid_report.xml").read_bytes()
        result = registry.parse_file(xml_bytes, "valid_report.xml")
        assert all(
            u.citation_locator.startswith("Element: /")
            for u in result.source_units
        ), "All XML locators must start with 'Element: /'"

    # -- Full E2E test: requires complete pipeline ---------------------------

    @pytest.mark.xfail(
        reason=(
            "I1-E2E01: Requires the full pipeline to be operational: "
            "Intern 4 (storage/retrieval), Intern 5 (citation resolution), "
            "Intern 6 (LangGraph graph.invoke()), Intern 7 (synthesis), "
            "Intern 8 (validation gate). "
            "Remove xfail once the integration branch is assembled and "
            "graph.invoke() can run with deterministic-fallback mode "
            "(no Ollama required for CI)."
        ),
        strict=False,
    )
    def test_user_a_uploads_html_xml_and_gets_cited_synthesis_answer(self):
        """
        I1-E2E01 (full): Simulates the complete user journey:
          1. User A uploads valid_document.html and valid_report.xml.
          2. User A asks: "What was the defect rate and what is the
             financial summary?"
          3. The answer must cite both files and decision must be PASS.
          4. User B's data must not appear in the answer.

        Implementation note:
        ~~~~~~~~~~~~~~~~~~~~
        Wire this test once the following are importable and stable:
          - app.storage (Intern 4): store_parsed_document(user_id, session_id, result)
          - app.retrieval (Intern 5): retrieve_evidence(question, manifest)
          - app.agents.graph (Intern 6): make_initial_state(), graph.invoke()
          - app.contracts: FinalAnswer

        Expected assertions:
          - final_answer.decision == "PASS"
          - "Financial Summary" in some citation in final_answer.citations
          - Any of the defect-rate locators in final_answer.citations
          - No content from "user_b_private.html" appears in findings
        """
        # Placeholder — implement when downstream interfaces are stable.
        raise NotImplementedError(
            "I1-E2E01: implement when Intern 4, 5, 6, 7, 8 modules are "
            "integrated on the integration branch."
        )
