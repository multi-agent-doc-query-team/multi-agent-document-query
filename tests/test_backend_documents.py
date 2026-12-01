import pytest
from pydantic import ValidationError as PydanticValidationError
from unittest.mock import MagicMock, patch
import io

from app.contracts import (
    UploadRequest, ParsedDocument, SourceUnit, Chunk, 
    PlannerOutput, EvidencePacket, CalculationPacket, FinalAnswer
)
from app.services import handle_upload, handle_question, ValidationError, validate_upload_request
from app.ingestion.registry import registry, ParserError
from app.ingestion.documents import PDFParser, PPTXParser, DOCXParser

# ==========================================================
# I2-U01: Shared Contract Validation
# ==========================================================
def test_contracts_validation():
    # Test valid UploadRequest
    req = UploadRequest(
        user_id="user_123",
        session_id="session_456",
        filename="test.pdf",
        content_type="application/pdf",
        size_bytes=1024
    )
    assert req.user_id == "user_123"

    # Test PlannerOutput validation with valid CalculationRequest fields
    planner_out = PlannerOutput(
        query_type="calculation",
        tasks=["calculate sum of columns"],
        required_evidence_types=["table"],
        candidate_document_ids=["doc_1"],
        calculation_requirements={
            "file_id": "doc_1",
            "operation": "sum_column",
            "column": "col_revenue"
        },
        comparison_required=True,
        conflict_check_required=False
    )
    assert planner_out.calculation_requirements.column == "col_revenue"

def test_calculation_request_validation():
    from app.contracts import PlannerOutput, validate_calculation_request

    # Helper to build a plan envelope
    def make_plan(req, query_type="calculation"):
        return PlannerOutput(
            query_type=query_type,
            tasks=["task"],
            required_evidence_types=["table"],
            candidate_document_ids=["doc_1"],
            calculation_requirements=req
        )

    # 1. file_id is absent
    with pytest.raises(PydanticValidationError, match="Field required|CalculationRequest must specify a non-empty 'file_id'"):
        make_plan({"operation": "sum_column", "column": "col"})
    # Non-empty file_id verification
    with pytest.raises(PydanticValidationError, match="CalculationRequest must specify a non-empty 'file_id'"):
        make_plan({"file_id": "", "operation": "sum_column", "column": "col"})

    # 2. operation is absent or unsupported
    with pytest.raises(PydanticValidationError, match="Field required|CalculationRequest must specify 'operation'"):
        make_plan({"file_id": "doc_1"})
    # Pydantic's Literal check for unsupported operation
    with pytest.raises(PydanticValidationError, match="Input should be 'sum_column'"):
        make_plan({"file_id": "doc_1", "operation": "bad_op"})

    # 3. Verify {} is rejected
    with pytest.raises(PydanticValidationError, match="Calculation requirements cannot be empty"):
        make_plan({})

    # 4. Verify None is rejected for calculation and hybrid queries
    with pytest.raises(PydanticValidationError, match="requires 'calculation_requirements'"):
        make_plan(None, query_type="calculation")
    with pytest.raises(PydanticValidationError, match="requires 'calculation_requirements'"):
        make_plan(None, query_type="hybrid")

    # 5. Verify None remains valid for textual queries
    text_plan = make_plan(None, query_type="textual")
    assert text_plan.calculation_requirements is None

    # 6. Verify every approved operation accepts its canonical arguments
    make_plan({"file_id": "doc_1", "operation": "sum_column", "column": "col"})
    make_plan({"file_id": "doc_1", "operation": "average_column", "column": "col"})
    make_plan({"file_id": "doc_1", "operation": "min_max_column", "column": "col"})
    make_plan({"file_id": "doc_1", "operation": "filter_rows", "filters": {"col": 1}})
    make_plan({"file_id": "doc_1", "operation": "group_and_sum", "group_column": "gcol", "sum_column": "scol"})
    make_plan({"file_id": "doc_1", "operation": "compare_columns", "columns": ["c1", "c2"]})
    make_plan({
        "file_id": "doc_1",
        "operation": "calculate_percentage_change",
        "start_row_id": "r1",
        "start_column": "c1",
        "end_row_id": "r2",
        "end_column": "c2"
    })
    make_plan({
        "file_id": "doc_1",
        "operation": "analyze_las_interval",
        "depth_start": 10.0,
        "depth_end": 20.0,
        "curve": "GR"
    })

    # 7. Verify every operation rejects missing required arguments
    with pytest.raises(PydanticValidationError, match="requires 'column' field"):
        make_plan({"file_id": "doc_1", "operation": "sum_column"})
    with pytest.raises(PydanticValidationError, match="requires a non-empty 'filters' mapping"):
        make_plan({"file_id": "doc_1", "operation": "filter_rows"})
    with pytest.raises(PydanticValidationError, match="requires a non-empty 'filters' mapping"):
        make_plan({"file_id": "doc_1", "operation": "filter_rows", "filters": {}})
    with pytest.raises(PydanticValidationError, match="requires 'group_column'"):
        make_plan({"file_id": "doc_1", "operation": "group_and_sum", "sum_column": "col"})
    with pytest.raises(PydanticValidationError, match="requires exactly two valid column names"):
        make_plan({"file_id": "doc_1", "operation": "compare_columns", "columns": ["col1"]})
    with pytest.raises(PydanticValidationError, match="requires grounded 'start_row_id' field"):
        make_plan({
            "file_id": "doc_1",
            "operation": "calculate_percentage_change",
            "start_column": "c1",
            "end_row_id": "r2",
            "end_column": "c2"
        })
    with pytest.raises(PydanticValidationError, match="requires 'depth_start'"):
        make_plan({
            "file_id": "doc_1",
            "operation": "analyze_las_interval",
            "depth_end": 20.0,
            "curve": "GR"
        })

    # 8. Verify every forbidden field raises an error naming canonical replacements (or showing reason)
    # Check forbidden fields are not silently discarded
    replacements = {
        "col1": "columns",
        "col2": "columns",
        "group_by": "group_column",
        "las_interval_start": "depth_start",
        "las_interval_end": "depth_end",
        "start_depth": "depth_start",
        "stop_depth": "depth_end",
        "depth_curve": "curve",
    }
    for key, repl in replacements.items():
        with pytest.raises(PydanticValidationError, match=f"Parameter '{key}' is deprecated and rejected. Use '{repl}' instead."):
            make_plan({"file_id": "doc_1", "operation": "sum_column", "column": "col", key: "value"})

    prohibited = {
        "value_a": "Free scalar percentage change operand 'value_a' is rejected",
        "value_b": "Free scalar percentage change operand 'value_b' is rejected",
        "val1": "Free scalar percentage change operand 'val1' is rejected",
        "val2": "Free scalar percentage change operand 'val2' is rejected",
        "depth_column": "LAS request parameter 'depth_column' is prohibited",
        "depth_unit": "LAS request parameter 'depth_unit' is prohibited",
        "null_value": "LAS request parameter 'null_value' is prohibited"
    }
    for key, msg in prohibited.items():
        with pytest.raises(PydanticValidationError, match=msg):
            make_plan({"file_id": "doc_1", "operation": "sum_column", "column": "col", key: "value"})

    # 9. Verify random unknown fields are not silently discarded (raises extra forbid error)
    with pytest.raises(PydanticValidationError, match="Extra inputs are not permitted"):
        make_plan({"file_id": "doc_1", "operation": "sum_column", "column": "col", "random_field": "val"})

# ==========================================================
# I2-U02: Upload limits/status
# ==========================================================
def test_upload_limits():
    # Valid request
    req = UploadRequest(
        user_id="user_123",
        session_id="session_456",
        filename="test.pdf",
        content_type="application/pdf",
        size_bytes=1024
    )
    # Count is within limits
    validate_upload_request(req, b"%PDF-dummy", 4)
    
    # 5 files already uploaded -> 6th file should raise error
    with pytest.raises(ValidationError, match="Session limit reached"):
        validate_upload_request(req, b"%PDF-dummy", 5)

    # File too large (>20MB)
    large_req = UploadRequest(
        user_id="user_123",
        session_id="session_456",
        filename="large.pdf",
        content_type="application/pdf",
        size_bytes=25 * 1024 * 1024
    )
    with pytest.raises(ValidationError, match="File too large"):
        validate_upload_request(large_req, b"%PDF-dummy", 0)

    # Unsupported format
    unsupported_req = UploadRequest(
        user_id="user_123",
        session_id="session_456",
        filename="bad.exe",
        content_type="application/x-msdownload",
        size_bytes=1024
    )
    with pytest.raises(ValidationError, match="Unsupported file type"):
        validate_upload_request(unsupported_req, b"dummy", 0)

    # Tabular 5000 rows limit test (CSV)
    csv_req = UploadRequest(
        user_id="user_123",
        session_id="session_456",
        filename="table.csv",
        content_type="text/csv",
        size_bytes=1024
    )
    bad_csv_bytes = b"col1,col2\n" + b"1,2\n" * 5001
    with pytest.raises(ValidationError, match="CSV file exceeds the 5,000-row limit"):
        validate_upload_request(csv_req, bad_csv_bytes, 0)

    # Tabular 5000 rows limit test (XLS)
    xls_req = UploadRequest(
        user_id="user_123",
        session_id="session_456",
        filename="table.xls",
        content_type="application/vnd.ms-excel",
        size_bytes=1024
    )
    mock_wb = MagicMock()
    mock_sheet = MagicMock()
    mock_sheet.nrows = 5002
    mock_wb.sheets.return_value = [mock_sheet]
    with patch("xlrd.open_workbook", return_value=mock_wb):
        with pytest.raises(ValidationError, match="Excel file exceeds the 5,000-row limit"):
            validate_upload_request(xls_req, b"dummy xls", 0)

# ==========================================================
# I2-U03: PDF/PPT/PPTX/DOCX parsing
# ==========================================================
@patch("fitz.open")
def test_pdf_parsing(mock_fitz_open):
    # Mock PyMuPDF Document
    mock_doc = MagicMock()
    mock_page = MagicMock()
    mock_page.get_text.return_value = "Hello PDF World"
    mock_page.find_tables.return_value = []
    mock_doc.__len__.return_value = 1
    mock_doc.__getitem__.return_value = mock_page
    mock_fitz_open.return_value = mock_doc

    parser = PDFParser()
    parsed = parser.parse(b"%PDF-1.4", "test.pdf")

    assert parsed.detected_type == "application/pdf"
    assert len(parsed.source_units) == 1
    assert parsed.source_units[0].content == "Hello PDF World"
    assert parsed.source_units[0].citation_locator == "Page 1"

@patch("app.ingestion.documents.Presentation")
def test_pptx_parsing(mock_presentation):
    # Mock python-pptx Presentation
    mock_prs = MagicMock()
    mock_slide = MagicMock()
    mock_shape = MagicMock()
    mock_shape.text = "Hello PPTX Slide"
    mock_shape.has_table = False
    mock_slide.shapes = [mock_shape]
    mock_slide.has_notes_slide = False
    mock_prs.slides = [mock_slide]
    mock_presentation.return_value = mock_prs

    parser = PPTXParser()
    parsed = parser.parse(b"PK\x03\x04dummy", "test.pptx")

    assert parsed.detected_type == "application/vnd.openxmlformats-officedocument.presentationml.presentation"
    assert len(parsed.source_units) == 1
    assert parsed.source_units[0].content == "Hello PPTX Slide"
    assert parsed.source_units[0].citation_locator == "Slide 1"

@patch("app.ingestion.documents.Document")
def test_docx_parsing(mock_docx_document):
    from docx.oxml.text.paragraph import CT_P
    
    # Mock python-docx Document
    mock_doc = MagicMock()
    
    # Mock child elements
    mock_child = MagicMock(spec=CT_P)
    mock_body = MagicMock()
    mock_body.iterchildren.return_value = [mock_child]
    mock_doc.element.body = mock_body
    mock_docx_document.return_value = mock_doc

    # Mock Paragraph wrapping
    mock_para = MagicMock()
    mock_para.text = "Hello DOCX Paragraph"
    mock_para.style.name = "Normal"
    
    with patch("app.ingestion.documents.Paragraph") as mock_para_class:
        mock_para_class.return_value = mock_para
        
        parser = DOCXParser()
        parsed = parser.parse(b"PK\x03\x04dummy", "test.docx")

        assert parsed.detected_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        assert len(parsed.source_units) == 1
        assert parsed.source_units[0].content == "Hello DOCX Paragraph"
        assert parsed.source_units[0].citation_locator == "Section - Document Start"

# ==========================================================
# I2-U04: Corrupt/injection files
# ==========================================================
def test_corrupt_files():
    parser = PDFParser()
    with pytest.raises(Exception):
        parser.parse(b"corrupt bytes", "corrupt.pdf")

# ==========================================================
# I2-INT01: All-adapter registry
# ==========================================================
def test_registry_routing(monkeypatch):
    mock_adapter = MagicMock()
    mock_adapter.parse.return_value = ParsedDocument(
        document_id="doc_stub",
        detected_type="application/pdf",
        parser_version="stub",
        complete_normalized_content="content",
        source_units=[],
        table_metadata={},
        warnings=[]
    )
    
    # Replace the adapter only for this test. Registering directly on the
    # process-wide registry leaked the stub into later end-to-end tests and
    # made every PDF normalize to the same text ("content").
    monkeypatch.setitem(
        registry._adapters,
        "application/pdf",
        mock_adapter,
    )
    
    res = registry.parse_file(b"%PDF-dummy", "file.pdf")
    assert res.document_id == "doc_stub"
    mock_adapter.parse.assert_called_once()

# ==========================================================
# I2-INT02: Backend failure recovery
# ==========================================================
@patch("app.agents.graph.graph.invoke")
def test_services_question(mock_graph_invoke):
    mock_graph_invoke.return_value = {
        "final_answer": "stubbed answer",
        "llm_call_count": 0,
        "execution_trace": []
    }
    res = handle_question(
        question_text="What is this?",
        user_id="user_123",
        session_id="session_456",
        authorized_manifest=["doc_1", "doc_2"]
    )
    assert res["status"] == "success"
    assert res["final_answer"] == "stubbed answer"
    
    with pytest.raises(ValueError, match="Question text cannot be empty"):
        handle_question("", "user_123", "session_456", ["doc_1"])
        
    with pytest.raises(ValueError, match="No files available"):
        handle_question("query", "user_123", "session_456", [])

@patch("app.ingestion.documents.Document")
def test_docx_parsing_with_table(mock_docx_document):
    from docx.oxml.text.paragraph import CT_P
    from docx.oxml.table import CT_Tbl
    
    mock_doc = MagicMock()
    
    mock_para = MagicMock(spec=CT_P)
    mock_table = MagicMock(spec=CT_Tbl)
    
    mock_body = MagicMock()
    mock_body.iterchildren.return_value = [mock_para, mock_table]
    mock_doc.element.body = mock_body
    mock_docx_document.return_value = mock_doc

    mock_para_instance = MagicMock()
    mock_para_instance.text = "Heading Section"
    mock_para_instance.style.name = "Heading 1"
    
    mock_table_instance = MagicMock()
    mock_row = MagicMock()
    mock_cell = MagicMock()
    mock_cell.text = "Cell Content"
    mock_row.cells = [mock_cell]
    mock_table_instance.rows = [mock_row]
    mock_table_instance.columns = [mock_cell]
    
    with patch("app.ingestion.documents.Paragraph") as mock_para_class, \
         patch("app.ingestion.documents.Table") as mock_table_class:
        mock_para_class.return_value = mock_para_instance
        mock_table_class.return_value = mock_table_instance
        
        parser = DOCXParser()
        parsed = parser.parse(b"PK\x03\x04dummy", "test.docx")
        
        assert parsed.detected_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        assert len(parsed.source_units) == 2 # 1 section + 1 table
        assert parsed.source_units[0].content == "Heading Section"
        assert parsed.source_units[1].content == "--- Table 1 in Section - Heading Section ---\nCell Content"
        assert parsed.source_units[1].citation_locator == "Table 1 in Section - Heading Section"

# ==========================================================
# I2-INT03: Autoloading verification
# ==========================================================
def test_registry_autoloading():
    # Verify that registry already has PDF, PPTX, DOCX, and PPT adapters registered
    assert "application/pdf" in registry._adapters
    assert "application/vnd.openxmlformats-officedocument.presentationml.presentation" in registry._adapters
    assert "application/vnd.ms-powerpoint" in registry._adapters
    assert "application/vnd.openxmlformats-officedocument.wordprocessingml.document" in registry._adapters


# ==========================================================
# APP_DEBUG and Tabular cumulative row validation tests
# ==========================================================
def test_app_debug_config(monkeypatch):
    from app.config import Settings
    import pydantic

    monkeypatch.delenv("APP_DEBUG", raising=False)
    monkeypatch.setenv("DEBUG", "release")
    unrelated_debug = Settings(_env_file=None)
    assert unrelated_debug.APP_DEBUG is False
    assert unrelated_debug.DEBUG is False
    
    # APP_DEBUG=true loads as True
    s1 = Settings(APP_DEBUG="true", _env_file=None)
    assert s1.APP_DEBUG is True
    assert s1.DEBUG is True
    
    # APP_DEBUG=false loads as False
    s2 = Settings(APP_DEBUG="false", _env_file=None)
    assert s2.APP_DEBUG is False
    assert s2.DEBUG is False

    # Invalid APP_DEBUG raises clear configuration/validation error
    monkeypatch.setenv("APP_DEBUG", "invalid_boolean")
    with pytest.raises(pydantic.ValidationError) as exc_info:
        Settings(_env_file=None)
    error_message = str(exc_info.value)
    assert "APP_DEBUG" in error_message
    assert "valid boolean" in error_message


def test_upload_limits_use_project_settings():
    from app.config import settings
    from app import services

    assert services.MAX_FILES_PER_SESSION == settings.MAX_FILES_PER_SESSION
    assert services.MAX_FILE_SIZE_BYTES == settings.MAX_FILE_SIZE_MB * 1024 * 1024
    assert services.MAX_TABLE_ROWS == settings.MAX_TABLE_ROWS

def test_csv_upload_limit_excluding_header():
    from app.services import check_csv_rows, validate_upload_request, ValidationError
    req = UploadRequest(
        user_id="user_123",
        session_id="session_456",
        filename="test.csv",
        content_type="text/csv",
        size_bytes=1024
    )
    
    # 5000 data rows + 1 header row = 5001 lines -> count is 5000 -> accepted
    ok_csv_bytes = b"col1,col2\n" + b"1,2\n" * 5000
    validate_upload_request(req, ok_csv_bytes, 0)
    
    # 5001 data rows + 1 header row = 5002 lines -> count is 5001 -> rejected
    bad_csv_bytes = b"col1,col2\n" + b"1,2\n" * 5001
    with pytest.raises(ValidationError, match="CSV file exceeds the 5,000-row limit"):
        validate_upload_request(req, bad_csv_bytes, 0)

def test_excel_upload_limit_cumulative_excluding_header():
    import io
    import openpyxl
    from app.services import validate_upload_request, ValidationError
    
    req = UploadRequest(
        user_id="user_123",
        session_id="session_456",
        filename="test.xlsx",
        content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        size_bytes=1024
    )
    
    # 1. 5000 cumulative data rows across two sheets -> accepted
    wb = openpyxl.Workbook()
    # Active sheet (Sheet 1) has 1 header + 2500 data rows = 2501 rows total
    ws1 = wb.active
    ws1.title = "Sheet1"
    ws1.append(["Header1", "Header2"])
    for i in range(2500):
        ws1.append([f"val_{i}_1", f"val_{i}_2"])
        
    # Sheet 2 has 1 header + 2500 data rows = 2501 rows total
    ws2 = wb.create_sheet(title="Sheet2")
    ws2.append(["Header1", "Header2"])
    for i in range(2500):
        ws2.append([f"val_{i}_1", f"val_{i}_2"])
        
    out = io.BytesIO()
    wb.save(out)
    ok_xlsx_bytes = out.getvalue()
    
    validate_upload_request(req, ok_xlsx_bytes, 0)
    
    # 2. 5001 cumulative data rows across two sheets -> rejected
    # Add one more data row to Sheet2
    ws2.append(["one_more_row", "value"])
    out2 = io.BytesIO()
    wb.save(out2)
    bad_xlsx_bytes = out2.getvalue()
    
    with pytest.raises(ValidationError, match="Excel file exceeds the 5,000-row limit"):
        validate_upload_request(req, bad_xlsx_bytes, 0)

def test_excel_empty_rows_handling():
    import io
    import openpyxl
    from app.services import validate_upload_request, check_excel_rows
    
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Header1", "Header2"])
    # 4999 non-empty rows
    for i in range(4999):
        ws.append([i, i])
    # Add 10 completely empty rows
    for i in range(10):
        ws.append([None, None])
    # Add 1 more non-empty row (total 5000 non-empty data rows)
    ws.append(["final", "row"])
    
    out = io.BytesIO()
    wb.save(out)
    xlsx_bytes = out.getvalue()
    
    # Cumulative non-empty data rows should be exactly 5000 (meaning it passes)
    rows = check_excel_rows(xlsx_bytes, "test.xlsx")
    assert rows == 5000
    
    req = UploadRequest(
        user_id="user_123",
        session_id="session_456",
        filename="test.xlsx",
        content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        size_bytes=1024
    )
    validate_upload_request(req, xlsx_bytes, 0)

def test_pdf_pptx_duplicate_pages_regression():
    from app.ingestion.documents import PDFParser, PPTXParser
    from app.storage.indexing import _prepare_units, IndexingProfiles
    from unittest.mock import MagicMock, patch
    
    # 1. Test PDFParser duplicate page ID generation
    pdf_parser = PDFParser()
    mock_pdf_doc = MagicMock()
    mock_pdf_page = MagicMock()
    mock_pdf_page.get_text.return_value = "Identical Content"
    mock_pdf_page.find_tables.return_value = []
    mock_pdf_doc.__len__.return_value = 2
    mock_pdf_doc.__getitem__.side_effect = [mock_pdf_page, mock_pdf_page, mock_pdf_page, mock_pdf_page]
    
    with patch("fitz.open", return_value=mock_pdf_doc):
        parsed_pdf1 = pdf_parser.parse(b"%PDF-1.4", "test.pdf")
        parsed_pdf2 = pdf_parser.parse(b"%PDF-1.4", "test.pdf")
        
    assert len(parsed_pdf1.source_units) == 2
    assert parsed_pdf1.source_units[0].unit_id != parsed_pdf1.source_units[1].unit_id
    assert parsed_pdf1.source_units[0].metadata["page_number"] == 1
    assert parsed_pdf1.source_units[0].citation_locator == "Page 1"
    assert parsed_pdf1.source_units[1].metadata["page_number"] == 2
    assert parsed_pdf1.source_units[1].citation_locator == "Page 2"
    assert parsed_pdf1.source_units[0].unit_id == parsed_pdf2.source_units[0].unit_id
    assert parsed_pdf1.source_units[1].unit_id == parsed_pdf2.source_units[1].unit_id

    # 2. Test PPTXParser duplicate slide ID generation
    pptx_parser = PPTXParser()
    mock_prs = MagicMock()
    mock_slide = MagicMock()
    mock_shape = MagicMock()
    mock_shape.text = "Identical PPTX Slide Content"
    mock_shape.has_table = False
    mock_slide.shapes = [mock_shape]
    mock_slide.has_notes_slide = False
    mock_prs.slides = [mock_slide, mock_slide]
    
    with patch("app.ingestion.documents.Presentation", return_value=mock_prs):
        parsed_pptx1 = pptx_parser.parse(b"PK\x03\x04dummy", "test.pptx")
        parsed_pptx2 = pptx_parser.parse(b"PK\x03\x04dummy", "test.pptx")
        
    assert len(parsed_pptx1.source_units) == 2
    assert parsed_pptx1.source_units[0].unit_id != parsed_pptx1.source_units[1].unit_id
    assert parsed_pptx1.source_units[0].metadata["slide_number"] == 1
    assert parsed_pptx1.source_units[0].citation_locator == "Slide 1"
    assert parsed_pptx1.source_units[1].metadata["slide_number"] == 2
    assert parsed_pptx1.source_units[1].citation_locator == "Slide 2"
    assert parsed_pptx1.source_units[0].unit_id == parsed_pptx2.source_units[0].unit_id
    assert parsed_pptx1.source_units[1].unit_id == parsed_pptx2.source_units[1].unit_id

    # 3. Repeated-page PDF can pass the parser-to-storage handoff test
    profiles = IndexingProfiles(
        processing_profile_id="p1",
        normalization_profile_id="n1",
        chunking_profile_id="c1"
    )
    prepared = _prepare_units(parsed_pdf1, profiles)
    assert len(prepared) == 2
    assert prepared[0].external_unit_id != prepared[1].external_unit_id




