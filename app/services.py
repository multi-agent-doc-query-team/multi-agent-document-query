import os
from typing import Dict, Any
from app.contracts import UploadRequest

MAX_FILES_PER_SESSION = 5
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024 # 20 MB

ALLOWED_EXTENSIONS = {
    ".pdf", ".ppt", ".pptx", ".csv", ".las", 
    ".xls", ".xlsx", ".docx", ".html", ".xml"
}

class ValidationError(Exception):
    """Exception raised when an upload violates project constraints."""
    pass

def check_csv_rows(file_bytes: bytes, filename: str = "file.csv") -> int:
    try:
        # Do not decode with errors='ignore'
        file_bytes.decode('utf-8')
    except Exception as e:
        raise ValidationError(f"CSV file encoding error: {str(e)}")
        
    from app.ingestion.registry import registry, ParserError
    try:
        parsed_doc = registry.parse_file(file_bytes, filename)
    except ParserError as e:
        raise ValidationError(f"Failed to parse CSV: {str(e)}")
    
    total_rows = 0
    for unit in parsed_doc.source_units:
        if unit.unit_type == "sheet":
            # Prefer 'row_count' (which excludes header), fall back to 'rows' (which includes header)
            row_count = unit.metadata.get("row_count")
            if row_count is not None:
                total_rows += row_count
            else:
                rows = unit.metadata.get("rows", 0)
                total_rows += max(0, rows - 1)
    return total_rows

def check_excel_rows(file_bytes: bytes, filename: str) -> int:
    _, ext = os.path.splitext(filename.lower())
    if ext == '.xls':
        import xlrd
        try:
            wb = xlrd.open_workbook(file_contents=file_bytes)
            total_rows = 0
            for sheet in wb.sheets():
                sheet_rows = 0
                for r in range(sheet.nrows):
                    row_values = sheet.row_values(r)
                    if not isinstance(row_values, list) or any(val != '' and val is not None for val in row_values):
                        sheet_rows += 1
                total_rows += max(0, sheet_rows - 1)
            return total_rows
        except Exception as e:
            raise ValidationError(f"Invalid XLS file: {str(e)}")
    else:
        from app.ingestion.registry import registry, ParserError
        try:
            parsed_doc = registry.parse_file(file_bytes, filename)
        except ParserError as e:
            raise ValidationError(f"Failed to parse Excel: {str(e)}")
        
        total_rows = 0
        for unit in parsed_doc.source_units:
            if unit.unit_type == "sheet":
                row_count = unit.metadata.get("row_count")
                if row_count is not None:
                    total_rows += row_count
                else:
                    rows = unit.metadata.get("rows", 0)
                    total_rows += max(0, rows - 1)
        return total_rows

def check_las_rows(file_bytes: bytes, filename: str = "file.las") -> int:
    from app.ingestion.registry import registry, ParserError
    try:
        parsed_doc = registry.parse_file(file_bytes, filename)
    except ParserError as e:
        raise ValidationError(f"Failed to parse LAS: {str(e)}")
        
    total_rows = 0
    for unit in parsed_doc.source_units:
        if unit.unit_type == "las_interval":
            row_count = unit.metadata.get("row_count")
            if row_count is not None:
                total_rows += row_count
            else:
                # Fallback to manual line counting if 'row_count' is missing
                try:
                    text = file_bytes.decode('utf-8', errors='ignore')
                    lines = text.splitlines()
                    data_started = False
                    row_count = 0
                    for line in lines:
                        if line.strip().startswith('~A'):
                            data_started = True
                            continue
                        if data_started and line.strip() and not line.strip().startswith('#'):
                            row_count += 1
                    total_rows += row_count
                except Exception:
                    pass
    return total_rows

def validate_upload_request(request: UploadRequest, file_bytes: bytes, current_session_file_count: int):
    """
    Validates a single file upload against strict project constraints.
    """
    if current_session_file_count >= MAX_FILES_PER_SESSION:
        raise ValidationError(f"Session limit reached: Maximum {MAX_FILES_PER_SESSION} files allowed per session.")
        
    if request.size_bytes > MAX_FILE_SIZE_BYTES:
        raise ValidationError(f"File too large: {request.filename} exceeds the 20MB limit.")
        
    _, ext = os.path.splitext(request.filename.lower())
    if ext not in ALLOWED_EXTENSIONS:
        raise ValidationError(f"Unsupported file type: {ext}. Allowed types are: {', '.join(ALLOWED_EXTENSIONS)}")
        
    # Tabular row limit checks (5,000 rows limit)
    if ext == '.csv':
        rows = check_csv_rows(file_bytes, request.filename)
        if rows > 5000:
            raise ValidationError(f"CSV file exceeds the 5,000-row limit (found {rows} rows).")
    elif ext in ['.xls', '.xlsx']:
        rows = check_excel_rows(file_bytes, request.filename)
        if rows > 5000:
            raise ValidationError(f"Excel file exceeds the 5,000-row limit (found {rows} rows).")
    elif ext == '.las':
        rows = check_las_rows(file_bytes, request.filename)
        if rows > 5000:
            raise ValidationError(f"LAS file exceeds the 5,000-row limit (found {rows} rows).")

def handle_upload(request: UploadRequest, file_bytes: bytes, current_session_file_count: int) -> Dict[str, Any]:
    """
    Main entry point for file uploads. Validates the file and hands off to storage.
    """
    # 1. Validate the constraints
    validate_upload_request(request, file_bytes, current_session_file_count)
    
    # 2. Parse the document using format registry
    from app.ingestion.registry import registry
    parsed_doc = registry.parse_file(file_bytes, request.filename)
    
    # 3. Index and store in PostgreSQL/pgvector via storage layer
    from app.storage.indexing import index_parsed_document
    indexing_result = index_parsed_document(
        user_id=request.user_id,
        session_id=request.session_id,
        filename=request.filename,
        media_type=request.content_type,
        file_bytes=file_bytes,
        parsed_document=parsed_doc,
    )
    
    # 4. Process the exact embedding rows claimed by the indexing result
    from app.storage.embeddings import embed_claimed_chunk_ids
    from app.storage.database import database_transaction
    try:
        embed_claimed_chunk_ids(
            embedding_model_id=indexing_result.embedding_model_id,
            canonical_chunk_ids=indexing_result.claimed_embedding_chunk_ids,
        )
    except Exception as e:
        with database_transaction() as connection:
            connection.execute(
                """
                UPDATE user_files
                SET status = 'failed', error_code = %s
                WHERE user_file_id = %s
                """,
                (str(e), indexing_result.user_file_id),
            )
        raise e
    
    return {
        "status": "success",
        "message": f"{request.filename} parsed and indexed successfully.",
        "user_id": request.user_id,
        "session_id": request.session_id,
        "user_file_id": str(indexing_result.user_file_id),
        "canonical_document_id": str(indexing_result.canonical_document_id),
        "duplicate_kind": indexing_result.duplicate_kind,
    }

def handle_question(question_text: str, user_id: str, session_id: str, authorized_manifest: list[str]) -> Dict[str, Any]:
    """
    Main entry point for asking questions. Acts as a thin caller for Intern 6's LangGraph orchestrator.
    Expects immutable user, session, and authorized manifest context to be passed directly 
    from the server-side state (never extracted from the question itself).
    """
    if not question_text or not question_text.strip():
        raise ValueError("Question text cannot be empty.")
        
    if not authorized_manifest:
        raise ValueError("No files available in the current session manifest to answer the question.")
        
    from app.agents.graph import build_graph, make_initial_state

    # 1. Initialize the state
    initial_state = make_initial_state(
        user_id=user_id,
        session_id=session_id,
        authorized_manifest=authorized_manifest,
        question=question_text,
    )

    # 2. Build and invoke the graph
    graph = build_graph()
    final_state = graph.invoke(initial_state)

    # 3. Return the final answer and trace (if available)
    return {
        "status": "processing",
        "final_answer": final_state.get("final_answer"),
        "llm_call_count": final_state.get("llm_call_count"),
        "execution_trace": final_state.get("execution_trace"),
    }

