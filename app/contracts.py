from pydantic import BaseModel, Field
from typing import List, Optional, Any, Dict, Literal
from datetime import datetime

class UploadRequest(BaseModel):
    user_id: str
    session_id: str
    filename: str
    content_type: str
    size_bytes: int

class SourceUnit(BaseModel):
    unit_id: str
    unit_type: Literal["page", "slide", "section", "sheet", "row_group", "las_interval"]
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    citation_locator: str

class ParsedDocument(BaseModel):
    document_id: str
    detected_type: str
    parser_version: str
    complete_normalized_content: str
    source_units: List[SourceUnit]
    table_metadata: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)

class Chunk(BaseModel):
    chunk_id: str
    unit_id: str
    document_id: str
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)

class PlannerOutput(BaseModel):
    query_type: Literal["textual", "calculation", "hybrid"]
    tasks: List[str]
    required_evidence_types: List[str]
    candidate_document_ids: List[str]
    calculation_requirements: Optional[Dict[str, Any]] = None
    comparison_required: bool = False
    conflict_check_required: bool = False

class EvidencePacket(BaseModel):
    evidence_id: str
    document_id: str
    unit_id: str
    chunk_id: str
    content: str
    relevance_score: float
    citation: str

class CalculationPacket(BaseModel):
    operation: str
    inputs: Dict[str, Any]
    filters: Optional[Dict[str, Any]] = None
    result: Any
    units: Optional[str] = None
    source_rows: List[str] = Field(default_factory=list)
    source_file: str
    source_sheet: Optional[str] = None
    status: Literal["success", "error"]
    error_message: Optional[str] = None

class FinalAnswer(BaseModel):
    decision: Literal["PASS", "REVISE", "RETRIEVE_MORE", "ABSTAIN"]
    answer_text: str
    confirmed_findings: List[str] = Field(default_factory=list)
    calculated_findings: List[str] = Field(default_factory=list)
    conflicting_sources: List[str] = Field(default_factory=list)
    partial_answers: List[str] = Field(default_factory=list)
    missing_evidence: List[str] = Field(default_factory=list)
    citations: List[str] = Field(default_factory=list)


class Citation(BaseModel):
    evidence_id: str
    source_file_id: str
    locator: str


class DraftCalculation(BaseModel):
    packet_id: str
    operation: str
    result: Any
    units: Optional[str] = None
    source_rows: List[str] = Field(default_factory=list)
    source_file_id: str
    source_sheet: Optional[str] = None
    filters: Optional[Dict[str, Any]] = None
    inputs: Dict[str, Any] = Field(default_factory=dict)


class DraftAnswer(BaseModel):
    agent_decision: Literal["PASS", "REVISE", "RETRIEVE_MORE", "ABSTAIN"]
    answer_text: str
    citations: List[Citation] = Field(default_factory=list)
    calculations: List[DraftCalculation] = Field(default_factory=list)
    completed_task_ids: List[str] = Field(default_factory=list)


class Manifest(BaseModel):
    user_id: str
    session_id: str
    authorized_evidence_ids: List[str] = Field(default_factory=list)
    ready_file_ids: List[str] = Field(default_factory=list)


class Task(BaseModel):
    task_id: str
    description: str
    is_required: bool


class ValidationResult(BaseModel):
    passed: bool
    failure_reasons: List[str] = Field(default_factory=list)


