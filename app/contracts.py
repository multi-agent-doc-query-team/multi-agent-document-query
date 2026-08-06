from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import List, Optional, Any, Dict, Literal, TypedDict
from datetime import datetime


class FrozenDict(dict):
    """Dictionary with normal read/equality behavior but no mutation operations."""

    def _immutable(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError("CalculationPacket data is immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable
    __ior__ = _immutable


def _deep_freeze(value: Any) -> Any:
    """Recursively freeze mutable values stored in an immutable packet."""
    if isinstance(value, dict):
        return FrozenDict({key: _deep_freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_deep_freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_deep_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(_deep_freeze(item) for item in value)
    return value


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

class CalculationRequest(TypedDict, total=False):
    file_id: Optional[str]
    table_id: Optional[str]
    sheet_name: Optional[str]
    operation: str
    column: Optional[str]
    group_column: Optional[str]
    filters: Optional[Dict[str, Any]]
    start_row_id: Optional[str]
    end_row_id: Optional[str]
    start_column: Optional[str]
    end_column: Optional[str]
    las_interval_start: Optional[float]
    las_interval_end: Optional[float]
    las_step: Optional[float]
    
    # Additional selections to support robust RAG planning & tools
    col1: Optional[str]
    col2: Optional[str]
    group_by: Optional[str]
    sum_column: Optional[str]
    columns: Optional[List[str]]
    row_ids: Optional[List[str]]
    curve: Optional[str]
    start_depth: Optional[float]
    stop_depth: Optional[float]
    depth_start: Optional[float]
    depth_end: Optional[float]
    depth_curve: Optional[str]
    depth_unit: Optional[str]
    null_value: Optional[float]

class PlannerOutput(BaseModel):
    query_type: Literal["textual", "calculation", "hybrid"]
    tasks: List[str]
    required_evidence_types: List[str]
    candidate_document_ids: List[str]
    calculation_requirements: Optional[CalculationRequest] = None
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
    model_config = ConfigDict(frozen=True)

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

    @model_validator(mode="after")
    def freeze_packet_data(self) -> "CalculationPacket":
        """Recursively freeze mutable payloads after schema validation."""
        object.__setattr__(self, "inputs", _deep_freeze(self.inputs))
        object.__setattr__(self, "filters", _deep_freeze(self.filters))
        object.__setattr__(self, "result", _deep_freeze(self.result))
        object.__setattr__(self, "source_rows", _deep_freeze(self.source_rows))
        return self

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


