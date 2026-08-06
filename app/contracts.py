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
    # Canonical source-selection fields
    file_id: str
    table_id: Optional[str]
    sheet_name: Optional[str]
    
    # Selected operation
    operation: Literal[
        "sum_column",
        "average_column",
        "min_max_column",
        "filter_rows",
        "group_and_sum",
        "compare_columns",
        "calculate_percentage_change",
        "analyze_las_interval"
    ]
    
    # Standardized operation arguments
    column: Optional[str]               # sum_column, average_column, min_max_column
    filters: Optional[Dict[str, Any]]    # filter_rows
    group_column: Optional[str]          # group_and_sum
    sum_column: Optional[str]            # group_and_sum
    columns: Optional[List[str]]         # compare_columns
    
    # Grounded percentage-change fields
    start_row_id: Optional[str]
    start_column: Optional[str]
    end_row_id: Optional[str]
    end_column: Optional[str]
    
    # Canonical LAS interval fields
    depth_start: Optional[float]
    depth_end: Optional[float]
    curve: Optional[str]

def validate_calculation_request(req: Dict[str, Any]) -> None:
    if not req:
        return

    # 1. file_id is absent
    if "file_id" not in req or req["file_id"] is None or str(req["file_id"]).strip() == "":
        raise ValueError("CalculationRequest must specify a non-empty 'file_id'.")

    # 2. The operation is absent or unsupported
    operation = req.get("operation")
    if not operation:
        raise ValueError("CalculationRequest must specify 'operation'.")

    approved_operations = {
        "sum_column",
        "average_column",
        "min_max_column",
        "filter_rows",
        "group_and_sum",
        "compare_columns",
        "calculate_percentage_change",
        "analyze_las_interval"
    }
    if operation not in approved_operations:
        raise ValueError(f"Unsupported operation: '{operation}'.")

    # 3. Check for deprecated/overlapping/removed aliases & overrides
    deprecated_keys = {
        "las_interval_start", "las_interval_end", "start_depth", "stop_depth",
        "depth_curve", "depth_unit", "null_value", "depth_column",
        "col1", "col2", "group_by"
    }
    for key in deprecated_keys:
        if key in req:
            raise ValueError(f"Parameter '{key}' is deprecated or removed. Use canonical fields instead.")

    # 4. Check for free scalar percentage change operands
    if operation == "calculate_percentage_change":
        free_scalars = {"value_a", "value_b", "val1", "val2"}
        for key in free_scalars:
            if key in req:
                raise ValueError(
                    f"Percentage change calculation must be grounded; free scalar operand '{key}' is not allowed."
                )

    # 5. Required fields for the selected operation are absent
    if operation in {"sum_column", "average_column", "min_max_column"}:
        if "column" not in req or not req["column"]:
            raise ValueError(f"Operation '{operation}' requires 'column' field.")
            
    elif operation == "filter_rows":
        if "filters" not in req or req["filters"] is None:
            raise ValueError("Operation 'filter_rows' requires 'filters' field.")
            
    elif operation == "group_and_sum":
        if "group_column" not in req or not req["group_column"]:
            raise ValueError("Operation 'group_and_sum' requires 'group_column' field.")
        if "sum_column" not in req or not req["sum_column"]:
            raise ValueError("Operation 'group_and_sum' requires 'sum_column' field.")
            
    elif operation == "compare_columns":
        if "columns" not in req or not req["columns"] or len(req["columns"]) < 2:
            raise ValueError("Operation 'compare_columns' requires 'columns' list with at least 2 elements.")
            
    elif operation == "calculate_percentage_change":
        required_grounded = ["start_row_id", "start_column", "end_row_id", "end_column"]
        for field in required_grounded:
            if field not in req or not req[field]:
                raise ValueError(f"Operation 'calculate_percentage_change' requires grounded '{field}' field.")
                
    elif operation == "analyze_las_interval":
        required_las = ["depth_start", "depth_end", "curve"]
        for field in required_las:
            if field not in req or req[field] is None:
                raise ValueError(f"Operation 'analyze_las_interval' requires '{field}' field.")

class PlannerOutput(BaseModel):
    query_type: Literal["textual", "calculation", "hybrid"]
    tasks: List[str]
    required_evidence_types: List[str]
    candidate_document_ids: List[str]
    calculation_requirements: Optional[CalculationRequest] = None
    comparison_required: bool = False
    conflict_check_required: bool = False

    @model_validator(mode="after")
    def validate_requirements(self) -> "PlannerOutput":
        if self.calculation_requirements:
            validate_calculation_request(self.calculation_requirements)
        return self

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


