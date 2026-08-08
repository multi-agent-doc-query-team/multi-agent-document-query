from pydantic import BaseModel, ConfigDict, Field, model_validator, field_validator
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

class CalculationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Canonical source-selection fields
    file_id: str
    table_id: Optional[str] = None
    sheet_name: Optional[str] = None
    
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
    column: Optional[str] = None         # sum_column, average_column, min_max_column
    filters: Optional[Dict[str, Any]] = None  # filter_rows
    group_column: Optional[str] = None    # group_and_sum
    sum_column: Optional[str] = None      # group_and_sum
    columns: Optional[List[str]] = None   # compare_columns
    
    # Grounded percentage-change fields
    start_row_id: Optional[str] = None
    start_column: Optional[str] = None
    end_row_id: Optional[str] = None
    end_column: Optional[str] = None
    
    # Canonical LAS interval fields
    depth_start: Optional[float] = None
    depth_end: Optional[float] = None
    curve: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def check_deprecated_and_empty(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
            
        if not data:
            raise ValueError("Calculation requirements cannot be empty.")
            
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
        
        prohibited = {
            "value_a": "Free scalar percentage change operand 'value_a' is rejected. Calculations must be grounded.",
            "value_b": "Free scalar percentage change operand 'value_b' is rejected. Calculations must be grounded.",
            "val1": "Free scalar percentage change operand 'val1' is rejected. Calculations must be grounded.",
            "val2": "Free scalar percentage change operand 'val2' is rejected. Calculations must be grounded.",
            "depth_column": "LAS request parameter 'depth_column' is prohibited. These values must come from the authorized stored table schema.",
            "depth_unit": "LAS request parameter 'depth_unit' is prohibited. These values must come from the authorized stored table schema.",
            "null_value": "LAS request parameter 'null_value' is prohibited. These values must come from the authorized stored table schema."
        }
        
        for key in list(data.keys()):
            if key in replacements:
                raise ValueError(
                    f"Parameter '{key}' is deprecated and rejected. Use '{replacements[key]}' instead."
                )
            if key in prohibited:
                raise ValueError(prohibited[key])
        return data

    @model_validator(mode="after")
    def validate_operation_specific_fields(self) -> "CalculationRequest":
        if not self.file_id or self.file_id.strip() == "":
            raise ValueError("CalculationRequest must specify a non-empty 'file_id'.")
            
        operation = self.operation
        
        if operation in {"sum_column", "average_column", "min_max_column"}:
            if not self.column or self.column.strip() == "":
                raise ValueError(f"Operation '{operation}' requires 'column' field.")
                
        elif operation == "filter_rows":
            if self.filters is None or not isinstance(self.filters, dict) or len(self.filters) == 0:
                raise ValueError("Operation 'filter_rows' requires a non-empty 'filters' mapping.")
                
        elif operation == "group_and_sum":
            if not self.group_column or self.group_column.strip() == "":
                raise ValueError("Operation 'group_and_sum' requires 'group_column'.")
            if not self.sum_column or self.sum_column.strip() == "":
                raise ValueError("Operation 'group_and_sum' requires 'sum_column'.")
                
        elif operation == "compare_columns":
            if not self.columns or len(self.columns) != 2 or any(not c or c.strip() == "" for c in self.columns):
                raise ValueError("Operation 'compare_columns' requires exactly two valid column names in 'columns'.")
                
        elif operation == "calculate_percentage_change":
            for field in ["start_row_id", "start_column", "end_row_id", "end_column"]:
                val = getattr(self, field)
                if not val or val.strip() == "":
                    raise ValueError(f"Operation 'calculate_percentage_change' requires grounded '{field}' field.")
                    
        elif operation == "analyze_las_interval":
            if self.depth_start is None:
                raise ValueError("Operation 'analyze_las_interval' requires 'depth_start'.")
            if self.depth_end is None:
                raise ValueError("Operation 'analyze_las_interval' requires 'depth_end'.")
            if not self.curve or self.curve.strip() == "":
                raise ValueError("Operation 'analyze_las_interval' requires 'curve'.")
                
        return self

def validate_calculation_request(req: Dict[str, Any]) -> None:
    CalculationRequest.model_validate(req)

class Task(BaseModel):
    task_id: str
    description: str
    is_required: bool


class PlannerOutput(BaseModel):
    query_type: Literal["textual", "calculation", "hybrid", "chitchat", "blocked"]
    chitchat_response: Optional[str] = Field(default=None)
    blocked_response: Optional[str] = Field(default=None)
    tasks: List[Task] = Field(default_factory=list)
    required_evidence_types: List[str] = Field(default_factory=list)
    candidate_document_ids: List[str] = Field(default_factory=list)
    calculation_requirements: Optional[CalculationRequest] = None
    comparison_required: bool = False
    conflict_check_required: bool = False

    @model_validator(mode="before")
    @classmethod
    def validate_requirements_presence(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
            
        # Normalize tasks from List[str] to List[Task]
        tasks = data.get("tasks")
        if isinstance(tasks, list):
            normalized_tasks = []
            for idx, task in enumerate(tasks):
                if isinstance(task, str):
                    normalized_tasks.append({
                        "task_id": f"task_{idx+1}",
                        "description": task,
                        "is_required": True
                    })
                else:
                    normalized_tasks.append(task)
            data["tasks"] = normalized_tasks

        qtype = data.get("query_type")
        calc_req = data.get("calculation_requirements")
        
        if qtype == "chitchat":
            if not data.get("chitchat_response"):
                raise ValueError("Query type 'chitchat' requires a 'chitchat_response'.")
            return data
            
        if qtype == "blocked":
            if not data.get("blocked_response"):
                raise ValueError("Query type 'blocked' requires a 'blocked_response'.")
            return data

        if qtype in {"calculation", "hybrid"}:
            if calc_req is None:
                raise ValueError(f"Query type '{qtype}' requires 'calculation_requirements'.")
            if isinstance(calc_req, dict) and not calc_req:
                raise ValueError("Calculation requirements cannot be empty.")
            
            # Explicitly normalize legacy aliases from other interns' tests (e.g. SUM/AVERAGE/MIN_MAX)
            if isinstance(calc_req, dict):
                op = calc_req.get("operation")
                if op in {"SUM", "AVERAGE", "MIN_MAX"}:
                    if op == "SUM":
                        calc_req["operation"] = "sum_column"
                    elif op == "AVERAGE":
                        calc_req["operation"] = "average_column"
                    elif op == "MIN_MAX":
                        calc_req["operation"] = "min_max_column"
                    
                    if "file_id" not in calc_req or not calc_req["file_id"]:
                        cand_ids = data.get("candidate_document_ids")
                        if cand_ids and isinstance(cand_ids, list) and len(cand_ids) > 0:
                            calc_req["file_id"] = cand_ids[0]
                        else:
                            raise ValueError("Calculation requirements must include a file_id, or candidate_document_ids must not be empty.")
        elif qtype == "textual":
            if calc_req is not None:
                raise ValueError("Calculation requirements must be null for textual queries.")
            
        return data

class EvidencePacket(BaseModel):
    evidence_id: str
    document_id: str
    user_file_id: str = ""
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
    completed_task_ids: List[str] = Field(default_factory=list)

    @field_validator("citations", "confirmed_findings", "calculated_findings", "conflicting_sources", "partial_answers", "missing_evidence", mode="before")
    @classmethod
    def coerce_to_strings(cls, v: Any) -> Any:
        import json
        if not isinstance(v, list):
            return v
        
        import re
        result = []
        for item in v:
            if isinstance(item, str):
                item_str = item.strip()
                if item_str.startswith("{") and item_str.endswith("}"):
                    try:
                        item = json.loads(item_str)
                    except json.JSONDecodeError:
                        # Fallback: try to regex extract "citation": "..."
                        match = re.search(r'"citation"\s*:\s*"([^"]+)"', item_str)
                        if match:
                            result.append(match.group(1))
                            continue
                        
            if isinstance(item, str):
                result.append(item)
            elif isinstance(item, dict):
                # Try to extract the most meaningful string field
                if "citation" in item:
                    result.append(str(item["citation"]))
                elif "text" in item:
                    result.append(str(item["text"]))
                elif "value" in item:
                    result.append(str(item["value"]))
                else:
                    # Fallback to json dump
                    result.append(json.dumps(item))
            else:
                result.append(str(item))
        return result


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



class ValidationResult(BaseModel):
    passed: bool
    failure_reasons: List[str] = Field(default_factory=list)


