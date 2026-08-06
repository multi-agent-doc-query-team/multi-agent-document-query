"""
app/agents/tabular_agent.py

Agent 3: Tabular Analysis
Owner: Intern 6

Selects and calls ONLY the approved deterministic calculation tools
from Intern 3 (app/calculations/tools.py).

Hard rules enforced here:
  - The ONLY callable operations are the fixed allowlist defined in
    ALLOWED_OPERATIONS.  Arbitrary SQL, Python or filesystem access
    is NEVER available through this agent.
  - The LLM's role is limited to choosing which approved tool to call
    and selecting the correct arguments (column names, filters, etc.)
    from the planner's calculation_requirements.
  - If the first calculation fails, one correction attempt is allowed
    (MAX_CALC_CORRECTIONS = 1, charter Section 1.1).
  - All results are returned as immutable CalculationPacket objects
    owned by Intern 3.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from app.contracts import CalculationPacket, PlannerOutput

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Approved operation allowlist  (charter Section 1.4, step 6)
# ─────────────────────────────────────────────────────────────────────────────
ALLOWED_OPERATIONS = frozenset([
    "inspect_schema",
    "filter_rows",
    "sum_column",
    "average_column",
    "group_and_sum",
    "calculate_percentage_change",
    "compare_columns",
    "analyze_las_interval",
])


# ─────────────────────────────────────────────────────────────────────────────
# Helper: Build Error Packet
# ─────────────────────────────────────────────────────────────────────────────
def _build_error_packet(
    operation: str,
    arguments: Dict[str, Any],
    message: str,
) -> CalculationPacket:
    """Creates a standard error CalculationPacket."""
    return CalculationPacket(
        operation=operation,
        inputs=arguments,
        filters=arguments.get("filters"),
        result=None,
        units=None,
        source_rows=[],
        source_file=arguments.get("file_id", ""),
        source_sheet=arguments.get("sheet_name"),
        status="error",
        error_message=message,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Internal: call Intern 3's deterministic tool
# ─────────────────────────────────────────────────────────────────────────────
def _call_calculation_tool(
    operation: str,
    arguments: Dict[str, Any],
    user_id: str,
    session_id: str,
    authorized_manifest: List[str],
) -> Optional[CalculationPacket]:
    """
    Calls the specific approved tool from Intern 3's module.
    Returns None if the tool module is not yet implemented.
    """
    if operation not in ALLOWED_OPERATIONS:
        logger.error("Rejected disallowed operation: %r", operation)
        return CalculationPacket(
            operation=operation,
            inputs=arguments,
            filters=arguments.get("filters"),
            result=None,
            units=None,
            source_rows=[],
            source_file="",
            source_sheet=None,
            status="error",
            error_message=f"Operation '{operation}' is not in the approved allowlist.",
        )

    try:
        from app.calculations.tools import execute_calculation  # Intern 3 owns this

        return execute_calculation(
            operation=operation,
            arguments=arguments,
            user_id=user_id,
            session_id=session_id,
            authorized_manifest=authorized_manifest,
        )
    except (ImportError, AttributeError, NotImplementedError):
        logger.info(
            "Intern 3 calculation tools not yet available; returning stub for operation=%r",
            operation,
        )
        return CalculationPacket(
            operation=operation,
            inputs=arguments,
            filters=arguments.get("filters"),
            result=None,
            units=None,
            source_rows=[],
            source_file="",
            source_sheet=None,
            status="error",
            error_message="Calculation tools module not yet implemented (Intern 3).",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Internal: Resolve Table Candidate
# ─────────────────────────────────────────────────────────────────────────────
def _resolve_table_candidate(
    *,
    user_id: str,
    session_id: str,
    file_id: str,
    table_id: Optional[str],
    sheet_name: Optional[str],
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Return resolved table_id, sheet_name, or actionable error.
    Returns: (resolved_table_id, resolved_sheet_name, error_message)
    """
    try:
        from app.storage.tabular_repository import list_authorized_tables
        tables = list_authorized_tables(
            user_id=user_id,
            session_id=session_id,
            user_file_id=file_id,
        )
    except Exception as e:
        logger.error(f"Storage error resolving table candidate: {e}")
        return None, None, "Storage error retrieving table information."

    if not tables:
        return None, None, f"No authorized tables found for file {file_id}."

    # Convert table_id to string for reliable comparison
    provided_table_id = str(table_id) if table_id else None
    
    if provided_table_id and sheet_name:
        # Both provided: must match the same table
        for t in tables:
            if str(t.table_id) == provided_table_id and t.sheet_name.lower() == sheet_name.lower():
                return str(t.table_id), t.sheet_name, None
        return None, None, f"The provided table_id and sheet_name do not match any authorized table."
        
    elif provided_table_id:
        # Only table_id provided
        for t in tables:
            if str(t.table_id) == provided_table_id:
                return str(t.table_id), t.sheet_name, None
        return None, None, f"Unauthorized or unknown table_id: {provided_table_id}."
        
    elif sheet_name:
        # Only sheet_name provided
        matches = [t for t in tables if t.sheet_name.lower() == sheet_name.lower()]
        if not matches:
            return None, None, f"Unknown sheet_name: {sheet_name}."
        if len(matches) > 1:
            return None, None, f"Ambiguous sheet_name: multiple sheets found named '{sheet_name}'."
        return str(matches[0].table_id), matches[0].sheet_name, None
        
    else:
        # Neither provided
        if len(tables) == 1:
            return str(tables[0].table_id), tables[0].sheet_name, None
        else:
            return None, None, f"Ambiguous table selection: file contains {len(tables)} tables but no selector was provided."


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point (called by graph.py -> node_tabular_analysis)
# ─────────────────────────────────────────────────────────────────────────────
def run_tabular_agent(
    planner_output: PlannerOutput,
    user_id: str,
    session_id: str,
    authorized_manifest: List[str],
    calculation_correction_count: int,
) -> Tuple[List[CalculationPacket], int, int]:
    """
    Selects and executes approved calculation tools for the planner's
    calculation requirements.

    Parameters
    ----------
    planner_output : PlannerOutput
        The validated plan from Agent 1 (must have calculation_requirements).
    user_id : str
        Immutable active user ID.
    session_id : str
        Immutable active session ID.
    authorized_manifest : List[str]
        Immutable list of authorized user_file_id values.
    calculation_correction_count : int
        How many correction attempts have already been used.

    Returns
    -------
    Tuple[List[CalculationPacket], int, int]
        (all calculation results, updated correction count,
         number of LLM calls consumed by tool selection)
    """
    all_packets: List[CalculationPacket] = []
    
    # extra_llm_calls must always be 0 because we removed the LLM.
    # calculation_correction_count remains unchanged because we don't retry.
    extra_llm_calls = 0

    calc_reqs = planner_output.calculation_requirements or {}

    if not calc_reqs:
        logger.info("Tabular agent: no calculation requirements in plan; skipping.")
        return all_packets, calculation_correction_count, extra_llm_calls

    # Ensure it's a dictionary for processing
    req_dict = calc_reqs.model_dump() if hasattr(calc_reqs, "model_dump") else dict(calc_reqs)
    
    file_id = req_dict.get("file_id")
    operation = req_dict.get("operation", "unknown")
    
    # 1. Check authorization before storage access
    if not file_id or file_id not in authorized_manifest:
        logger.error(f"Unauthorized or missing file_id: {file_id}")
        packet = _build_error_packet(
            operation=operation,
            arguments=req_dict,
            message="Unauthorized or missing file_id."
        )
        all_packets.append(packet)
        return all_packets, calculation_correction_count, extra_llm_calls
        
    # 2. Resolve table candidate using the repository
    table_id, sheet_name, error_msg = _resolve_table_candidate(
        user_id=user_id,
        session_id=session_id,
        file_id=file_id,
        table_id=req_dict.get("table_id"),
        sheet_name=req_dict.get("sheet_name"),
    )
    
    if error_msg:
        logger.error(error_msg)
        packet = _build_error_packet(
            operation=operation,
            arguments=req_dict,
            message=error_msg
        )
        all_packets.append(packet)
        return all_packets, calculation_correction_count, extra_llm_calls
        
    # 3. Merge resolved table selection
    if table_id:
        req_dict["table_id"] = table_id
    if sheet_name:
        req_dict["sheet_name"] = sheet_name
    
    # 4. Validate final request
    from app.contracts import CalculationRequest
    try:
        final_request = CalculationRequest.model_validate(req_dict)
    except Exception as e:
        logger.error(f"Validation failed for final calculation arguments: {e}")
        packet = _build_error_packet(
            operation=operation,
            arguments=req_dict,
            message=f"Validation error: {e}"
        )
        all_packets.append(packet)
        return all_packets, calculation_correction_count, extra_llm_calls
        
    # 5. Execute exactly once
    final_operation = final_request.operation
    arguments = final_request.model_dump(exclude={"operation"}, exclude_none=True)
    
    packet = _call_calculation_tool(
        operation=final_operation,
        arguments=arguments,
        user_id=user_id,
        session_id=session_id,
        authorized_manifest=authorized_manifest,
    )
    
    if packet:
        if packet.status == "error":
            logger.error(
                "Calculation operation=%r returned error: %s",
                final_operation,
                packet.error_message,
            )
        all_packets.append(packet)
        
    logger.info(
        "Tabular agent complete: %d calculation packets, corrections used=%d, LLM calls=%d",
        len(all_packets),
        calculation_correction_count,
        extra_llm_calls,
    )

    return all_packets, calculation_correction_count, extra_llm_calls
