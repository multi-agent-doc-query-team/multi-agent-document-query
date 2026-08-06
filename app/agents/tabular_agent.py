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

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from app.config import settings, MAX_CALC_CORRECTIONS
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
# System prompt for tool selection
# ─────────────────────────────────────────────────────────────────────────────
_TOOL_SELECTION_PROMPT = """You are Agent 3 - Tabular Analysis for a document query system.

Your ONLY job is to select the correct deterministic calculation tool and
its arguments based on the user's calculation requirements.

Available tools (you MUST use exactly one of these):
- inspect_schema: Get column names, types, and sample values
- filter_rows: Filter table rows by condition
- sum_column: Sum values in a numeric column
- average_column: Average values in a numeric column
- group_and_sum: Group by one column, sum another
- calculate_percentage_change: Percentage change between two values
- compare_columns: Compare values across two columns
- analyze_las_interval: Analyse a depth interval in LAS data

Output STRICT JSON with exactly these fields:
{
  "operation": "<one of the tools above>",
  "arguments": {
    "file_id": "<ID of the target document/table>",
    "table_id": "<ID of the specific table in the file, if applicable>",
    "sheet_name": "<name of the sheet, if applicable>",
    "column": "<column name if applicable>",
    "columns": ["<list of columns for comparison, if applicable>"],
    "filters": {"<column>": "<value>"} or null,
    "group_column": "<column to group by>" or null,
    "sum_column": "<column to sum>" or null,
    "start_row_id": "<row_id of the starting value for percentage change>" or null,
    "start_column": "<column name of the starting value>" or null,
    "end_row_id": "<row_id of the ending value for percentage change>" or null,
    "end_column": "<column name of the ending value>" or null,
    "depth_start": <number> or null,
    "depth_end": <number> or null,
    "curve": "<name of LAS curve>" or null
  }
}

Rules:
- Respond ONLY with valid JSON. No explanation, no markdown.
- operation MUST be exactly one of the listed tool names.
- The file_id MUST be chosen from the provided Authorized File IDs.
- Do NOT invent new tools or operations.
- Do NOT write SQL, Python or arbitrary code.
"""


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
# Internal: LLM selects which tool to call
# ─────────────────────────────────────────────────────────────────────────────
def _select_tool(
    calculation_requirements: Dict[str, Any],
    task: str,
    authorized_manifest: List[str],
    locked_file_id: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Uses the LLM to decide which approved tool and arguments to use.
    Falls back to inspect_schema if the LLM returns an invalid selection.

    Returns
    -------
    Tuple[str, Dict[str, Any]]
        (operation_name, arguments_dict)
    """
    # Deterministic fallback: if locked_file_id is provided, or there is only 1 file
    forced_file_id = locked_file_id
    if not forced_file_id and len(authorized_manifest) == 1:
        forced_file_id = authorized_manifest[0]

    llm = ChatOllama(
        model=settings.CHAT_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=0,
        format="json",
    )

    reqs_dump = calculation_requirements.model_dump() if hasattr(calculation_requirements, "model_dump") else calculation_requirements
    
    messages = [
        SystemMessage(content=_TOOL_SELECTION_PROMPT),
        HumanMessage(
            content=(
                f"Task: {task}\n\n"
                f"Authorized File IDs: {json.dumps(authorized_manifest)}\n"
                f"Calculation requirements: {json.dumps(reqs_dump)}\n\n"
                f"Select the appropriate tool and arguments."
            )
        ),
    ]

    response = llm.invoke(messages)
    raw_text = response.content.strip()

    try:
        parsed = json.loads(raw_text)
        operation = parsed.get("operation", "")
        arguments = parsed.get("arguments", {})

        if operation not in ALLOWED_OPERATIONS:
            logger.warning(
                "LLM selected disallowed operation=%r; falling back to inspect_schema",
                operation,
            )
            return "inspect_schema", {}

        if not isinstance(arguments, dict):
            arguments = {}

        # Enforce deterministic locking
        if forced_file_id:
            arguments["file_id"] = forced_file_id
        
        # Verify file_id is in authorized_manifest
        if arguments.get("file_id") not in authorized_manifest:
            logger.warning(f"LLM hallucinated unauthorized file_id {arguments.get('file_id')}")
            return "inspect_schema", {"file_id": authorized_manifest[0] if authorized_manifest else ""}

        arguments["operation"] = operation

        # Validate against the contract
        from app.contracts import validate_calculation_request
        try:
            validate_calculation_request(arguments)
        except Exception as ve:
            logger.warning(f"Validation failed for calculation arguments: {ve}")
            return "inspect_schema", {"file_id": arguments.get("file_id")}

        return operation, arguments

    except (json.JSONDecodeError, AttributeError) as exc:
        logger.warning("LLM tool selection failed (%s); falling back to inspect_schema", exc)
        return "inspect_schema", {"file_id": forced_file_id or (authorized_manifest[0] if authorized_manifest else "")}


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
    current_correction_count = calculation_correction_count
    extra_llm_calls = 0  # counts each _select_tool() LLM call

    calc_reqs = planner_output.calculation_requirements or {}

    if not calc_reqs:
        logger.info("Tabular agent: no calculation requirements in plan; skipping.")
        return all_packets, current_correction_count, 0

    # Use the first calculation-related task (or generic fallback)
    calc_tasks = [t for t in planner_output.tasks if any(
        kw in t.lower() for kw in ("calc", "sum", "average", "total", "percent", "compare", "group", "interval")
    )]
    task_text = calc_tasks[0] if calc_tasks else planner_output.tasks[0] if planner_output.tasks else "Perform calculation"

    logger.info("Tabular agent: selecting tool for task=%r", task_text[:60])

    # ── First attempt ────────────────────────────────────────────────────────
    operation, arguments = _select_tool(
        calculation_requirements=calc_reqs,
        task=task_text,
        authorized_manifest=authorized_manifest,
    )
    extra_llm_calls += 1  # _select_tool makes one LLM call

    packet = _call_calculation_tool(
        operation=operation,
        arguments=arguments,
        user_id=user_id,
        session_id=session_id,
        authorized_manifest=authorized_manifest,
    )

    if packet and packet.status == "error":
        # Agent 3 must not fabricate a fix; simply log and return the error packet.
        logger.error(
            "Calculation operation=%r returned error: %s",
            operation,
            packet.error_message,
        )
        all_packets.append(packet)
    elif packet:
        all_packets.append(packet)

    # ── Correction attempt (if first failed and limit allows) ─────────────
    if (
        packet is not None
        and packet.status == "error"
        and current_correction_count < MAX_CALC_CORRECTIONS
    ):
        current_correction_count += 1
        logger.info(
            "Calculation failed; attempting correction (attempt %d/%d)",
            current_correction_count,
            MAX_CALC_CORRECTIONS,
        )

        # Retry with a slightly different approach: include the error message
        # Convert to dict if it's a Pydantic model
        if hasattr(calc_reqs, "model_dump"):
            retry_reqs = calc_reqs.model_dump()
        else:
            retry_reqs = dict(calc_reqs)
            
        retry_reqs["_previous_error"] = packet.error_message
        
        # Freeze source identities to prevent hallucinating a successful result on a different file
        locked_file_id = arguments.get("file_id")
        locked_fields = ["table_id", "sheet_name", "start_row_id", "start_column", "end_row_id", "end_column", "curve"]
        for field in locked_fields:
            if field in arguments:
                retry_reqs[field] = arguments[field]

        operation2, arguments2 = _select_tool(
            calculation_requirements=retry_reqs,
            task=f"RETRY: {task_text} (previous error: {packet.error_message})",
            authorized_manifest=authorized_manifest,
            locked_file_id=locked_file_id,
        )
        
        # Restore locked fields into arguments2 to ensure LLM didn't overwrite them
        for field in locked_fields:
            if field in arguments:
                arguments2[field] = arguments[field]
                
        extra_llm_calls += 1  # correction attempt is another LLM call

        packet2 = _call_calculation_tool(
            operation=operation2,
            arguments=arguments2,
            user_id=user_id,
            session_id=session_id,
            authorized_manifest=authorized_manifest,
        )

        if packet2 and packet2.status == "error":
            logger.error(
                "Correction operation=%r returned error: %s",
                operation2,
                packet2.error_message,
            )
            all_packets[-1] = packet2
        elif packet2:
            all_packets[-1] = packet2

    logger.info(
        "Tabular agent complete: %d calculation packets, corrections used=%d, LLM calls=%d",
        len(all_packets),
        current_correction_count,
        extra_llm_calls,
    )

    return all_packets, current_correction_count, extra_llm_calls
