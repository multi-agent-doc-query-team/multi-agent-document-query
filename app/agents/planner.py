"""
app/agents/planner.py

Agent 1: Query Planner
Owner: Intern 6

Analyses the user's question and produces a schema-validated PlannerOutput.

Hard rules enforced here:
  - candidate_document_ids must be a subset of authorized_manifest.
    Any ID not in the manifest is silently removed BEFORE the plan is returned.
  - If the LLM returns an empty candidate list the plan defaults to ALL
    authorized manifest IDs (uncertainty → search everything).
  - Uploaded document text is NEVER passed to this agent; only the raw
    question string and the list of manifest IDs are sent to the LLM.
    (prompt-injection safety: no document content reaches the planner)
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from app.config import settings
from app.contracts import PlannerOutput, Task
from app.llm_factory import get_llm

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# System prompt
# ─────────────────────────────────────────────────────────────────────────────
from pathlib import Path

_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
_SYSTEM_PROMPT = (_PROMPTS_DIR / "planner_prompt.md").read_text(encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point (called by graph.py → node_planner)
# ─────────────────────────────────────────────────────────────────────────────
def run_planner(
    question: str,
    authorized_manifest: List[str],
    user_id: str,
    session_id: str,
    llm_call_count: int,
    chat_history: Optional[List[Dict[str, str]]] = None,
    llm_provider: str = "groq",
) -> PlannerOutput:
    """
    Calls the local Ollama model and returns a validated PlannerOutput.

    Parameters
    ----------
    question : str
        The raw user question.  Treated as untrusted text after this point.
    authorized_manifest : List[str]
        Immutable list of user_file_id values for the current session.
    user_id : str
        The current user ID.
    session_id : str
        The current session ID.
    llm_call_count : int
        Current LLM call count (already incremented by graph.py).

    Returns
    -------
    PlannerOutput
        A validated plan where candidate_document_ids ⊆ authorized_manifest.
    """
    if not authorized_manifest:
        raise ValueError("authorized_manifest is empty; nothing to plan against.")

    # Temperature 0.0 for deterministic schema matching
    llm = get_llm(llm_provider, json_mode=False, temperature=0.0)

    schema_context = _build_schema_context(user_id, session_id, authorized_manifest)

    history_text = ""
    if chat_history:
        history_text = "Recent Conversation History (for context):\n"
        for msg in chat_history:
            role = "User" if msg["role"] == "user" else "System"
            history_text += f"{role}: {msg['content'][:settings.CHAT_HISTORY_TRUNCATION_LIMIT]}...\n"
        history_text += "\n"

    user_message = (
        f"Authorized document IDs: {json.dumps(authorized_manifest)}\n\n"
        f"{schema_context}\n"
        f"User question: {question}"
    )

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    logger.debug("Planner LLM call #%d | question=%r", llm_call_count, question[:80])

    try:
        # Ask for the JSON schema but defer strict Pydantic validation until
        # after deterministic normalization. Some providers return a valid
        # operation and file while using a harmless column alias (or omitting
        # the canonical field even though the column is explicit in the
        # question). Strict validation before normalization would discard the
        # entire otherwise-grounded plan.
        llm_with_structure = llm.with_structured_output(
            PlannerOutput.model_json_schema()
        )
        raw_plan = llm_with_structure.invoke(messages)
        plan_dict = (
            raw_plan.model_dump()
            if hasattr(raw_plan, "model_dump")
            else dict(raw_plan)
        )
        plan_dict = _normalise_calculation_plan(
            plan_dict,
            question=question,
            schema_context=schema_context,
        )
        plan_dict = _sanitise_plan(plan_dict, authorized_manifest)
        plan = PlannerOutput(**plan_dict)
    except Exception as exc:
        # Provider failures are not malformed plans. Surface them immediately
        # so evaluation can stop without invoking retrieval/synthesis fallbacks.
        if getattr(exc, "status_code", None) in {401, 403, 429} or any(
            token in str(exc).casefold()
            for token in ("rate_limit_exceeded", "tokens per day", "invalid_api_key", "all configured cloud credentials")
        ):
            raise
        logger.warning("Planner structured output failed; falling back to safe plan. Error: %s", exc)
        plan = _fallback_plan(authorized_manifest, question)

    logger.info(
        "Planner produced plan: type=%s tasks=%d candidates=%d",
        plan.query_type,
        len(plan.tasks),
        len(plan.candidate_document_ids),
    )
    return plan


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────
def _sanitise_plan(plan_dict: Dict[str, Any], authorized_manifest: List[str]) -> Dict[str, Any]:
    """
    Enforces manifest restriction:
      - Removes any candidate_document_ids not in authorized_manifest.
      - If the resulting list is empty, defaults to ALL authorized IDs.
    Also ensures 'tasks' is a non-empty list.
    """
    manifest_set = set(authorized_manifest)

    raw_candidates: List[str] = plan_dict.get("candidate_document_ids") or []
    filtered = [cid for cid in raw_candidates if cid in manifest_set]

    if not filtered:
        # Uncertain or empty → search all authorized documents
        filtered = list(authorized_manifest)

    plan_dict["candidate_document_ids"] = filtered

    # Ensure tasks is a non-empty list
    if not plan_dict.get("tasks"):
        plan_dict["tasks"] = ["Answer the user question using available documents."]

    # Ensure required_evidence_types is a list
    if not plan_dict.get("required_evidence_types"):
        plan_dict["required_evidence_types"] = ["text"]

    return plan_dict


def _normalise_calculation_plan(
    plan_dict: Dict[str, Any],
    *,
    question: str,
    schema_context: str,
) -> Dict[str, Any]:
    """Repair only deterministic, authorization-bounded calculation aliases."""
    calculation = plan_dict.get("calculation_requirements")
    if not isinstance(calculation, dict):
        return plan_dict

    operation = calculation.get("operation")
    if operation not in {"sum_column", "average_column", "min_max_column"}:
        return plan_dict
    if calculation.get("column"):
        return plan_dict

    # Accept common structured-output aliases only for the single-column
    # operations. Remove the alias so CalculationRequest(extra='forbid')
    # remains strict after normalization.
    for alias in ("column_name", "target_column", "metric_column", "sum_column"):
        value = calculation.pop(alias, None)
        if isinstance(value, str) and value.strip():
            calculation["column"] = value.strip()
            return plan_dict

    columns_value = calculation.pop("columns", None)
    if isinstance(columns_value, list) and len(columns_value) == 1:
        value = columns_value[0]
        if isinstance(value, str) and value.strip():
            calculation["column"] = value.strip()
            return plan_dict

    # Last safe repair: select a column only when its authorized schema name is
    # explicitly present in the question and the match is unambiguous.
    authorized_columns: list[str] = []
    for match in re.finditer(r"^\s*- Columns: (\[.*\])\s*$", schema_context, re.MULTILINE):
        try:
            parsed = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        authorized_columns.extend(str(value) for value in parsed if isinstance(value, str))

    folded_question = question.casefold()
    explicit_matches = sorted({
        column
        for column in authorized_columns
        if re.search(rf"(?<!\w){re.escape(column.casefold())}(?!\w)", folded_question)
    })
    if len(explicit_matches) == 1:
        calculation["column"] = explicit_matches[0]

    return plan_dict


def _build_schema_context(user_id: str, session_id: str, authorized_manifest: List[str]) -> str:
    """
    Fetches the schema of authorized tables to inject into the planner's context,
    thereby preventing the LLM from hallucinating column names.
    """
    try:
        from app.storage.tabular_repository import (
            list_authorized_tables,
            load_authorized_table,
        )
        
        schema_lines = ["Available Tabular Data:"]
        found_any = False
        
        for file_id in authorized_manifest:
            try:
                tables = list_authorized_tables(
                    user_id=user_id,
                    session_id=session_id,
                    user_file_id=file_id
                )
                if not tables:
                    continue
                    
                schema_lines.append(
                    f"- File ID: {file_id} (Filename: {tables[0].filename})"
                )
                found_any = True
                for table in tables:
                    col_names = [col.name for col in table.columns]
                    # Edge Case Safety: Truncate massive schemas to prevent LLM context overflow
                    if len(col_names) > 50:
                        omitted = len(col_names) - 50
                        col_names = col_names[:50]
                        col_names.append(f"... (and {omitted} more columns)")
                        
                    schema_lines.append(f"  - Table ID: {table.table_id} (Sheet: {table.sheet_name})")
                    schema_lines.append(
                        "    - Columns: " + json.dumps(col_names, ensure_ascii=False)
                    )

                    # Percentage-change calculations must reference immutable,
                    # authorized row IDs.  Give the planner a bounded selector
                    # preview instead of asking it to invent identifiers.  The
                    # calculation tool still reloads and validates the complete
                    # table under the active user/session boundary.
                    complete_table = load_authorized_table(
                        user_id=user_id,
                        session_id=session_id,
                        user_file_id=file_id,
                        table_id=table.table_id,
                    )
                    preview_columns = col_names[:12]
                    row_selectors = [
                        {
                            "row_id": str(row.row_id),
                            **{
                                column: row.values.get(column)
                                for column in preview_columns
                            },
                        }
                        for row in complete_table.rows[:25]
                    ]
                    if row_selectors:
                        schema_lines.append(
                            "    - Authorized row selectors (use these exact "
                            "row_id values for percentage change): "
                            + json.dumps(row_selectors, ensure_ascii=False)
                        )
                    if len(complete_table.rows) > len(row_selectors):
                        schema_lines.append(
                            f"    - Row selector preview truncated: "
                            f"{len(complete_table.rows) - len(row_selectors)} additional rows"
                        )
            except Exception as e:
                logger.warning(f"Could not load schema for file {file_id}: {e}")
                
        if found_any:
            return "\n".join(schema_lines)
        return ""
    except Exception as e:
        logger.warning(f"Failed to build schema context: {e}")
        return ""


def _fallback_plan(authorized_manifest: List[str], question: str) -> PlannerOutput:
    """
    Returns a safe default plan when the LLM output cannot be validated.
    Searches all authorized documents with the original user question. Using
    the exact question is both safer and more relevant than a generic fallback
    sentence, while the immutable manifest still bounds the search scope.
    """
    from app.contracts import Task
    logger.warning("Using fallback planner plan for question: %r", question[:80])
    return PlannerOutput(
        query_type="textual",
        tasks=[Task(
            task_id="T_FALLBACK",
            description=question.strip(),
            is_required=True
        )],
        required_evidence_types=["text"],
        candidate_document_ids=list(authorized_manifest),
        calculation_requirements=None,
        comparison_required=any(
            term in question.casefold()
            for term in ("compare", "difference", "both", "conflict")
        ),
        conflict_check_required="conflict" in question.casefold(),
    )
