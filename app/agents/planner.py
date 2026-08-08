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
    Invokes the LLM to generate a plan.

    Parameters
    ----------
    question : str
        The raw question from the user.
    authorized_manifest : List[str]
        A list of file IDs this user is currently authorized to access.
    user_id : str
        The current user ID.
    session_id : str
        The current session ID.
    llm_call_count : int
        Current LLM call count (already incremented by graph.py).
    chat_history : List[Dict[str, str]], optional
        Sliding window of recent chat messages.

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
        f"{history_text}"
        f"User question: {question}"
    )

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    logger.debug("Planner LLM call #%d | question=%r", llm_call_count, question[:80])

    try:
        llm_with_structure = llm.with_structured_output(PlannerOutput)
        plan = llm_with_structure.invoke(messages)
        
        # We need to sanitise the plan (e.g. invalid document IDs)
        plan_dict = plan.model_dump()
        plan_dict = _sanitise_plan(plan_dict, authorized_manifest)
        plan = PlannerOutput(**plan_dict)
    except Exception as exc:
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


def _build_schema_context(user_id: str, session_id: str, authorized_manifest: List[str]) -> str:
    """
    Fetches the schema of authorized tables to inject into the planner's context,
    thereby preventing the LLM from hallucinating column names.
    """
    try:
        from app.storage.tabular_repository import list_authorized_tables
        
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
                    
                schema_lines.append(f"- File ID: {file_id}")
                found_any = True
                for table in tables:
                    col_names = [col.name for col in table.columns]
                    # Edge Case Safety: Truncate massive schemas to prevent LLM context overflow
                    if len(col_names) > 50:
                        omitted = len(col_names) - 50
                        col_names = col_names[:50]
                        col_names.append(f"... (and {omitted} more columns)")
                        
                    schema_lines.append(f"  - Table ID: {table.table_id} (Sheet: {table.sheet_name})")
                    schema_lines.append(f"    - Columns: {col_names}")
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
    Searches all authorized documents with a single generic task.
    """
    from app.contracts import Task
    logger.warning("Using fallback planner plan for question: %r", question[:80])
    return PlannerOutput(
        query_type="textual",
        tasks=[Task(
            task_id="T_FALLBACK",
            description="Answer the user question using all available documents.",
            is_required=True
        )],
        required_evidence_types=["text"],
        candidate_document_ids=list(authorized_manifest),
        calculation_requirements=None,
        comparison_required=False,
        conflict_check_required=False,
    )
