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
from langchain_groq import ChatGroq
from pydantic import ValidationError

from app.config import settings
from app.contracts import PlannerOutput

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# System prompt
# ─────────────────────────────────────────────────────────────────────────────
_SYSTEM_PROMPT = """You are Agent 1 – Query Planner for a multi-agent document query system.

Your ONLY job is to analyse the user question and produce a structured plan.
You have NO access to document content. You work only with:
  1. The user question.
  2. A list of authorized document IDs available in the current session.

Output STRICT JSON matching this schema (no markdown, no extra keys):
{
  "query_type": "<textual|calculation|hybrid|chitchat>",
  "chitchat_response": "<Only if query_type is chitchat: respond conversationally here>",
  "tasks": [
    {
      "task_id": "<unique task ID, e.g., T1>",
      "description": "<concise English sub-task description>",
      "is_required": true
    }
  ],
  "required_evidence_types": ["<text|table|las|...>"],
  "candidate_document_ids": ["<id from authorized list>"],
  "calculation_requirements": null | {
    "file_id": "<required: ID from authorized list>",
    "operation": "<required: operation name>",
    "table_id": "<optional>",
    "sheet_name": "<optional>",
    "columns": ["<optional list of columns>"],
    "column": "<optional single column>",
    "filters": {"<optional column>": "<value>"},
    "group_column": "<optional>",
    "sum_column": "<optional>",
    "start_row_id": "<optional>",
    "start_column": "<optional>",
    "end_row_id": "<optional>",
    "end_column": "<optional>",
    "depth_start": "<optional>",
    "depth_end": "<optional>",
    "curve": "<optional>"
  },
  "comparison_required": true | false,
  "conflict_check_required": true | false
}

Rules:
- query_type is "textual" if the question needs text evidence only.
- query_type is "calculation" if it needs numeric operations only.
- query_type is "hybrid" if it needs both.
- candidate_document_ids MUST only contain IDs from the authorized list.
  If you are unsure which documents are relevant, return ALL authorized IDs.
- query_type is "chitchat" if the user is just saying hello, giving thanks, or acknowledging a past answer without asking a new question.
- IF query_type is "chitchat", you MUST provide a conversational response in "chitchat_response" and set "tasks" to an empty list [].
- tasks must be a non-empty list of task objects (unless chitchat), each containing a unique 'task_id', a 'description', and 'is_required' (boolean).
- calculation_requirements must be null unless query_type is "calculation" or "hybrid".
- Respond ONLY with valid JSON. No explanation, no markdown fences.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point (called by graph.py → node_planner)
# ─────────────────────────────────────────────────────────────────────────────
def run_planner(
    question: str,
    authorized_manifest: List[str],
    user_id: str,
    session_id: str,
    llm_call_count: int,
    chat_history: List[Dict[str, str]] = None,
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

    schema_context = _build_schema_context(user_id, session_id, authorized_manifest)

    llm = ChatGroq(
        model=settings.GROQ_CHAT_MODEL,
        api_key=settings.GROQ_API_KEY,
        temperature=0,       # deterministic planning
        model_kwargs={"response_format": {"type": "json_object"}},
    )

    history_text = ""
    if chat_history:
        history_text = "Recent Conversation History (for context):\n"
        for msg in chat_history:
            role = "User" if msg["role"] == "user" else "System"
            history_text += f"{role}: {msg['content'][:200]}...\n"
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

    raw_response = llm.invoke(messages)
    raw_text: str = raw_response.content.strip()

    logger.debug("Planner raw response: %s", raw_text[:300])

    # ── Parse and validate ───────────────────────────────────────────────────
    plan_dict: Dict[str, Any] = _parse_json_safely(raw_text)
    plan_dict = _sanitise_plan(plan_dict, authorized_manifest)

    try:
        plan = PlannerOutput(**plan_dict)
    except ValidationError as exc:
        logger.warning("Planner output failed validation; falling back to safe plan. Error: %s", exc)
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
def _parse_json_safely(raw_text: str) -> Dict[str, Any]:
    """
    Attempts to parse the LLM's raw output as JSON.
    Strips optional markdown fences defensively.
    Returns an empty dict on failure (caller will trigger fallback plan).
    """
    # Strip markdown fences if the model added them despite being told not to
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]) if len(lines) > 2 else text

    try:
        result = json.loads(text)
        if isinstance(result, dict):
            return result
        logger.warning("Planner returned non-dict JSON: %s", type(result))
        return {}
    except json.JSONDecodeError as exc:
        logger.warning("Planner returned invalid JSON: %s | error: %s", text[:200], exc)
        return {}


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
