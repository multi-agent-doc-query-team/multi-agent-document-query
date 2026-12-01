"""
app/agents/synthesis_agent.py

Agent 4: Evidence Synthesis
Owner: Intern 7

Combines evidence packets from Document Agent (Agent 2) and calculation packets
from Tabular Agent (Agent 3) into a unified, schema-validated FinalAnswer.

Enforces:
  - Strict evidence grounding (all claims backed by citations)
  - Immutable evidence-ID allowlist: only whitelisted evidence IDs are passed to LLM
  - Clear separation of textual evidence vs calculated findings
  - Highlighting conflicting sources or missing evidence
"""

from __future__ import annotations

import json
import logging
from typing import List, Optional, Set, Dict, Any
from pathlib import Path

from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import ValidationError

from app.config import settings
from app.contracts import (
    CalculationPacket,
    EvidencePacket,
    FinalAnswer,
    PlannerOutput,
)
from app.llm_factory import get_llm

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
_SYSTEM_PROMPT = (_PROMPTS_DIR / "synthesis_prompt.md").read_text(encoding="utf-8")


def _filter_by_allowlist(
    evidence_packets: List[EvidencePacket],
    allowlist: Optional[Set[str]],
) -> List[EvidencePacket]:
    """
    Filter evidence packets to only those whose evidence_id is in the allowlist.
    If allowlist is None (not provided by caller), all packets are passed through.
    If allowlist is an empty set, no packets pass (ABSTAIN will be returned).
    """
    if allowlist is None:
        return evidence_packets
    filtered = [p for p in evidence_packets if p.evidence_id in allowlist]
    rejected = len(evidence_packets) - len(filtered)
    if rejected > 0:
        logger.warning(
            f"Agent 4 (Synthesis): Rejected {rejected} evidence packet(s) not in allowlist."
        )
    return filtered


def _deterministic_synthesis(
    evidence_packets: List[EvidencePacket],
    calculation_packets: List[CalculationPacket],
    planner_output: Optional[PlannerOutput],
) -> FinalAnswer:
    """
    Fallback deterministic synthesis when LLM synthesis fails or is set to deterministic mode.
    """
    confirmed: List[str] = []
    citations: List[str] = []
    calculated: List[str] = []
    missing: List[str] = []
    conflicting: List[str] = []

    for pkt in evidence_packets:
        if pkt.content:
            content_str = pkt.content
            if content_str.strip().startswith("{") and "rows" in content_str:
                try:
                    parsed = json.loads(content_str)
                    if isinstance(parsed, dict) and "rows" in parsed:
                        rows = parsed["rows"]
                        if len(rows) > 0:
                            keys = list(rows[0].keys()) if isinstance(rows[0], dict) else []
                            content_str = f"Dataset sample ({len(rows)} rows, columns: {', '.join(keys[:8])}): {json.dumps(rows[:3])}"
                        else:
                            content_str = "Empty dataset (0 rows)."
                except Exception:
                    pass
            confirmed.append(content_str[:300] + ("..." if len(content_str) > 300 else ""))
        if pkt.citation and pkt.citation not in citations:
            citations.append(pkt.citation)

    for calc in calculation_packets:
        if calc.status == "success":
            inputs_str = str(calc.inputs) if calc.inputs else "None"
            filters_str = str(calc.filters) if calc.filters else "None"
            rows_str = ", ".join(calc.source_rows) if calc.source_rows else "None"
            sheet_str = calc.source_sheet if calc.source_sheet else "N/A"
            
            calc_summary = f"{calc.operation} - {calc.result}"
            if calc.units:
                calc_summary += f" {calc.units}"
            
            calc_summary += f" (Inputs: {inputs_str}, Filters: {filters_str}) [Source: {calc.source_file} - {sheet_str}, Rows: {rows_str}]"
            
            calculated.append(calc_summary)
            if calc.source_file not in citations:
                citations.append(calc.source_file)
        else:
            missing.append(f"Calculation failed: {calc.error_message or 'Unknown error'}")

    task_ids = [t.task_id for t in planner_output.tasks] if (planner_output and planner_output.tasks) else ["T_FALLBACK"]

    if not evidence_packets and not calculation_packets:
        return FinalAnswer(
            decision="ABSTAIN",
            answer_text="No document evidence or tabular calculation results were retrieved for this query.",
            missing_evidence=["No evidence packets received."],
            completed_task_ids=task_ids,
        )

    # ── Deterministic conflict detection ──────────────────────────────────────
    conflict_check_requested = (
        planner_output is not None and planner_output.conflict_check_required
    )
    if conflict_check_requested and len(evidence_packets) >= 2:
        doc_groups: dict = {}
        for pkt in evidence_packets:
            doc_groups.setdefault(pkt.document_id, []).append(pkt)

        if len(doc_groups) >= 2:
            doc_ids = list(doc_groups.keys())
            for i in range(len(doc_ids)):
                for j in range(i + 1, len(doc_ids)):
                    pkt_a = doc_groups[doc_ids[i]][0]
                    pkt_b = doc_groups[doc_ids[j]][0]
                    snippet_a = pkt_a.content[:80].replace("\n", " ").strip()
                    snippet_b = pkt_b.content[:80].replace("\n", " ").strip()
                    conflict_entry = (
                        f"Source 1 ({pkt_a.citation}): \"{snippet_a}...\""
                        f" vs Source 2 ({pkt_b.citation}): \"{snippet_b}...\""
                    )
                    conflicting.append(conflict_entry)

    text_parts = []
    
    # We add a clear header explaining why this format is being used.
    text_parts.append("### ⚠️ AI Service Unavailable")
    text_parts.append("The AI model is currently unavailable (e.g., due to Rate Limit Exceeded).")
    
    if confirmed or calculated:
        text_parts.append("However, I successfully retrieved the necessary evidence and calculations to answer your question. Please try again in a few moments, or switch to a local model to see the final answer!")
    else:
        text_parts.append("Additionally, no evidence was found for your query.")

    answer_text = "\n\n".join(text_parts)
    decision = "PASS" if (confirmed or calculated) else "ABSTAIN"

    return FinalAnswer(
        decision=decision,
        answer_text=answer_text,
        confirmed_findings=confirmed,
        calculated_findings=calculated,
        conflicting_sources=conflicting,
        partial_answers=[],
        missing_evidence=missing,
        citations=citations,
        completed_task_ids=task_ids,
    )


def run_synthesis(
    evidence_packets: Optional[List[EvidencePacket]] = None,
    calculation_packets: Optional[List[CalculationPacket]] = None,
    planner_output: Optional[PlannerOutput] = None,
    llm_call_count: int = 0,
    evidence_id_allowlist: Optional[Set[str]] = None,
    question: str = "",
    chat_history: Optional[List[Dict[str, str]]] = None,
    llm_provider: str = "groq",
) -> FinalAnswer:
    """
    Main entry point for Agent 4 (Evidence Synthesis).
    """
    if evidence_id_allowlist is None:
        logger.error("Agent 4: evidence_id_allowlist is None. Failing open is forbidden in production.")
        return FinalAnswer(
            decision="ABSTAIN",
            answer_text="Security check failed: No evidence allowlist provided to synthesis agent.",
            missing_evidence=["Validation error: evidence allowlist missing."],
        )

    evidence_list = evidence_packets if evidence_packets is not None else []
    if isinstance(evidence_id_allowlist, (set, list)):
        evidence_list = _filter_by_allowlist(evidence_list, set(evidence_id_allowlist))

    calc_list = calculation_packets or []

    if not evidence_list and not calc_list:
        task_ids = [t.task_id for t in planner_output.tasks] if (planner_output and planner_output.tasks) else ["T_FALLBACK"]
        return FinalAnswer(
            decision="ABSTAIN",
            answer_text="I couldn't find any relevant information in the uploaded documents to answer your question.",
            missing_evidence=["No relevant documents or tabular data could be retrieved. (If the AI service is rate-limited, try switching to a local model)"],
            completed_task_ids=task_ids,
        )

    if getattr(settings, "SYNTHESIS_MODE", "llm") == "deterministic":
        logger.info("Synthesis configured for deterministic mode.")
        return _deterministic_synthesis(evidence_list, calc_list, planner_output)

    try:
        llm = get_llm(llm_provider, json_mode=False, temperature=getattr(settings, "SYNTHESIS_TEMPERATURE", 0.0))

        def _clean_content(content_str: str) -> str:
            if content_str.strip().startswith("{") and "rows" in content_str:
                try:
                    parsed = json.loads(content_str)
                    if isinstance(parsed, dict) and "rows" in parsed:
                        rows = parsed["rows"]
                        if len(rows) > 0:
                            keys = list(rows[0].keys()) if isinstance(rows[0], dict) else []
                            subset = rows[:50]
                            json_str = json.dumps(subset)
                            if len(json_str) > 3000:
                                json_str = json_str[:3000] + "... [TRUNCATED]"
                            
                            metadata_str = ""
                            if "columns" in parsed:
                                metadata_str = f" Columns/Curves metadata: {json.dumps(parsed['columns'])}."
                                
                            return f"Dataset with {len(rows)} rows.{metadata_str} Data subset: {json_str}"
                        return "Empty dataset (0 rows)."
                except Exception:
                    pass
            return content_str[:8000]

        evidence_payload = [
            {
                "id": p.evidence_id,
                "document": p.citation,
                "citation": p.citation,
                "content": _clean_content(p.content),
                "relevance": p.relevance_score,
            }
            for p in evidence_list
        ]

        calc_payload = [
            {
                "operation": c.operation,
                "result": c.result if not isinstance(c.result, (dict, list)) else json.dumps(c.result)[:500],
                "units": c.units,
                "source": c.source_file,
                "status": c.status,
            }
            for c in calc_list
        ]

        history_text = ""
        if chat_history:
            history_text = "Recent Conversation History (for context):\n"
            for msg in chat_history:
                role = "User" if msg["role"] == "user" else "System"
                history_text += f"{role}: {msg['content'][:200]}...\n"
            history_text += "\n"

        planned_tasks = [
            {
                "task_id": task.task_id,
                "description": task.description,
                "required": task.is_required,
            }
            for task in (planner_output.tasks if planner_output else [])
        ]

        prompt_input = (
            f"{history_text}"
            f"User Question to Answer: {question}\n\n"
            f"Planned Tasks (copy a task_id into completed_task_ids only when "
            f"the supplied evidence or calculations support it):\n"
            f"{json.dumps(planned_tasks, indent=2)}\n\n"
            f"Evidence Packets:\n{json.dumps(evidence_payload, indent=2)}\n\n"
            f"Calculation Packets:\n{json.dumps(calc_payload, indent=2)}"
        )

        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=prompt_input),
        ]

        llm_with_structure = llm.with_structured_output(FinalAnswer)
        final_answer = llm_with_structure.invoke(messages)
            
        return final_answer

    except Exception as err:
        logger.warning(f"Agent 4 LLM invocation/parsing failed: {err}. Falling back to deterministic synthesis.")
        return _deterministic_synthesis(evidence_list, calc_list, planner_output)
