"""
app/agents/synthesis_agent.py

Agent 4: Evidence Synthesis
Owner: Intern 7

Combines evidence packets from Document Agent (Agent 2) and calculation packets
from Tabular Agent (Agent 3) into a unified, schema-validated FinalAnswer.

Enforces:
  - Strict evidence grounding (all claims backed by citations)
  - Clear separation of textual evidence vs calculated findings
  - Highlighting conflicting sources or missing evidence
"""

from __future__ import annotations

import json
import logging
from typing import List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import ValidationError

from app.config import settings
from app.contracts import CalculationPacket, EvidencePacket, FinalAnswer, PlannerOutput

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are Agent 4 – Evidence Synthesis Agent for an enterprise multi-agent document query system.

Your job is to synthesize retrieved document evidence and tabular calculation results into a clear, accurate, and fully cited answer.

Output STRICT JSON matching this schema:
{
  "decision": "PASS" | "REVISE" | "RETRIEVE_MORE" | "ABSTAIN",
  "answer_text": "<Detailed synthesis of findings>",
  "confirmed_findings": ["<Finding 1 with citation>", ...],
  "calculated_findings": ["<Calculated result 1>", ...],
  "conflicting_sources": ["<Conflict 1 if any>", ...],
  "partial_answers": ["<Partial answer if incomplete>", ...],
  "missing_evidence": ["<Missing evidence description>", ...],
  "citations": ["<Doc / Unit citation 1>", ...]
}

Rules:
- Include all relevant document citations in the `citations` list.
- If evidence is complete and answers the query, set decision to "PASS".
- If evidence has clear gaps or missing information, set decision to "RETRIEVE_MORE" or "ABSTAIN".
- Do NOT invent facts or citations not present in the provided evidence packets.
"""


def _deterministic_synthesis(
    evidence_packets: List[EvidencePacket],
    calculation_packets: List[CalculationPacket],
    planner_output: Optional[PlannerOutput],
) -> FinalAnswer:
    """Fallback deterministic synthesis when Ollama is unavailable or fails."""
    confirmed: List[str] = []
    citations: List[str] = []
    calculated: List[str] = []
    missing: List[str] = []

    for pkt in evidence_packets:
        if pkt.content:
            confirmed.append(pkt.content[:200] + ("..." if len(pkt.content) > 200 else ""))
        if pkt.citation and pkt.citation not in citations:
            citations.append(pkt.citation)

    for calc in calculation_packets:
        if calc.status == "success":
            calc_summary = f"{calc.operation}: {calc.result} (Source: {calc.source_file})"
            if calc.units:
                calc_summary += f" {calc.units}"
            calculated.append(calc_summary)
            if calc.source_file not in citations:
                citations.append(calc.source_file)
        else:
            missing.append(f"Calculation failed: {calc.error_message or 'Unknown error'}")

    if not evidence_packets and not calculation_packets:
        return FinalAnswer(
            decision="ABSTAIN",
            answer_text="No document evidence or tabular calculation results were retrieved for this query.",
            missing_evidence=["No evidence packets received."],
        )

    # Compose answer text
    text_parts = []
    if confirmed:
        text_parts.append("### Key Evidence Findings:\n" + "\n".join(f"- {c}" for c in confirmed[:5]))
    if calculated:
        text_parts.append("### Calculation Results:\n" + "\n".join(f"- {c}" for c in calculated))

    answer_text = "\n\n".join(text_parts) if text_parts else "Synthesized findings from provided context."

    decision = "PASS" if (confirmed or calculated) else "ABSTAIN"

    return FinalAnswer(
        decision=decision,
        answer_text=answer_text,
        confirmed_findings=confirmed,
        calculated_findings=calculated,
        conflicting_sources=[],
        partial_answers=[],
        missing_evidence=missing,
        citations=citations,
    )


def run_synthesis(
    evidence_packets: List[EvidencePacket],
    calculation_packets: List[CalculationPacket],
    planner_output: Optional[PlannerOutput],
    llm_call_count: int,
) -> FinalAnswer:
    """
    Main entry point for Agent 4 (Evidence Synthesis).

    Synthesizes EvidencePackets and CalculationPackets into a schema-validated
    FinalAnswer object.
    """
    if not evidence_packets and not calculation_packets:
        logger.warning("Agent 4 (Synthesis): Empty evidence and calculation packets.")
        return FinalAnswer(
            decision="ABSTAIN",
            answer_text="No document evidence or tabular calculation results were retrieved for this query.",
            missing_evidence=["No evidence or calculation packets provided."],
        )

    try:
        llm = ChatOllama(
            model=settings.OLLAMA_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0.0,
        )

        evidence_payload = [
            {
                "id": p.evidence_id,
                "document": p.document_id,
                "citation": p.citation,
                "content": p.content,
                "relevance": p.relevance_score,
            }
            for p in evidence_packets
        ]

        calc_payload = [
            {
                "operation": c.operation,
                "result": c.result,
                "units": c.units,
                "source": c.source_file,
                "status": c.status,
            }
            for c in calculation_packets
        ]

        prompt_input = (
            f"Evidence Packets:\n{json.dumps(evidence_payload, indent=2)}\n\n"
            f"Calculation Packets:\n{json.dumps(calc_payload, indent=2)}"
        )

        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=prompt_input),
        ]

        response = llm.invoke(messages)
        raw_text = response.content.strip()

        # Clean JSON markdown fences if present
        if raw_text.startswith("```"):
            lines = raw_text.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            raw_text = "\n".join(lines).strip()

        parsed_json = json.loads(raw_text)
        return FinalAnswer(**parsed_json)

    except (ValidationError, json.JSONDecodeError, Exception) as err:
        logger.warning(f"Agent 4 LLM invocation/parsing failed: {err}. Falling back to deterministic synthesis.")
        return _deterministic_synthesis(evidence_packets, calculation_packets, planner_output)
