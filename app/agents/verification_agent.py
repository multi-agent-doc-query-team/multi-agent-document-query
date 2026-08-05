"""
app/agents/verification_agent.py

Agent 5: Grounding and Verification
Owner: Intern 7

Evaluates the FinalAnswer produced by Agent 4 (Synthesis) against retrieved
evidence packets, calculation packets, and deterministic validation errors.

Returns a routing decision tuple:
  (decision, retrieval_gap)
  where decision is one of: "PASS" | "REVISE" | "RETRIEVE_MORE" | "ABSTAIN"
"""

from __future__ import annotations

import json
import logging
from typing import List, Literal, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel

from app.config import settings
from app.contracts import CalculationPacket, EvidencePacket, FinalAnswer

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are Agent 5 – Grounding and Verification Agent for an enterprise multi-agent document query system.

Your job is to verify whether the FinalAnswer is fully supported by evidence packets and calculation results, and check for any hallucinations, unauthorized citations, or data gaps.

Output STRICT JSON matching this schema:
{
  "decision": "PASS" | "REVISE" | "RETRIEVE_MORE" | "ABSTAIN",
  "retrieval_gap": null | "<Description of missing evidence for RETRIEVE_MORE>"
}

Rules:
- If the answer text is accurate, well-grounded, and supported by citations, output "PASS".
- If the answer text contains minor formatting issues or needs re-synthesis, output "REVISE".
- If key evidence is missing to answer the user query, output "RETRIEVE_MORE" and specify retrieval_gap.
- If the query cannot be answered or evidence is completely absent, output "ABSTAIN".
"""


class VerificationResult(BaseModel):
    decision: Literal["PASS", "REVISE", "RETRIEVE_MORE", "ABSTAIN"]
    retrieval_gap: Optional[str] = None


def _deterministic_verification(
    final_answer: Optional[FinalAnswer],
    evidence_packets: List[EvidencePacket],
    calculation_packets: List[CalculationPacket],
    errors: List[str],
) -> Tuple[Literal["PASS", "REVISE", "RETRIEVE_MORE", "ABSTAIN"], Optional[str]]:
    """Fallback deterministic verifier when LLM is unavailable."""
    if not final_answer:
        return "ABSTAIN", "No final answer provided for verification."

    if final_answer.decision == "ABSTAIN":
        return "ABSTAIN", None

    if errors:
        # If severe validation errors exist
        return "REVISE", f"Validation errors found: {'; '.join(errors)}"

    if not evidence_packets and not calculation_packets:
        return "ABSTAIN", "No evidence packets or calculation results present."

    # If answer contains confirmed or calculated findings, pass
    if final_answer.confirmed_findings or final_answer.calculated_findings or final_answer.answer_text:
        return "PASS", None

    return "ABSTAIN", None


def run_verification(
    final_answer: Optional[FinalAnswer],
    evidence_packets: List[EvidencePacket],
    calculation_packets: List[CalculationPacket],
    errors: List[str],
    llm_call_count: int,
) -> Tuple[Literal["PASS", "REVISE", "RETRIEVE_MORE", "ABSTAIN"], Optional[str]]:
    """
    Main entry point for Agent 5 (Grounding and Verification).

    Evaluates the FinalAnswer and returns a decision tuple:
    (decision, retrieval_gap)
    """
    if not final_answer:
        logger.warning("Agent 5 (Verification): final_answer is None.")
        return "ABSTAIN", "Missing final answer."

    if final_answer.decision == "ABSTAIN":
        return "ABSTAIN", None

    try:
        llm = ChatOllama(
            model=settings.OLLAMA_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0.0,
        )

        verification_input = {
            "answer_text": final_answer.answer_text,
            "confirmed_findings": final_answer.confirmed_findings,
            "calculated_findings": final_answer.calculated_findings,
            "citations": final_answer.citations,
            "validation_errors": errors,
            "evidence_count": len(evidence_packets),
            "calculation_count": len(calculation_packets),
        }

        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=json.dumps(verification_input, indent=2)),
        ]

        response = llm.invoke(messages)
        raw_text = response.content.strip()

        if raw_text.startswith("```"):
            lines = raw_text.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            raw_text = "\n".join(lines).strip()

        parsed = VerificationResult.model_validate_json(raw_text)
        return parsed.decision, parsed.retrieval_gap

    except Exception as err:
        logger.warning(f"Agent 5 LLM verification failed: {err}. Falling back to deterministic verification.")
        return _deterministic_verification(final_answer, evidence_packets, calculation_packets, errors)
