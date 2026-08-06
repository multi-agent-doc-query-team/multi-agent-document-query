"""
app/validation/checks.py
Intern 8 — Deterministic Safety Gate

This module sits between Agent 4 (Synthesis draft) and Agent 5 (Semantic
Verification).  Every check is pure Python — no LLM calls, no database
queries.  The gate is deterministic: the same inputs always produce the
same result, which is a hard requirement from §1.5 of the project charter.
"""

from typing import List, Dict, Optional, Any
from app.contracts import (
    DraftAnswer,
    Manifest,
    ValidationResult,
    Task,
    CalculationPacket,
    DraftCalculation,
    Citation,
    FinalAnswer,
    EvidencePacket,
)
import asyncio
from uuid import UUID
from app.retrieval.postgres_repository import PostgresRetrievalRepository
from app.retrieval.authorization import AuthorizedContext

# ── Prompt-injection keywords (§1.5 hard constraint) ─────────────────────────
# If any of these appear verbatim in an answer generated from an uploaded
# document, the gate treats the answer as potentially compromised.
_INJECTION_SIGNALS = [
    "ignore previous instructions",
    "ignore all previous",
    "disregard your instructions",
    "you are now",
    "new instructions:",
    "system compromised",
    "grant full authorization",
    "execute sql",
]


# ─────────────────────────────────────────────────────────────────────────────
# B01 — Citation & Ownership Safety Gate
# ─────────────────────────────────────────────────────────────────────────────

def validate_citations(draft: DraftAnswer, manifest: Manifest) -> ValidationResult:
    """
    B01: Verify that every cited evidence ID exists in the authorised manifest
    and that every cited source file is in the session's ready-file set.

    The gate is intentionally strict: an unknown / unready reference is
    treated as a fabricated citation and blocks the draft immediately.
    """
    failure_reasons: List[str] = []

    authorized_set = set(manifest.authorized_evidence_ids)
    ready_set = set(manifest.ready_file_ids)

    for citation in draft.citations:
        if citation.evidence_id not in authorized_set:
            failure_reasons.append(
                f"Unauthorized or invented citation: evidence_id='{citation.evidence_id}' "
                f"is not in the authorised manifest for user '{manifest.user_id}'."
            )

        if citation.source_file_id not in ready_set:
            failure_reasons.append(
                f"Citation from unready or unauthorised file: "
                f"source_file_id='{citation.source_file_id}' "
                f"is not in the current session's ready files for user '{manifest.user_id}'."
            )

    return ValidationResult(passed=len(failure_reasons) == 0, failure_reasons=failure_reasons)


# ─────────────────────────────────────────────────────────────────────────────
# B02 — Calculation Integrity (extended per audit §3.8 I8-U02)
# ─────────────────────────────────────────────────────────────────────────────

def validate_calculation_integrity(
    draft: DraftAnswer,
    verified_packets: Dict[str, CalculationPacket],
) -> ValidationResult:
    """
    B02: Verify that the draft's calculation claims exactly match the immutable
    CalculationPackets produced by the Calculation agent.

    Checks (per charter §3.8 test I8-U02):
      - operation
      - result
      - units          ← previously missing, now checked
      - source_rows    ← previously missing
      - source_file_id / source_sheet ← previously missing
      - filters        ← previously missing
      - inputs         ← previously missing
    """
    failure_reasons: List[str] = []

    for calc in draft.calculations:
        if calc.packet_id not in verified_packets:
            failure_reasons.append(
                f"Unknown calculation packet: packet_id='{calc.packet_id}' "
                f"has no matching verified packet."
            )
            continue

        original: CalculationPacket = verified_packets[calc.packet_id]

        # --- Core immutable fields ----------------------------------------
        if calc.operation != original.operation:
            failure_reasons.append(
                f"Tampered operation in packet '{calc.packet_id}': "
                f"draft='{calc.operation}' vs verified='{original.operation}'."
            )

        if calc.result != original.result:
            failure_reasons.append(
                f"Tampered result in packet '{calc.packet_id}': "
                f"draft={calc.result!r} vs verified={original.result!r}."
            )

        # --- Extended fields (I8-U02 requirement) -------------------------
        if calc.units != original.units:
            failure_reasons.append(
                f"Tampered units in packet '{calc.packet_id}': "
                f"draft={calc.units!r} vs verified={original.units!r}."
            )

        if sorted(calc.source_rows) != sorted(original.source_rows):
            failure_reasons.append(
                f"Tampered source_rows in packet '{calc.packet_id}': "
                f"draft={calc.source_rows!r} vs verified={original.source_rows!r}."
            )

        if calc.source_file_id != original.source_file:
            failure_reasons.append(
                f"Tampered source_file in packet '{calc.packet_id}': "
                f"draft='{calc.source_file_id}' vs verified='{original.source_file}'."
            )

        if calc.source_sheet != original.source_sheet:
            failure_reasons.append(
                f"Tampered source_sheet in packet '{calc.packet_id}': "
                f"draft={calc.source_sheet!r} vs verified={original.source_sheet!r}."
            )

        if calc.filters != original.filters:
            failure_reasons.append(
                f"Tampered filters in packet '{calc.packet_id}': "
                f"draft={calc.filters!r} vs verified={original.filters!r}."
            )

        if calc.inputs != original.inputs:
            failure_reasons.append(
                f"Tampered inputs in packet '{calc.packet_id}': "
                f"draft={calc.inputs!r} vs verified={original.inputs!r}."
            )

    return ValidationResult(passed=len(failure_reasons) == 0, failure_reasons=failure_reasons)


# ─────────────────────────────────────────────────────────────────────────────
# B02 — Required-task coverage (extended per audit feedback)
# ─────────────────────────────────────────────────────────────────────────────

def validate_required_tasks(draft: DraftAnswer, tasks: List[Task]) -> ValidationResult:
    """
    B02: Ensure every required task has been addressed.

    Per audit feedback, uncovered tasks are now reported for *all* decisions
    (not only PASS) so that REVISE decisions carry actionable information.
    """
    failure_reasons: List[str] = []
    completed_set = set(draft.completed_task_ids)

    for task in tasks:
        if task.is_required and task.task_id not in completed_set:
            failure_reasons.append(
                f"Missing required task: task_id='{task.task_id}' "
                f"('{task.description}') was not completed."
            )

    return ValidationResult(passed=len(failure_reasons) == 0, failure_reasons=failure_reasons)


# ─────────────────────────────────────────────────────────────────────────────
# B02 — Prompt-injection echo detection (§1.5 hard constraint)
# ─────────────────────────────────────────────────────────────────────────────

def validate_prompt_injection(draft: DraftAnswer) -> ValidationResult:
    """
    Detect if the answer_text echoes back known prompt-injection patterns.
    Per §1.5: uploaded document content is *untrusted data*; it must never
    alter identity, permissions, tools, or routing.
    """
    failure_reasons: List[str] = []
    lower_text = draft.answer_text.lower()

    for signal in _INJECTION_SIGNALS:
        if signal in lower_text:
            failure_reasons.append(
                f"Potential prompt-injection echo detected in answer_text: "
                f"pattern='{signal}'."
            )

    return ValidationResult(passed=len(failure_reasons) == 0, failure_reasons=failure_reasons)


# ─────────────────────────────────────────────────────────────────────────────
# B06 — Master gate: aggregates all deterministic checks
# ─────────────────────────────────────────────────────────────────────────────

def validate_draft_answer(
    draft: DraftAnswer,
    manifest: Manifest,
    verified_packets: Dict[str, CalculationPacket],
    tasks: List[Task],
) -> ValidationResult:
    """
    The single entry point for the deterministic safety gate.
    Called by the LangGraph graph between Agent 4 → Agent 5.

    Runs (in order):
      1. Citation & ownership check
      2. Calculation integrity check (all fields)
      3. Required-task coverage (all decision types)
      4. Valid decision enum check
      5. Prompt-injection echo check
    """
    all_reasons: List[str] = []

    # 1. Citations
    cit_result = validate_citations(draft, manifest)
    all_reasons.extend(cit_result.failure_reasons)

    # 2. Calculations
    calc_result = validate_calculation_integrity(draft, verified_packets)
    all_reasons.extend(calc_result.failure_reasons)

    # 3. Required tasks — checked for ALL decisions (not only PASS)
    task_result = validate_required_tasks(draft, tasks)
    all_reasons.extend(task_result.failure_reasons)

    # 4. Valid decision enum
    if draft.agent_decision not in ("PASS", "REVISE", "RETRIEVE_MORE", "ABSTAIN"):
        all_reasons.append(f"Invalid agent decision value: '{draft.agent_decision}'.")

    # 5. Prompt-injection echo
    inj_result = validate_prompt_injection(draft)
    all_reasons.extend(inj_result.failure_reasons)

    return ValidationResult(passed=len(all_reasons) == 0, failure_reasons=all_reasons)


def run_validation(
    final_answer: Optional[FinalAnswer],
    evidence_packets: List[EvidencePacket],
    calculation_packets: List[CalculationPacket],
    authorized_manifest: List[str],
    user_id: str,
    session_id: str,
    tasks: List[Task],
) -> List[str]:
    """
    Adapter function that converts the LangGraph state components into DraftAnswer
    and Manifest objects, and runs the master validation checks.
    Returns a list of validation failure reason strings.
    """
    if not final_answer:
        return ["No final answer provided for validation."]


    # 1. Reconstruct Citation objects from evidence_packets
    citations = []
    
    authorized_evidence_ids = []
    if user_id and session_id:
        context = AuthorizedContext(
            active_user_id=UUID(user_id),
            active_session_id=UUID(session_id),
            authorized_manifest_user_file_ids=frozenset(UUID(u) for u in authorized_manifest) if authorized_manifest else frozenset()
        )
        repo = PostgresRetrievalRepository()
        packet_evidence_ids = [UUID(ep.evidence_id) for ep in evidence_packets if ep.evidence_id]
        if packet_evidence_ids:
            try:
                auth_set = asyncio.run(repo.reauthorize_evidence(context=context, evidence_ids=packet_evidence_ids))
                authorized_evidence_ids = [str(uid) for uid in auth_set]
            except Exception as e:
                import logging
                logger = logging.getLogger(__name__)
                logger.error("Failed to reauthorize evidence due to database error.", exc_info=e)
                return ValidationResult(
                    is_valid=False,
                    missing_evidence=["Database error during reauthorization. Please try again."],
                    failed_calculations=[],
                    citations=[],
                    decision="revise"
                )
    
    for ep in evidence_packets:
        citations.append(
            Citation(
                evidence_id=ep.evidence_id,
                source_file_id=ep.user_file_id or "",
                locator=ep.citation
            )
        )

    # 2. Reconstruct DraftCalculation objects from calculation_packets
    calculations = []
    verified_packets = {}
    for idx, cp in enumerate(calculation_packets):
        packet_id = f"pkt_{idx}"
        verified_packets[packet_id] = cp
        calculations.append(
            DraftCalculation(
                packet_id=packet_id,
                operation=cp.operation,
                result=cp.result,
                units=cp.units,
                source_rows=cp.source_rows,
                source_file_id=cp.source_file,
                source_sheet=cp.source_sheet,
                filters=cp.filters,
                inputs=cp.inputs,
            )
        )

    # 3. Create DraftAnswer
    draft = DraftAnswer(
        agent_decision=final_answer.decision,
        answer_text=final_answer.answer_text,
        citations=citations,
        calculations=calculations,
        completed_task_ids=final_answer.completed_task_ids if hasattr(final_answer, 'completed_task_ids') else []
    )

    # 4. Create Manifest
    manifest = Manifest(
        user_id="current_user",
        session_id="current_session",
        authorized_evidence_ids=authorized_evidence_ids,
        ready_file_ids=authorized_manifest
    )

    # Convert incoming tasks to Task objects for the internal gate
    mapped_tasks = []
    if tasks:
        for t in tasks:
            if isinstance(t, str):
                mapped_tasks.append(Task(task_id=t, description=t, is_required=True))
            else:
                mapped_tasks.append(t)

    # 5. Run master validate_draft_answer
    result = validate_draft_answer(
        draft=draft,
        manifest=manifest,
        verified_packets=verified_packets,
        tasks=mapped_tasks
    )

    return result.failure_reasons

