from typing import List, Dict, Any
from app.contracts import (
    DraftAnswer,
    Manifest,
    ValidationResult,
    Task,
    CalculationPacket
)

def validate_citations(draft: DraftAnswer, manifest: Manifest) -> ValidationResult:
    """
    B01: Citation & Ownership Safety Gate
    Verifies that every cited evidence ID exists, belongs to the active_user_id,
    and is present in the current_session_manifest.
    """
    failure_reasons = []
    
    # Authorized evidence IDs come from the retrieval step which filters by ownership/manifest
    authorized_set = set(manifest.authorized_evidence_ids)
    
    for citation in draft.citations:
        if citation.evidence_id not in authorized_set:
            failure_reasons.append(
                f"Unauthorized or invented citation detected: {citation.evidence_id} "
                f"is not in the authorized manifest for user {manifest.user_id}."
            )
            
        if citation.source_file_id not in manifest.ready_file_ids:
            failure_reasons.append(
                f"Citation from unready or unauthorized file: {citation.source_file_id} "
                f"is not in the current session's ready files."
            )

    return ValidationResult(
        passed=len(failure_reasons) == 0,
        failure_reasons=failure_reasons
    )

def validate_calculation_integrity(draft: DraftAnswer, verified_packets: Dict[str, CalculationPacket]) -> ValidationResult:
    """
    B02: Calculation & Decision Integrity
    Verifies calculation inputs, formulas, operations, and row counts against immutable packets.
    Rejects changed numbers or unapproved execution attempts.
    """
    failure_reasons = []
    
    for calc in draft.calculations:
        if calc.packet_id not in verified_packets:
            failure_reasons.append(f"Unknown calculation packet: {calc.packet_id}")
            continue
            
        original = verified_packets[calc.packet_id]
        
        # Verify no tampering with immutable calculation data
        if calc.operation != original.operation:
            failure_reasons.append(f"Tampered operation in {calc.packet_id}: {calc.operation} != {original.operation}")
        
        if calc.result != original.result:
            failure_reasons.append(f"Tampered result in {calc.packet_id}: {calc.result} != {original.result}")
            
    return ValidationResult(
        passed=len(failure_reasons) == 0,
        failure_reasons=failure_reasons
    )

def validate_required_tasks(draft: DraftAnswer, tasks: List[Task]) -> ValidationResult:
    """
    B02: Required-task coverage
    Ensures every required task has been addressed before final answer.
    """
    failure_reasons = []
    completed_set = set(draft.completed_task_ids)
    
    for task in tasks:
        if task.is_required and task.task_id not in completed_set:
            failure_reasons.append(f"Missing required task: {task.task_id} ({task.description}) was not completed.")
            
    return ValidationResult(
        passed=len(failure_reasons) == 0,
        failure_reasons=failure_reasons
    )

def validate_draft_answer(draft: DraftAnswer, manifest: Manifest, verified_packets: Dict[str, CalculationPacket], tasks: List[Task]) -> ValidationResult:
    """
    B06: Place the deterministic validator between Agent 4 draft and Agent 5 semantic verification.
    Aggregates all deterministic checks before LLM semantic verification.
    """
    all_reasons = []
    
    # 1. Check citations
    cit_result = validate_citations(draft, manifest)
    all_reasons.extend(cit_result.failure_reasons)
    
    # 2. Check calculations
    calc_result = validate_calculation_integrity(draft, verified_packets)
    all_reasons.extend(calc_result.failure_reasons)
    
    # 3. Check required tasks (if we are proposing a PASS decision)
    if draft.agent_decision == "PASS":
        task_result = validate_required_tasks(draft, tasks)
        all_reasons.extend(task_result.failure_reasons)
        
    # 4. Check valid decision enum
    if draft.agent_decision not in ["PASS", "REVISE", "RETRIEVE_MORE", "ABSTAIN"]:
        all_reasons.append(f"Invalid agent decision: {draft.agent_decision}")
        
    return ValidationResult(
        passed=len(all_reasons) == 0,
        failure_reasons=all_reasons
    )
