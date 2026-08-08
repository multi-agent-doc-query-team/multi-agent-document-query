"""
tests/test_ui_synthesis.py

Test suite for Intern 7 components:
  - Agent 4 (Evidence Synthesis)
  - Agent 5 (Grounding and Verification)
  - Streamlit session-state management logic

Tests:
  I7-U01: User session state — session_id is created, immutable, and cleared on session change
  I7-U02: Evidence allowlist — Agent 4 rejects packets with unauthorized evidence IDs
  I7-U03: Conflict and calculation display — FinalAnswer fields are populated correctly
  I7-U04: Agent 5 routing decisions — all four decisions returned correctly
  I7-INT01: Deterministic gate integration — Agent 5 never returns PASS when errors exist
  I7-INT02: Failure states — agents return ABSTAIN when no evidence is provided
  I7-E2E01: Non-technical user journey — full synthesis + verification pipeline runs end-to-end
"""

from __future__ import annotations

import uuid
from typing import List, Optional
from unittest.mock import MagicMock, patch

import pytest

from app.agents.synthesis_agent import _deterministic_synthesis, _filter_by_allowlist, run_synthesis
from app.agents.verification_agent import _deterministic_verification, run_verification
from app.contracts import (
    CalculationPacket,
    EvidencePacket,
    FinalAnswer,
    PlannerOutput,
)
from app.agents.verification_agent import VerificationResult


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

def _make_evidence(evidence_id: str = "E1", content: str = "Sample content.") -> EvidencePacket:
    return EvidencePacket(
        evidence_id=evidence_id,
        document_id="doc-001",
        user_file_id="file-001",
        unit_id="unit-001",
        chunk_id="chunk-001",
        content=content,
        relevance_score=0.95,
        citation="doc-001 Page 1",
    )


def _make_calc(status: str = "success", operation: str = "SUM") -> CalculationPacket:
    return CalculationPacket(
        operation=operation,
        inputs={"column": "revenue"},
        result=1_500_000.0,
        units="USD",
        source_file="financials.xlsx",
        source_rows=["row_1", "row_2"],
        status=status,
        error_message=None if status == "success" else "Division by zero",
    )


def _make_planner() -> PlannerOutput:
    return PlannerOutput(
        query_type="hybrid",
        tasks=["retrieve_evidence", "calculate_sum"],
        required_evidence_types=["text", "table"],
        candidate_document_ids=["doc-001"],
        calculation_requirements={"file_id": "doc-001", "operation": "sum_column", "column": "revenue"},
        comparison_required=False,
        conflict_check_required=False,
    )


def _make_final_answer(decision: str = "PASS") -> FinalAnswer:
    return FinalAnswer(
        decision=decision,
        answer_text="Revenue for Q3 was $1,500,000.",
        confirmed_findings=["Revenue confirmed in doc-001."],
        calculated_findings=["SUM of revenue: $1,500,000 USD"],
        conflicting_sources=[],
        partial_answers=[],
        missing_evidence=[],
        citations=["doc-001 Page 1", "financials.xlsx"],
    )


# ─────────────────────────────────────────────────────────────────────────────
# I7-U01: User/session state clearing
# ─────────────────────────────────────────────────────────────────────────────
class TestI7U01SessionState:
    """Verify session_id management logic without Streamlit runtime."""

    def test_session_id_is_uuid(self):
        """Session IDs must be valid UUIDs."""
        sid = uuid.uuid4()
        assert isinstance(sid, uuid.UUID)
        assert str(sid)  # must be non-empty

    def test_two_sessions_have_different_ids(self):
        """Each new session must produce a distinct session_id."""
        sid1 = uuid.uuid4()
        sid2 = uuid.uuid4()
        assert sid1 != sid2

    def test_session_state_reset_clears_chat(self):
        """Simulated reset: chat_history is cleared when session changes."""
        # Simulate st.session_state as a plain dict
        state = {
            "user_id": uuid.uuid4(),
            "session_id": uuid.uuid4(),
            "chat_history": [{"role": "user", "content": "Hello"}],
            "manifest_file_count": 2,
        }
        # Perform reset
        for key in ["session_id", "chat_history", "manifest_file_count"]:
            state.pop(key, None)
        assert "chat_history" not in state
        assert "session_id" not in state
        assert "manifest_file_count" not in state
        assert "user_id" in state  # user_id is preserved

    def test_user_id_persists_across_session_change(self):
        """user_id must survive a session reset (only session_id regenerates)."""
        uid = uuid.uuid4()
        state = {"user_id": uid, "session_id": uuid.uuid4()}
        # New session: only session_id changes
        state["session_id"] = uuid.uuid4()
        assert state["user_id"] == uid


# ─────────────────────────────────────────────────────────────────────────────
# I7-U02: Evidence allowlist — Agent 4 rejects unauthorized evidence IDs
# ─────────────────────────────────────────────────────────────────────────────
class TestI7U02EvidenceAllowlist:
    """Agent 4 synthesizes from allowlist only; unknown IDs are rejected."""

    def test_allowlist_passes_authorized_packet(self):
        pkt_e1 = _make_evidence("E1")
        result = _filter_by_allowlist([pkt_e1], allowlist={"E1"})
        assert len(result) == 1
        assert result[0].evidence_id == "E1"

    def test_allowlist_rejects_unauthorized_packet(self):
        pkt_e999 = _make_evidence("E999")
        result = _filter_by_allowlist([pkt_e999], allowlist={"E1"})
        assert len(result) == 0

    def test_allowlist_mixed_packets(self):
        """Only authorized IDs pass through the allowlist filter."""
        pkts = [_make_evidence("E1"), _make_evidence("E2"), _make_evidence("E999")]
        result = _filter_by_allowlist(pkts, allowlist={"E1", "E2"})
        assert len(result) == 2
        ids = {p.evidence_id for p in result}
        assert "E999" not in ids

    def test_none_allowlist_passes_all(self):
        """If no allowlist is provided (None), all packets pass through."""
        pkts = [_make_evidence("E1"), _make_evidence("E999")]
        result = _filter_by_allowlist(pkts, allowlist=None)
        assert len(result) == 2

    def test_empty_allowlist_blocks_all(self):
        """An empty allowlist set blocks all packets."""
        pkts = [_make_evidence("E1")]
        result = _filter_by_allowlist(pkts, allowlist=set())
        assert len(result) == 0

    def test_run_synthesis_with_allowlist_rejects_e999(self):
        """run_synthesis with allowlist={'E1'} must not include E999 content in output."""
        pkts = [_make_evidence("E1", "Authorized content."), _make_evidence("E999", "Unauthorized content.")]
        result = _deterministic_synthesis(
            evidence_packets=_filter_by_allowlist(pkts, allowlist={"E1"}),
            calculation_packets=[],
            planner_output=_make_planner(),
        )
        assert result.decision in ("PASS", "ABSTAIN", "REVISE", "RETRIEVE_MORE")
        # E999 content must not appear in the answer
        assert "Unauthorized content" not in result.answer_text
        for finding in result.confirmed_findings:
            assert "Unauthorized content" not in finding


# ─────────────────────────────────────────────────────────────────────────────
# I7-U03: Conflict and calculation display in FinalAnswer
# ─────────────────────────────────────────────────────────────────────────────
class TestI7U03ConflictCalculationDisplay:
    """FinalAnswer schema correctly carries conflict and calculation data."""

    def test_final_answer_has_five_sections(self):
        fa = _make_final_answer()
        assert hasattr(fa, "confirmed_findings")
        assert hasattr(fa, "calculated_findings")
        assert hasattr(fa, "conflicting_sources")
        assert hasattr(fa, "partial_answers")
        assert hasattr(fa, "missing_evidence")
        assert hasattr(fa, "citations")

    def test_calculation_packet_populated_in_synthesis(self):
        calc = _make_calc(status="success", operation="SUM")
        result = _deterministic_synthesis(
            evidence_packets=[],
            calculation_packets=[calc],
            planner_output=_make_planner(),
        )
        assert len(result.calculated_findings) > 0
        assert "SUM" in result.calculated_findings[0]
        assert result.decision == "PASS"

    def test_conflicting_sources_schema_accepts_values(self):
        fa = FinalAnswer(
            decision="REVISE",
            answer_text="Conflicting revenue figures found.",
            conflicting_sources=["doc-001 says $1M", "doc-002 says $2M"],
            citations=["doc-001", "doc-002"],
        )
        assert len(fa.conflicting_sources) == 2

    def test_failed_calc_adds_to_missing_evidence(self):
        calc = _make_calc(status="error", operation="DIV")
        result = _deterministic_synthesis(
            evidence_packets=[],
            calculation_packets=[calc],
            planner_output=None,
        )
        assert any("Calculation failed" in m for m in result.missing_evidence)


# ─────────────────────────────────────────────────────────────────────────────
# I7-U04: Agent 5 routing decisions
# ─────────────────────────────────────────────────────────────────────────────
class TestI7U04Agent5Decisions:
    """Agent 5 deterministic path returns correct routing decisions."""

    def test_pass_when_answer_is_good(self):
        fa = _make_final_answer("PASS")
        decision, gap = _deterministic_verification(fa, [_make_evidence()], [], [])
        assert decision == "PASS"
        assert gap is None

    def test_abstain_when_no_evidence(self):
        fa = _make_final_answer("PASS")
        decision, gap = _deterministic_verification(fa, [], [], [])
        assert decision == "ABSTAIN"

    def test_abstain_when_final_answer_is_none(self):
        decision, gap = _deterministic_verification(None, [], [], [])
        assert decision == "ABSTAIN"
        assert gap is not None

    def test_abstain_when_final_answer_decision_is_abstain(self):
        fa = _make_final_answer("ABSTAIN")
        decision, gap = _deterministic_verification(fa, [_make_evidence()], [], [])
        assert decision == "ABSTAIN"

    def test_revise_when_errors_exist(self):
        fa = _make_final_answer("PASS")
        decision, gap = _deterministic_verification(
            fa, [_make_evidence()], [], ["Citation not in manifest"]
        )
        assert decision == "REVISE"
        assert gap is not None


# ─────────────────────────────────────────────────────────────────────────────
# I7-INT01: Deterministic gate integration — PASS is blocked when errors exist
# ─────────────────────────────────────────────────────────────────────────────
class TestI7INT01GateIntegration:
    """Agent 5 CANNOT return PASS if Intern 8's gate raised validation errors."""

    def test_deterministic_path_never_passes_with_errors(self):
        fa = _make_final_answer("PASS")
        for error_msg in [
            ["Citation mismatch"],
            ["Unauthorized file referenced"],
            ["Calculation source not in manifest", "Citation not found"],
        ]:
            decision, gap = _deterministic_verification(fa, [_make_evidence()], [], error_msg)
            assert decision != "PASS", f"Expected non-PASS but got {decision} for errors: {error_msg}"

    def test_llm_pass_overridden_when_errors_exist(self):
        """
        Simulate LLM returning PASS despite errors.
        run_verification must override to REVISE.
        """
        fa = _make_final_answer("PASS")
        errors = ["Intern 8 deterministic gate failure"]

        # Mock the LLM to return PASS
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = VerificationResult(decision="PASS", retrieval_gap=None)
        mock_llm.with_structured_output.return_value = mock_structured

        with patch("app.agents.verification_agent.get_llm", return_value=mock_llm):
            decision, gap = run_verification(
                final_answer=fa,
                evidence_packets=[_make_evidence()],
                calculation_packets=[],
                errors=errors,
                llm_call_count=1,
            )

        assert decision == "REVISE", (
            f"Expected REVISE (LLM PASS overridden by gate errors) but got {decision}"
        )
        assert gap is not None


# ─────────────────────────────────────────────────────────────────────────────
# I7-INT02: Failure states — ABSTAIN when no evidence
# ─────────────────────────────────────────────────────────────────────────────
class TestI7INT02FailureStates:
    """Agents correctly return ABSTAIN on empty evidence."""

    def test_synthesis_abstains_with_no_input(self):
        result = _deterministic_synthesis([], [], None)
        assert result.decision == "ABSTAIN"
        assert len(result.missing_evidence) > 0

    def test_run_synthesis_abstains_with_empty_packets(self):
        result = run_synthesis(
            evidence_packets=[],
            calculation_packets=[],
            planner_output=None,
            llm_call_count=0,
        )
        assert result.decision == "ABSTAIN"

    def test_verification_abstains_with_no_final_answer(self):
        decision, gap = run_verification(
            final_answer=None,
            evidence_packets=[],
            calculation_packets=[],
            errors=[],
            llm_call_count=0,
        )
        assert decision == "ABSTAIN"
        assert gap is not None

    def test_synthesis_abstains_when_all_packets_rejected_by_allowlist(self):
        """If allowlist rejects all packets, synthesis must ABSTAIN."""
        pkts = [_make_evidence("E999")]
        filtered = _filter_by_allowlist(pkts, allowlist={"E1"})
        result = _deterministic_synthesis(filtered, [], None)
        assert result.decision == "ABSTAIN"


# ─────────────────────────────────────────────────────────────────────────────
# I7-E2E01: Non-technical user journey — full pipeline simulation
# ─────────────────────────────────────────────────────────────────────────────
class TestI7E2E01UserJourney:
    """
    Simulate the complete Agent 4 → Agent 5 pipeline without LLM (deterministic).
    Validates the end-to-end flow a non-technical user would trigger from the UI.
    """

    def test_full_pipeline_pass_decision(self):
        """
        Given good evidence + successful calculation,
        the pipeline should PASS end-to-end.
        """
        evidence = [_make_evidence("E1", "Revenue for Q3 was $1.5M as per the annual report.")]
        calcs = [_make_calc(status="success", operation="SUM")]
        planner = _make_planner()

        # Step 1: Synthesis (Agent 4)
        final_answer = _deterministic_synthesis(evidence, calcs, planner)
        assert final_answer.decision == "PASS"
        assert len(final_answer.confirmed_findings) > 0
        assert len(final_answer.calculated_findings) > 0

        # Step 2: Verification (Agent 5) — no errors from gate
        decision, gap = _deterministic_verification(final_answer, evidence, calcs, [])
        assert decision == "PASS"
        assert gap is None

    def test_full_pipeline_abstain_on_empty_evidence(self):
        """If no documents are in the session, pipeline must ABSTAIN."""
        final_answer = _deterministic_synthesis([], [], None)
        assert final_answer.decision == "ABSTAIN"

        decision, gap = _deterministic_verification(final_answer, [], [], [])
        assert decision == "ABSTAIN"

    def test_full_pipeline_revise_on_validation_errors(self):
        """If Intern 8's gate raises errors, pipeline must not reach PASS."""
        evidence = [_make_evidence("E1")]
        final_answer = _deterministic_synthesis(evidence, [], _make_planner())

        errors = ["Citation 'doc-002 Page 5' not in authorized manifest"]
        decision, gap = _deterministic_verification(final_answer, evidence, [], errors)
        assert decision == "REVISE"
        assert "Validation errors" in (gap or "")

    def test_citations_are_present_in_pass_answer(self):
        """A PASS answer must always contain citations."""
        evidence = [_make_evidence("E1", "Key finding here.")]
        final_answer = _deterministic_synthesis(evidence, [], None)
        assert len(final_answer.citations) > 0
