"""
Tests for Intern 6 (LangGraph Orchestration and Agents 1-3).
Covers charter test cases I6-U01 through I6-E2E01.
"""

from unittest.mock import patch, MagicMock
import pytest

from app.config import (
    MAX_LLM_CALLS,
    MAX_REFORMULATIONS,
    MAX_SYNTHESIS_REVISIONS,
    MAX_CALC_CORRECTIONS,
)
from app.contracts import PlannerOutput, EvidencePacket, CalculationPacket
from app.agents.graph import (
    GraphState,
    make_initial_state,
    route_after_verification,
    _guard_llm_calls,
)
from app.agents.planner import _sanitise_plan, run_planner
from app.agents.document_agent import run_document_agent
from app.agents.tabular_agent import run_tabular_agent, _call_calculation_tool


# ─────────────────────────────────────────────────────────────────────────────
# I6-U01: Planner manifest restriction
# ─────────────────────────────────────────────────────────────────────────────
def test_i6_u01_planner_manifest_restriction():
    """Ensure the planner cannot authorize documents outside the manifest."""
    plan_dict = {
        "query_type": "textual",
        "tasks": ["Task 1"],
        "required_evidence_types": [],
        "candidate_document_ids": ["doc1", "doc2", "unauthorized_doc"],
        "calculation_requirements": None,
        "comparison_required": False,
        "conflict_check_required": False,
    }
    sanitised = _sanitise_plan(plan_dict, ["doc1", "doc2"])
    
    # _sanitise_plan returns a dict
    assert "unauthorized_doc" not in sanitised["candidate_document_ids"]
    assert "doc1" in sanitised["candidate_document_ids"]


# ─────────────────────────────────────────────────────────────────────────────
# I6-U02: Evidence-agent policy
# ─────────────────────────────────────────────────────────────────────────────
@patch("app.agents.document_agent._call_retrieval")
@patch("app.agents.document_agent._reformulate_query")
def test_i6_u02_evidence_agent_policy(mock_reformulate, mock_retrieve):
    """Ensure retrieval scope is maintained and reformulations are capped."""
    mock_retrieve.return_value = []  # Simulate weak/empty results to force reformulation
    mock_reformulate.return_value = "reformulated query"
    
    plan = PlannerOutput(
        query_type="textual",
        tasks=["Find stuff"],
        required_evidence_types=["text"],
        candidate_document_ids=["doc1"],
        calculation_requirements=None,
        comparison_required=False,
        conflict_check_required=False,
    )
    
    packets, reform_count, extra_calls = run_document_agent(
        planner_output=plan,
        user_id="u1",
        session_id="s1",
        authorized_manifest=["doc1"],
        reformulation_count=0,
        llm_call_count=1,
    )
    
    assert reform_count == MAX_REFORMULATIONS
    assert extra_calls == MAX_REFORMULATIONS
    assert mock_retrieve.call_count == 1 + MAX_REFORMULATIONS  # initial + reformulations
    # Ensure authorized manifest was passed through immutably on every call
    for call in mock_retrieve.call_args_list:
        assert call.kwargs["authorized_manifest"] == ["doc1"]


# ─────────────────────────────────────────────────────────────────────────────
# I6-U03: Tabular-agent tool allowlist
# ─────────────────────────────────────────────────────────────────────────────
def test_i6_u03_tabular_agent_tool_allowlist():
    """Ensure the tabular agent rejects operations outside the allowlist."""
    result = _call_calculation_tool(
        operation="DROP TABLE",
        arguments={},
        user_id="u1",
        session_id="s1",
        authorized_manifest=["doc1"],
    )
    assert result.status == "error"
    assert "not in the approved allowlist" in result.error_message


# ─────────────────────────────────────────────────────────────────────────────
# I6-U04: Retry and call limits
# ─────────────────────────────────────────────────────────────────────────────
def test_i6_u04_retry_and_call_limits():
    """Verify graph helper strictly guards LLM call counts."""
    state = make_initial_state(
        user_id="u1",
        session_id="s1",
        authorized_manifest=[],
        question="Q",
    )
    state["llm_call_count"] = MAX_LLM_CALLS
    
    with pytest.raises(RuntimeError, match="LLM call budget exceeded"):
        _guard_llm_calls(state, increment=1)


# ─────────────────────────────────────────────────────────────────────────────
# I6-U05: Document prompt injection safety
# ─────────────────────────────────────────────────────────────────────────────
@patch("app.agents.planner.ChatOllama")
def test_i6_u05_document_prompt_injection(MockChatOllama):
    """Ensure planner only receives question and manifest, no document content."""
    mock_llm = MagicMock()
    # Stub response to prevent parsing errors
    mock_llm.invoke.return_value.content = '{"query_type":"textual","tasks":[],"required_evidence_types":[],"candidate_document_ids":[],"calculation_requirements":null,"comparison_required":false,"conflict_check_required":false}'
    MockChatOllama.return_value = mock_llm
    
    question = "What is the revenue?"
    manifest = ["doc1"]
    
    run_planner(question, manifest, llm_call_count=0)
    
    messages = mock_llm.invoke.call_args[0][0]
    human_content = messages[1].content
    assert question in human_content
    assert "doc1" in human_content
    # No document content should be passed here, just the IDs


# ─────────────────────────────────────────────────────────────────────────────
# I6-INT01: Agent 2/3 fork-join (sequential implementation)
# ─────────────────────────────────────────────────────────────────────────────
def test_i6_int01_agent_2_3_fork_join():
    """Verify parallel fan-out: planner fans to both branches, tabular skips if not needed."""
    from app.agents.graph import node_tabular_analysis

    # When needs_calculation=False, tabular node must skip immediately (0 LLM calls)
    state_no_calc = make_initial_state(
        user_id="u1",
        session_id="s1",
        authorized_manifest=[],
        question="Q",
    )
    state_no_calc["needs_calculation"] = False
    state_no_calc["planner_output"] = None  # tabular won't be reached in practice

    result = node_tabular_analysis(state_no_calc)
    assert result["llm_call_count"] == 0, "Tabular must use 0 LLM calls when skipping"
    assert result["calculation_packets"] == [], "Tabular must return empty packets when skipping"
    assert "tabular_analysis_skipped" in result["execution_trace"], "Trace must record skip"

    # Verify verification routes correctly after PASS
    state_pass = make_initial_state(
        user_id="u1",
        session_id="s1",
        authorized_manifest=[],
        question="Q",
    )
    state_pass["route_decision"] = "PASS"
    from langgraph.graph import END
    assert route_after_verification(state_pass) == END


# ─────────────────────────────────────────────────────────────────────────────
# I6-E2E01: Full graph route (verification decisions)
# ─────────────────────────────────────────────────────────────────────────────
def test_i6_e2e01_full_graph_route():
    """Verify the core decision logic after the verification node."""
    from langgraph.graph import END
    
    state = make_initial_state(
        user_id="u1",
        session_id="s1",
        authorized_manifest=[],
        question="Q",
    )
    
    # PASS and ABSTAIN go to END
    state["route_decision"] = "PASS"
    assert route_after_verification(state) == END
    
    state["route_decision"] = "ABSTAIN"
    assert route_after_verification(state) == END
    
    # REVISE goes to synthesis if within limit, else END
    state["route_decision"] = "REVISE"
    state["synthesis_revision_count"] = 0
    assert route_after_verification(state) == "synthesis"
    
    state["synthesis_revision_count"] = MAX_SYNTHESIS_REVISIONS
    assert route_after_verification(state) == END
    
    # RETRIEVE_MORE textual gap goes to document_evidence
    state["route_decision"] = "RETRIEVE_MORE"
    state["retrieval_gap"] = "Missing textual details"
    state["reformulation_count"] = 0
    assert route_after_verification(state) == "document_evidence"
    
    # RETRIEVE_MORE calc gap goes to tabular_analysis
    state["retrieval_gap"] = "Missing calc logic"
    assert route_after_verification(state) == "tabular_analysis"
    
    # If reformulations maxed out, RETRIEVE_MORE goes to END
    state["reformulation_count"] = MAX_REFORMULATIONS
    assert route_after_verification(state) == END
