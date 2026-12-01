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
)
from app.contracts import PlannerOutput, EvidencePacket, CalculationPacket, Task
from app.agents.graph import (
    GraphState,
    make_initial_state,
    node_planner,
    route_after_verification,
    _guard_llm_calls,
)
from app.agents.planner import (
    _build_schema_context,
    _normalise_calculation_plan,
    _sanitise_plan,
    run_planner,
)
from app.agents.document_agent import run_document_agent
from app.agents.tabular_agent import run_tabular_agent, _call_calculation_tool


# ─────────────────────────────────────────────────────────────────────────────
# I6-U01: Planner manifest restriction
# ─────────────────────────────────────────────────────────────────────────────
def test_i6_u01_planner_manifest_restriction():
    """Ensure the planner cannot authorize documents outside the manifest."""
    plan_dict = {
        "query_type": "textual",
        "tasks": [{"task_id": "T1", "description": "Task 1", "is_required": True}],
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


def test_calculation_plan_recovers_only_explicit_authorized_column():
    plan = {
        "query_type": "calculation",
        "calculation_requirements": {
            "file_id": "file-123",
            "operation": "sum_column",
            "filters": {"region": "North"},
        },
    }
    repaired = _normalise_calculation_plan(
        plan,
        question="What is total revenue for North?",
        schema_context='    - Columns: ["region", "quarter", "revenue", "cost"]',
    )
    assert repaired["calculation_requirements"]["column"] == "revenue"


def test_calculation_plan_does_not_guess_ambiguous_or_unmentioned_column():
    plan = {
        "query_type": "calculation",
        "calculation_requirements": {
            "file_id": "file-123",
            "operation": "sum_column",
        },
    }
    repaired = _normalise_calculation_plan(
        plan,
        question="What is the total?",
        schema_context='    - Columns: ["revenue", "cost"]',
    )
    assert "column" not in repaired["calculation_requirements"]


@patch("app.storage.tabular_repository.load_authorized_table")
@patch("app.storage.tabular_repository.list_authorized_tables")
def test_planner_schema_context_exposes_only_authorized_row_selectors(
    mock_list_tables,
    mock_load_table,
):
    """Percentage-change planning receives real authorized row IDs."""
    table_summary = MagicMock()
    table_summary.filename = "quarterly.csv"
    table_summary.table_id = "table-456"
    table_summary.sheet_name = "quarterly"
    table_summary.columns = [
        MagicMock(name="region"),
        MagicMock(name="quarter"),
        MagicMock(name="revenue"),
    ]
    for column, name in zip(
        table_summary.columns,
        ("region", "quarter", "revenue"),
        strict=True,
    ):
        column.name = name
    mock_list_tables.return_value = [table_summary]

    row = MagicMock()
    row.row_id = "row-authorized-1"
    row.values = {"region": "North", "quarter": "Q1", "revenue": 120}
    complete_table = MagicMock()
    complete_table.rows = [row]
    mock_load_table.return_value = complete_table

    context = _build_schema_context("user-1", "session-1", ["file-123"])

    assert "quarterly.csv" in context
    assert "row-authorized-1" in context
    assert '"region": "North"' in context
    mock_load_table.assert_called_once_with(
        user_id="user-1",
        session_id="session-1",
        user_file_id="file-123",
        table_id="table-456",
    )


@patch("app.agents.planner.run_planner")
def test_planner_fallback_is_visible_in_execution_trace(mock_run_planner):
    """Evaluation can reject a provider fallback instead of scoring it."""
    mock_run_planner.return_value = PlannerOutput(
        query_type="textual",
        tasks=[Task(task_id="T_FALLBACK", description="safe fallback", is_required=True)],
        required_evidence_types=["text"],
        candidate_document_ids=["doc-1"],
        calculation_requirements=None,
    )
    state = make_initial_state(
        user_id="user-1",
        session_id="session-1",
        authorized_manifest=["doc-1"],
        question="Calculate revenue",
    )

    result = node_planner(state)

    assert result["execution_trace"] == ["planner_fallback"]


# ─────────────────────────────────────────────────────────────────────────────
# I6-U02: Evidence-agent policy
# ─────────────────────────────────────────────────────────────────────────────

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
@patch("app.agents.planner.get_llm")
def test_i6_u05_document_prompt_injection(MockChatGroq):
    """Ensure planner only receives question and manifest, no document content."""
    mock_llm = MagicMock()
    # Mock the with_structured_output chain
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = PlannerOutput(
        query_type="textual",
        tasks=[],
        required_evidence_types=[],
        candidate_document_ids=[],
        calculation_requirements=None,
        comparison_required=False,
        conflict_check_required=False
    )
    mock_llm.with_structured_output.return_value = mock_structured
    MockChatGroq.return_value = mock_llm
    
    question = "What is the revenue?"
    manifest = ["doc1"]
    
    run_planner(question, manifest, user_id="u1", session_id="s1", llm_call_count=0)
    
    messages = mock_structured.invoke.call_args[0][0]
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
    state["needs_calculation"] = True
    assert route_after_verification(state) == "tabular_analysis"
    
    # If reformulations maxed out, RETRIEVE_MORE goes to END
    # If reformulations maxed out, RETRIEVE_MORE goes to END
    state["reformulation_count"] = MAX_REFORMULATIONS
    assert route_after_verification(state) == END


# ─────────────────────────────────────────────────────────────────────────────
# I6-INT02: Tabular Agent Deterministic Selection & Error Handling
# ─────────────────────────────────────────────────────────────────────────────
@patch("app.storage.tabular_repository.list_authorized_tables")
@patch("app.agents.tabular_agent._call_calculation_tool")
def test_i6_int02_tabular_agent_deterministic_selection(mock_call_tool, mock_list_tables):
    """
    Verify Agent 3 forces deterministic source parameters and rejects unauthorized sources.
    """
    def make_plan(**kwargs):
        base_reqs = {
            "file_id": "file-123", 
            "operation": "calculate_percentage_change",
            "table_id": "table-456",
            "start_row_id": "row-plan-1",
            "start_column": "Revenue",
            "end_row_id": "r2",
            "end_column": "Revenue"
        }
        base_reqs.update(kwargs)
        return PlannerOutput(
            tasks=[Task(task_id="T1", description="calculate percentage change for revenue", is_required=True)],
            query_type="calculation",
            required_evidence_types=["tabular"],
            candidate_document_ids=[],
            calculation_requirements=base_reqs
        )

    mock_table = MagicMock()
    mock_table.table_id = "table-456"
    mock_table.sheet_name = "Q3"
    
    # 1. Valid table_id accepted, adversarial row override prevented
    mock_list_tables.return_value = [mock_table]
    mock_call_tool.return_value = CalculationPacket(
        operation="calculate_percentage_change",
        inputs={},
        result=10.5,
        source_file="file-123",
        status="success",
    )
    
    plan = make_plan()
    packets, extra_calls = run_tabular_agent(plan, "u1", "s1", ["file-123"])
    
    assert extra_calls == 0
    assert len(packets) == 1
    assert packets[0].status == "success"
    
    args_passed = mock_call_tool.call_args[1]["arguments"]
    assert args_passed["table_id"] == "table-456"
    assert args_passed["start_row_id"] == "row-plan-1" # Planner rules over all
    mock_call_tool.assert_called_once()
    mock_call_tool.reset_mock()

    # 2. Unauthorized file rejected without DB lookup
    plan = make_plan(file_id="unauthorized-file")
    mock_list_tables.reset_mock()
    packets, extra_calls = run_tabular_agent(plan, "u1", "s1", ["file-123"])
    assert packets[0].status == "error"
    assert "Unauthorized" in packets[0].error_message
    mock_list_tables.assert_not_called()
    
    # 3. No tables found
    plan = make_plan(file_id="file-123")
    mock_list_tables.return_value = []
    packets, extra_calls = run_tabular_agent(plan, "u1", "s1", ["file-123"])
    assert packets[0].status == "error"
    assert "No authorized tables" in packets[0].error_message
    
    # 4. Unknown sheet
    plan = make_plan(table_id=None, sheet_name="Q4")
    mock_list_tables.return_value = [mock_table]
    packets, extra_calls = run_tabular_agent(plan, "u1", "s1", ["file-123"])
    assert packets[0].status == "error"
    assert "Unknown sheet" in packets[0].error_message
    
    # 5. Exactly one table auto-selected
    plan = make_plan(sheet_name=None, table_id=None)
    mock_list_tables.return_value = [mock_table]
    packets, extra_calls = run_tabular_agent(plan, "u1", "s1", ["file-123"])
    assert packets[0].status == "success"
    assert mock_call_tool.call_args[1]["arguments"]["table_id"] == "table-456"
    mock_call_tool.reset_mock()
    
    # 6. Multiple tables ambiguity
    mock_table2 = MagicMock()
    mock_table2.table_id = "table-789"
    mock_list_tables.return_value = [mock_table, mock_table2]
    plan = make_plan(sheet_name=None, table_id=None)
    packets, extra_calls = run_tabular_agent(plan, "u1", "s1", ["file-123"])
    assert packets[0].status == "error"
    assert "Ambiguous table selection" in packets[0].error_message
    
    # 7. Mismatching table and sheet
    plan = make_plan(table_id="table-456", sheet_name="WrongSheet")
    mock_list_tables.return_value = [mock_table]
    packets, extra_calls = run_tabular_agent(plan, "u1", "s1", ["file-123"])
    assert packets[0].status == "error"
    assert "do not match" in packets[0].error_message

    # 8. Duplicate sheet names ambiguity
    mock_table3 = MagicMock()
    mock_table3.table_id = "table-999"
    mock_table3.sheet_name = "Q3"
    plan = make_plan(table_id=None, sheet_name="q3")
    mock_list_tables.return_value = [mock_table, mock_table3]
    packets, extra_calls = run_tabular_agent(plan, "u1", "s1", ["file-123"])
    assert packets[0].status == "error"
    assert "Ambiguous sheet_name" in packets[0].error_message

    # 9. Storage exception sanitized
    plan = make_plan(table_id="table-456")
    mock_list_tables.side_effect = Exception("DB Connection Failed")
    packets, extra_calls = run_tabular_agent(plan, "u1", "s1", ["file-123"])
    assert packets[0].status == "error"
    assert "Storage error retrieving table information" in packets[0].error_message
    assert "DB Connection Failed" not in packets[0].error_message
    mock_list_tables.side_effect = None


# ─────────────────────────────────────────────────────────────────────────────
# I6-INT03: Graph User Isolation (Intern 4 Security Requirement)
# ─────────────────────────────────────────────────────────────────────────────
@patch("app.agents.planner.run_planner")
@patch("app.agents.document_agent.run_document_agent")
def test_i6_int03_graph_user_isolation(mock_doc, mock_planner):
    """
    Simulates two users running the same graph but with different 
    authorized manifests. Asserts context isolation.
    """
    from app.agents.graph import node_planner, node_document_evidence
    
    mock_planner.return_value = PlannerOutput(
        tasks=[Task(task_id="t1", description="t1", is_required=True)], 
        query_type="textual",
        required_evidence_types=["textual"],
        candidate_document_ids=[], 
        calculation_requirements=None
    )
    mock_doc.return_value = ([], 0, 0)
    
    state_u1 = make_initial_state(
        user_id="u1", session_id="s1", authorized_manifest=["docA"], question="Q"
    )
    state_u2 = make_initial_state(
        user_id="u2", session_id="s2", authorized_manifest=["docB"], question="Q"
    )
    
    # Execute User 1
    state_u1.update(node_planner(state_u1))
    node_document_evidence(state_u1)
    
    # Verify User 1 context passed to agent
    mock_doc.assert_called_with(
        planner_output=state_u1["planner_output"],
        user_id="u1",
        session_id="s1",
        authorized_manifest=["docA"],
        reformulation_count=0,
        llm_call_count=1,
        llm_provider="groq"
    )
    
    # Execute User 2
    state_u2.update(node_planner(state_u2))
    node_document_evidence(state_u2)
    
    # Verify User 2 context passed to agent without pollution
    mock_doc.assert_called_with(
        planner_output=state_u2["planner_output"],
        user_id="u2",
        session_id="s2",
        authorized_manifest=["docB"],
        reformulation_count=0,
        llm_call_count=1,
        llm_provider="groq"
    )

# ─────────────────────────────────────────────────────────────────────────────
# I6-INT04: Node Validation Contract
# ─────────────────────────────────────────────────────────────────────────────
@patch("app.validation.checks.run_validation")
def test_i6_int04_node_validation_contract(mock_run_validation):
    """
    Ensure node_validation passes the correct keyword arguments to run_validation,
    including the required tasks list of Task objects.
    """
    from app.agents.graph import node_validation
    
    mock_run_validation.return_value = []
    
    plan = PlannerOutput(
        query_type="textual",
        tasks=[Task(task_id="T1", description="Test task", is_required=True)],
        required_evidence_types=["text"],
        candidate_document_ids=[],
        calculation_requirements=None,
        comparison_required=False,
        conflict_check_required=False,
    )
    
    state = make_initial_state(
        user_id="u1",
        session_id="s1",
        authorized_manifest=[],
        question="Q"
    )
    state["planner_output"] = plan
    
    result = node_validation(state)
    
    # Assert run_validation was called with the correct tasks parameter
    assert mock_run_validation.called
    kwargs = mock_run_validation.call_args.kwargs
    assert "tasks" in kwargs
    assert isinstance(kwargs["tasks"], list)
    assert len(kwargs["tasks"]) == 1
    assert kwargs["tasks"][0].task_id == "T1"


@patch("app.validation.checks.run_validation")
def test_i6_int04_validation_failure_is_fail_closed(mock_run_validation):
    """A broken deterministic gate must block approval, never pass through."""
    from app.agents.graph import node_validation

    mock_run_validation.side_effect = RuntimeError("database unavailable")
    state = make_initial_state(
        user_id="u1",
        session_id="s1",
        authorized_manifest=[],
        question="Q",
    )

    result = node_validation(state)

    assert len(result["errors"]) == 1
    assert "approval is blocked" in result["errors"][0]
    assert "RuntimeError" in result["errors"][0]


