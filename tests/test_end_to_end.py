"""
tests/test_end_to_end.py
Intern 8 - End-to-End Test Suite

Covers charter test case I8-E2E01: Final two-user demonstration features,
by running a mocked End-to-End workflow through the full LangGraph orchestration.
"""

import pytest
from unittest.mock import patch, MagicMock

from app.agents.graph import graph, make_initial_state
from app.contracts import EvidencePacket, FinalAnswer, Citation, Task

@patch("app.agents.planner.ChatOllama")
@patch("app.agents.document_agent._call_retrieval")
@patch("app.agents.document_agent.ChatOllama")
@patch("app.agents.synthesis_agent.run_synthesis")
@patch("app.agents.verification_agent.run_verification")
def test_e2e_full_workflow(mock_verify, mock_synth, mock_doc_ollama, mock_retrieve, mock_plan_ollama):
    """
    Test a full LangGraph end-to-end execution.
    We mock ChatOllama and retrieval to ensure fast, deterministic CI execution
    without requiring a heavy LLM image in the pipeline.
    """
    
    # 1. Mock Planner LLM to return a valid structured plan
    mock_plan_llm = MagicMock()
    mock_plan_llm.invoke.return_value.content = '''
    {
      "query_type": "textual",
      "tasks": ["Find revenue information"],
      "required_evidence_types": ["text"],
      "candidate_document_ids": ["doc-1"],
      "calculation_requirements": null,
      "comparison_required": false,
      "conflict_check_required": false
    }
    '''
    mock_plan_ollama.return_value = mock_plan_llm
    
    # 2. Mock Document Agent Retrieval to return a valid EvidencePacket
    mock_retrieve.return_value = [
        EvidencePacket(
            evidence_id="33333333-3333-3333-3333-333333333333",
            document_id="44444444-4444-4444-4444-444444444444",
            user_file_id="55555555-5555-5555-5555-555555555555",
            unit_id="unit-1",
            chunk_id="chunk-1",
            content="The total revenue was 54,000 USD.",
            relevance_score=0.9,
            citation="doc-1, page 1"
        )
    ]
    
    # 3. Mock other LLMs so they don't crash if called
    mock_doc_ollama.return_value = MagicMock()
    
    # 4. Mock Synthesis to return a valid FinalAnswer draft
    # Synthesis needs to return an answer that passes the deterministic gate
    mock_synth.return_value = FinalAnswer(
        decision="PASS", # Draft decision, verification decides final
        answer_text="The total revenue was 54,000 USD.",
        citations=["doc-1, page 1"],
        confirmed_findings=["Revenue was 54,000 USD"]
    )
    
    # 5. Mock Verification to return PASS
    mock_verify.return_value = ("PASS", None) # decision, retrieval_gap

    # 6. Initialize graph state with a mock user question and manifest
    initial_state = make_initial_state(
        user_id="11111111-1111-1111-1111-111111111111",
        session_id="22222222-2222-2222-2222-222222222222",
        authorized_manifest=["55555555-5555-5555-5555-555555555555"],
        question="What was the total revenue?"
    )
    
    # 7. Execute the Graph
    final_state = graph.invoke(initial_state)
    
    # 8. Verify correct graph execution
    
    # The planner should have produced output
    assert final_state["planner_output"] is not None
    assert final_state["planner_output"].query_type == "textual"
    
    # The document agent should have populated evidence
    assert len(final_state["evidence_packets"]) == 1
    assert final_state["evidence_packets"][0].evidence_id == "33333333-3333-3333-3333-333333333333"
    
    # The execution trace should show correct ordering
    expected_trace = [
        "planner", 
        "document_evidence", 
        "tabular_analysis_skipped",
        "join", 
        "synthesis", 
        "validation", 
        "verification"
    ]
    assert final_state["execution_trace"] == expected_trace
    
    # Final Routing decision
    assert final_state["route_decision"] == "PASS"