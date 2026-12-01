"""Offline regressions for bounded retries and fail-closed final answers."""
from unittest.mock import patch

import pytest
from langgraph.graph import END

from app.agents.graph import (
    MAX_LLM_CALLS, make_initial_state, node_synthesis, node_verification,
    node_document_evidence, route_after_verification,
)
from app.contracts import FinalAnswer, PlannerOutput, Task


def test_daily_quota_is_not_retried():
    from scripts.evaluate_expanded import _run_with_retry
    with patch("time.sleep") as sleep:
        with pytest.raises(RuntimeError, match="tokens per day"):
            _run_with_retry(lambda: (_ for _ in ()).throw(RuntimeError("429 tokens per day exhausted")))
    sleep.assert_not_called()


def test_planner_surfaces_quota_instead_of_safe_plan():
    from app.agents.planner import run_planner
    with (
        patch("app.agents.planner._build_schema_context", return_value=""),
        patch("app.agents.planner.get_llm") as llm,
    ):
        llm.return_value.with_structured_output.return_value.invoke.side_effect = RuntimeError("429 tokens per day")
        with pytest.raises(RuntimeError, match="tokens per day"):
            run_planner("Question", ["f"], "u", "s", 1)


def state():
    value = make_initial_state("u", "s", ["f"], "What is missing?")
    value["planner_output"] = PlannerOutput(
        query_type="textual", tasks=[Task(task_id="t", description="Find evidence", is_required=True)],
        required_evidence_types=["text"], candidate_document_ids=["f"],
    )
    value["final_answer"] = FinalAnswer(decision="PASS", answer_text="Unverified draft")
    return value


@pytest.mark.parametrize("node", [node_synthesis, node_verification])
def test_budget_exhaustion_abstains_without_model(node):
    value = state()
    value["llm_call_count"] = MAX_LLM_CALLS
    with patch("app.llm_factory.get_llm") as llm:
        result = node(value)
    llm.assert_not_called()
    assert result["final_answer"].decision == "ABSTAIN"
    assert result["final_answer"].citations == []
    assert result["llm_call_count"] == 0


@pytest.mark.parametrize("decision", ["REVISE", "RETRIEVE_MORE"])
def test_retry_without_completion_budget_is_terminal_abstention(decision):
    value = state()
    value["llm_call_count"] = MAX_LLM_CALLS - 1
    with patch("app.agents.verification_agent.run_verification", return_value=(decision, "Missing explanation")):
        result = node_verification(value)
    assert result["final_answer"].decision == "ABSTAIN"
    assert result["route_decision"] == "ABSTAIN"
    assert value["llm_call_count"] + result["llm_call_count"] == MAX_LLM_CALLS
    assert route_after_verification(dict(value, **{k: v for k, v in result.items() if k != "llm_call_count"})) == END


def test_verified_pass_is_copied_to_public_answer():
    value = state()
    value["final_answer"] = FinalAnswer(decision="REVISE", answer_text="Supported answer")
    with patch("app.agents.verification_agent.run_verification", return_value=("PASS", None)):
        result = node_verification(value)
    assert result["final_answer"].decision == "PASS"


def test_abstention_requires_no_verifier_call():
    value = state()
    value["final_answer"] = FinalAnswer(decision="ABSTAIN", answer_text="No evidence")
    with patch("app.agents.verification_agent.run_verification") as verifier:
        result = node_verification(value)
    verifier.assert_not_called()
    assert result["llm_call_count"] == 0


def test_retrieval_does_not_count_as_chat_call():
    with patch("app.agents.document_agent.run_document_agent", return_value=([], 0, 0)):
        result = node_document_evidence(state())
    assert result["llm_call_count"] == 0


def test_reformulations_share_remaining_budget_across_tasks():
    from app.agents.document_agent import run_document_agent
    value = state()
    value["planner_output"].tasks.append(Task(task_id="t2", description="Find other evidence", is_required=True))
    with patch("app.agents.document_agent._call_retrieval", side_effect=[([], 1), ([], 0)]) as retrieve:
        _, _, calls = run_document_agent(value["planner_output"], "u", "s", ["f"], 0, MAX_LLM_CALLS - 3)
    assert [call.kwargs["max_reformulations"] for call in retrieve.call_args_list] == [1, 0]
    assert calls == 1


def test_compiled_workflow_ends_with_abstention_when_revisions_exhausted():
    from app.agents.graph import build_graph
    value = state()
    with (
        patch("app.agents.planner.run_planner", return_value=value["planner_output"]),
        patch("app.agents.document_agent.run_document_agent", return_value=([], 0, 0)),
        patch("app.agents.synthesis_agent.run_synthesis", return_value=value["final_answer"]),
        patch("app.validation.checks.run_validation", return_value=[]),
        patch("app.agents.verification_agent.run_verification", return_value=("REVISE", "Unsupported draft")),
    ):
        result = build_graph().invoke(make_initial_state("u", "s", ["f"], "Missing fact?"))
    assert result["final_answer"].decision == "ABSTAIN"
    assert result["route_decision"] == "ABSTAIN"
    assert result["llm_call_count"] <= MAX_LLM_CALLS
    assert result["synthesis_revision_count"] == 1


@pytest.mark.parametrize("answer", [
    "No stock ticker symbol was found in the retrieved documents.",
    "No revenue figure for 2012 was found in the provided evidence.",
])
def test_no_answer_scoring_accepts_equivalent_wording(answer):
    from scripts.evaluate_expanded import GoldQuestion, _answer_correct
    question = GoldQuestion("U", "unanswerable", "Missing fact?", (), (), (), False)
    assert _answer_correct(question, answer, "ABSTAIN")
    assert not _answer_correct(question, answer, "RETRIEVE_MORE")
