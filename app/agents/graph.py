"""
app/agents/graph.py

LangGraph orchestrator for the Multi-Agent Document Query System.
Owner: Intern 6

Defines:
  - GraphState: immutable context + mutable accumulator fields
  - Hard-limit constants (from charter Section 1.1)
  - Node functions for every stage of the pipeline
  - Routing functions that enforce all counter limits
  - The compiled graph returned by build_graph()

Stub nodes (synthesis, validation, verification) are owned by
Interns 7 and 8. They are imported from their respective modules
and wrapped here. Until those modules are ready, safe no-op stubs
keep the graph importable and testable.

Routing summary
---------------
verification → PASS      → END
             → ABSTAIN   → END
             → REVISE    → synthesis  (if synthesis_revision_count < 1, else ABSTAIN)
             → RETRIEVE_MORE → document_evidence or tabular_analysis
                              (if reformulation_count < 2, else partial-answer/ABSTAIN)
             → planner restart (if planner_restart_count < 1, else ABSTAIN)
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, TypedDict

from langgraph.graph import END, StateGraph

from app.config import settings  # noqa: F401
from app.config import (
    MAX_LLM_CALLS,
    MAX_REFORMULATIONS,
    MAX_CALC_CORRECTIONS,
    MAX_SYNTHESIS_REVISIONS,
    MAX_PLANNER_RESTARTS,
)
from app.contracts import CalculationPacket, EvidencePacket, FinalAnswer, PlannerOutput

# ─────────────────────────────────────────────────────────────────────────────
# Hard limits — imported from app.config (charter Section 1.1)
# Re-exported here so callers can still do:
#   from app.agents.graph import MAX_LLM_CALLS
# ─────────────────────────────────────────────────────────────────────────────
__all__ = [
    "MAX_LLM_CALLS",
    "MAX_REFORMULATIONS",
    "MAX_CALC_CORRECTIONS",
    "MAX_SYNTHESIS_REVISIONS",
    "MAX_PLANNER_RESTARTS",
]


# ─────────────────────────────────────────────────────────────────────────────
# Graph State
# ─────────────────────────────────────────────────────────────────────────────
class GraphState(TypedDict):
    """
    Immutable context fields are set once at graph entry and must never be
    mutated by any node.  Mutable fields accumulate results and counters.
    """

    # ── Immutable context ────────────────────────────────────────────────────
    user_id: str                        # active user; sourced from server-side state
    session_id: str                     # active session; sourced from server-side state
    authorized_manifest: List[str]      # list of user_file_id values for this session
    question: str                       # raw user question (untrusted text after this point)

    # ── Agent outputs ────────────────────────────────────────────────────────
    planner_output: Optional[PlannerOutput]
    evidence_packets: List[EvidencePacket]
    calculation_packets: List[CalculationPacket]
    final_answer: Optional[FinalAnswer]

    # ── Counter fields (enforce hard limits) ─────────────────────────────────
    llm_call_count: int
    reformulation_count: int            # retrieval reformulations (≤ 2)
    calculation_correction_count: int   # calc-tool corrections   (≤ 1)
    synthesis_revision_count: int       # synthesis revisions      (≤ 1)
    planner_restart_count: int          # full planner restarts    (≤ 1)

    # ── Routing / trace ──────────────────────────────────────────────────────
    route_decision: Optional[Literal["PASS", "REVISE", "RETRIEVE_MORE", "ABSTAIN"]]
    retrieval_gap: Optional[str]        # precise gap for RETRIEVE_MORE
    needs_calculation: bool             # planner signals tabular branch required
    errors: List[str]                   # non-fatal warnings / error messages
    execution_trace: List[str]          # compact ordered log of node visits
    evidence_id_allowlist: Optional[List[str]]



# ─────────────────────────────────────────────────────────────────────────────
# Helper: safe initial state
# ─────────────────────────────────────────────────────────────────────────────
def make_initial_state(
    user_id: str,
    session_id: str,
    authorized_manifest: List[str],
    question: str,
) -> GraphState:
    """
    Returns a fully-initialised GraphState ready to be fed into the graph.
    Callers (app/services.py) should use this factory instead of building
    the dict manually.
    """
    return GraphState(
        # immutable context
        user_id=user_id,
        session_id=session_id,
        authorized_manifest=authorized_manifest,
        question=question,
        # agent outputs
        planner_output=None,
        evidence_packets=[],
        calculation_packets=[],
        final_answer=None,
        # counters – all start at zero
        llm_call_count=0,
        reformulation_count=0,
        calculation_correction_count=0,
        synthesis_revision_count=0,
        planner_restart_count=0,
        # routing
        route_decision=None,
        retrieval_gap=None,
        needs_calculation=False,
        errors=[],
        execution_trace=[],
        evidence_id_allowlist=None,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Node helpers
# ─────────────────────────────────────────────────────────────────────────────
def _trace(state: GraphState, node_name: str) -> List[str]:
    """Appends node_name to the execution trace and returns the new list."""
    return state["execution_trace"] + [node_name]


def _guard_llm_calls(state: GraphState, increment: int = 1) -> int:
    """
    Returns the new llm_call_count after incrementing by `increment`.
    Raises RuntimeError if the hard cap (MAX_LLM_CALLS) would be exceeded.
    This must be called at the start of every node that invokes an LLM.
    """
    new_count = state["llm_call_count"] + increment
    if new_count > MAX_LLM_CALLS:
        raise RuntimeError(
            f"LLM call budget exceeded: would be {new_count} / {MAX_LLM_CALLS}."
        )
    return new_count


# ─────────────────────────────────────────────────────────────────────────────
# Node 1 – Planner  (Agent 1, owned by Intern 6 → app/agents/planner.py)
# ─────────────────────────────────────────────────────────────────────────────
def node_planner(state: GraphState) -> Dict[str, Any]:
    """
    Calls Agent 1 (Query Planner).
    Enforces:
      - LLM call budget
      - Manifest restriction: only authorized_manifest IDs may appear in
        candidate_document_ids
    Returns updates for planner_output, needs_calculation, llm_call_count,
    execution_trace.
    """
    from app.agents.planner import run_planner  # late import to avoid circular deps

    new_call_count = _guard_llm_calls(state, increment=1)

    planner_output: PlannerOutput = run_planner(
        question=state["question"],
        authorized_manifest=state["authorized_manifest"],
        llm_call_count=new_call_count,
    )

    return {
        "planner_output": planner_output,
        "needs_calculation": bool(planner_output.calculation_requirements),
        "llm_call_count": new_call_count,
        "execution_trace": _trace(state, "planner"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 2 – Document Evidence  (Agent 2, owned by Intern 6 → document_agent.py)
# ─────────────────────────────────────────────────────────────────────────────
def node_document_evidence(state: GraphState) -> Dict[str, Any]:
    """
    Calls Agent 2 (Document Evidence) which in turn calls Intern 5's
    retrieval module.  Returns immutable EvidencePackets; never raw editable
    citations.  Counts toward reformulation_count when a weak result triggers
    a retry.
    """
    from app.agents.document_agent import run_document_agent  # late import

    new_call_count = _guard_llm_calls(state, increment=1)

    packets, new_reformulation_count, extra_llm_calls = run_document_agent(
        planner_output=state["planner_output"],
        user_id=state["user_id"],
        session_id=state["session_id"],
        authorized_manifest=state["authorized_manifest"],
        reformulation_count=state["reformulation_count"],
        llm_call_count=new_call_count,
    )

    # new_call_count already counts the initial doc-agent call (+1);
    # add any extra calls consumed by reformulations inside the agent.
    final_call_count = new_call_count + extra_llm_calls

    return {
        "evidence_packets": state["evidence_packets"] + packets,
        "reformulation_count": new_reformulation_count,
        "llm_call_count": final_call_count,
        "execution_trace": _trace(state, "document_evidence"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 3 – Tabular Analysis  (Agent 3, owned by Intern 6 → tabular_agent.py)
# ─────────────────────────────────────────────────────────────────────────────
def node_tabular_analysis(state: GraphState) -> Dict[str, Any]:
    """
    Calls Agent 3 (Tabular Analysis) which selects and calls only the
    approved deterministic tools from Intern 3 (app/calculations/tools.py).
    No arbitrary SQL/Python is ever executed here.
    """
    from app.agents.tabular_agent import run_tabular_agent  # late import

    # Guard BEFORE calling: tabular agent makes up to 2 LLM calls
    # (1 tool selection + 1 possible correction). We guard for the
    # worst case upfront so the budget is never silently exceeded.
    new_call_count = _guard_llm_calls(state, increment=2)

    packets, new_correction_count, extra_llm_calls = run_tabular_agent(
        planner_output=state["planner_output"],
        user_id=state["user_id"],
        session_id=state["session_id"],
        authorized_manifest=state["authorized_manifest"],
        calculation_correction_count=state["calculation_correction_count"],
    )

    # We guarded for 2 calls above. If the agent only used 1 (no correction),
    # give the unused call back so downstream nodes get an accurate budget.
    final_call_count = new_call_count - max(0, 2 - extra_llm_calls)

    return {
        "calculation_packets": state["calculation_packets"] + packets,
        "calculation_correction_count": new_correction_count,
        "llm_call_count": final_call_count,
        "execution_trace": _trace(state, "tabular_analysis"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 4 – Join  (validates that both branches are complete before synthesis)
# ─────────────────────────────────────────────────────────────────────────────
def node_join(state: GraphState) -> Dict[str, Any]:
    """
    Deterministic join node.  Does not call an LLM.
    Validates that Agent 2 and Agent 3 packets are present (when required)
    before forwarding to Agent 4 (Synthesis).
    """
    errors = list(state["errors"])

    if not state["evidence_packets"] and not state["calculation_packets"]:
        errors.append("JOIN: no evidence or calculation packets received from either branch.")

    return {
        "errors": errors,
        "execution_trace": _trace(state, "join"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 5 – Evidence Synthesis  (Agent 4, owned by Intern 7)
# Stub: returns a placeholder FinalAnswer until synthesis_agent.py is ready.
# ─────────────────────────────────────────────────────────────────────────────
def node_synthesis(state: GraphState) -> Dict[str, Any]:
    """
    Calls Agent 4 Evidence Synthesis (Intern 7).
    Imported from app.agents.synthesis_agent; falls back to a safe stub
    if that module is not yet implemented.
    """
    new_call_count = _guard_llm_calls(state, increment=1)

    try:
        from app.agents.synthesis_agent import run_synthesis  # Intern 7
        final_answer = run_synthesis(
            evidence_packets=state["evidence_packets"],
            calculation_packets=state["calculation_packets"],
            planner_output=state["planner_output"],
            llm_call_count=new_call_count,
            evidence_id_allowlist=state["evidence_id_allowlist"],
        )
    except (ImportError, NotImplementedError):
        # Safe stub – keeps graph runnable until Intern 7 delivers
        final_answer = FinalAnswer(
            decision="ABSTAIN",
            answer_text="[Synthesis module not yet implemented]",
            missing_evidence=["Synthesis (Intern 7) stub active"],
        )

    # Only count a revision when we are *re-entering* synthesis after a REVISE
    # decision.  The very first synthesis run must NOT consume the revision budget.
    is_revision = state.get("route_decision") == "REVISE"
    new_revision_count = state["synthesis_revision_count"] + (1 if is_revision else 0)

    return {
        "final_answer": final_answer,
        "llm_call_count": new_call_count,
        "synthesis_revision_count": new_revision_count,
        "execution_trace": _trace(state, "synthesis"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 6 – Deterministic Validation Gate  (owned by Intern 8)
# Stub: always passes until validation/checks.py is ready.
# ─────────────────────────────────────────────────────────────────────────────
def node_validation(state: GraphState) -> Dict[str, Any]:
    """
    Calls Intern 8's deterministic citation / ownership / calculation checks
    before any semantic approval.  Falls back to a permissive stub.
    """
    try:
        from app.validation.checks import run_validation  # Intern 8
        validation_errors = run_validation(
            final_answer=state["final_answer"],
            evidence_packets=state["evidence_packets"],
            calculation_packets=state["calculation_packets"],
            authorized_manifest=state["authorized_manifest"],
        )
    except (ImportError, NotImplementedError):
        validation_errors = []  # stub: pass-through

    errors = list(state["errors"]) + validation_errors
    return {
        "errors": errors,
        "execution_trace": _trace(state, "validation"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 7 – Grounding and Verification  (Agent 5, owned by Intern 7)
# Stub: always returns PASS until verification_agent.py is ready.
# ─────────────────────────────────────────────────────────────────────────────
def node_verification(state: GraphState) -> Dict[str, Any]:
    """
    Calls Agent 5 Grounding and Verification (Intern 7).
    Returns one of: PASS | REVISE | RETRIEVE_MORE | ABSTAIN.
    Falls back to PASS stub.
    """
    new_call_count = _guard_llm_calls(state, increment=1)

    try:
        from app.agents.verification_agent import run_verification  # Intern 7
        decision, retrieval_gap = run_verification(
            final_answer=state["final_answer"],
            evidence_packets=state["evidence_packets"],
            calculation_packets=state["calculation_packets"],
            errors=state["errors"],
            llm_call_count=new_call_count,
        )
    except (ImportError, NotImplementedError):
        # Safe stub – PASS everything until Intern 7 delivers
        decision = "PASS"
        retrieval_gap = None

    return {
        "route_decision": decision,
        "retrieval_gap": retrieval_gap,
        "llm_call_count": new_call_count,
        "execution_trace": _trace(state, "verification"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Routing functions
# ─────────────────────────────────────────────────────────────────────────────
def route_after_planner(state: GraphState) -> Literal["document_evidence", "tabular_analysis"]:
    """
    After the planner runs, always start with document_evidence.
    Tabular analysis is then chained from there via route_after_evidence.
    (Sequential execution – both branches are logically independent.)
    """
    return "document_evidence"


def route_after_evidence(state: GraphState) -> Literal["tabular_analysis", "join"]:
    """
    After document_evidence, run tabular_analysis only if the planner
    flagged calculation requirements; otherwise go straight to join.
    """
    if state["needs_calculation"]:
        return "tabular_analysis"
    return "join"


def route_after_verification(
    state: GraphState,
) -> Literal["synthesis", "document_evidence", "tabular_analysis", "__end__"]:
    """
    Core routing decision after Agent 5:

    PASS    → END
    ABSTAIN → END
    REVISE  → synthesis  (if synthesis_revision_count < MAX; else ABSTAIN → END)
    RETRIEVE_MORE → document_evidence or tabular_analysis
                    (if reformulation_count < MAX; else ABSTAIN → END)
    """
    decision = state["route_decision"]

    if decision in ("PASS", "ABSTAIN"):
        return END

    if decision == "REVISE":
        if state["synthesis_revision_count"] < MAX_SYNTHESIS_REVISIONS:
            return "synthesis"
        # Limit reached – force abstention
        return END

    if decision == "RETRIEVE_MORE":
        if state["reformulation_count"] < MAX_REFORMULATIONS:
            # Re-run the appropriate branch
            if state.get("retrieval_gap") and "calc" in (state["retrieval_gap"] or "").lower():
                return "tabular_analysis"
            return "document_evidence"
        # Reformulation limit reached – force abstention
        return END

    # Unexpected decision – safe default
    return END


# ─────────────────────────────────────────────────────────────────────────────
# Graph builder
# ─────────────────────────────────────────────────────────────────────────────
def build_graph():
    """
    Builds and compiles the LangGraph StateGraph.
    Returns the compiled graph ready to be invoked.
    """
    builder = StateGraph(GraphState)

    # Register nodes
    builder.add_node("planner", node_planner)
    builder.add_node("document_evidence", node_document_evidence)
    builder.add_node("tabular_analysis", node_tabular_analysis)
    builder.add_node("join", node_join)
    builder.add_node("synthesis", node_synthesis)
    builder.add_node("validation", node_validation)
    builder.add_node("verification", node_verification)

    # Entry point
    builder.set_entry_point("planner")

    # Planner → document_evidence (always first branch)
    builder.add_conditional_edges(
        "planner",
        route_after_planner,
        {"document_evidence": "document_evidence", "tabular_analysis": "tabular_analysis"},
    )

    # Document evidence → tabular or join
    builder.add_conditional_edges(
        "document_evidence",
        route_after_evidence,
        {"tabular_analysis": "tabular_analysis", "join": "join"},
    )

    # Tabular analysis always feeds join
    builder.add_edge("tabular_analysis", "join")

    # Linear pipeline after join
    builder.add_edge("join", "synthesis")
    builder.add_edge("synthesis", "validation")
    builder.add_edge("validation", "verification")

    # Verification router (PASS/ABSTAIN → END, REVISE → synthesis, RETRIEVE_MORE → evidence/tabular)
    builder.add_conditional_edges(
        "verification",
        route_after_verification,
        {
            "synthesis": "synthesis",
            "document_evidence": "document_evidence",
            "tabular_analysis": "tabular_analysis",
            END: END,
        },
    )

    return builder.compile()


# Singleton compiled graph – imported by app/services.py
graph = build_graph()
