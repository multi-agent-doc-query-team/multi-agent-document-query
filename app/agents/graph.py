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

Graph architecture (charter §2.7)
----------------------------------
planner ──┬──→ document_evidence ──┐
          └──→ tabular_analysis  ──┤ (parallel branches join here)
                                   ↓
                                  join → synthesis → validation → verification
                                                                       │
                             ┌── PASS/ABSTAIN → END                   │
                             ├── REVISE       → synthesis (≤1 time)   │
                             └── RETRIEVE_MORE→ document_evidence or  ┘
                                                tabular_analysis (≤2 reformulations)
"""

from __future__ import annotations

import operator

from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from langgraph.graph import END, StateGraph

from app.config import settings  # noqa: F401
from app.config import (
    MAX_LLM_CALLS,
    MAX_REFORMULATIONS,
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
    "MAX_SYNTHESIS_REVISIONS",
    "MAX_PLANNER_RESTARTS",
]

import logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)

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
    chat_history: List[Dict[str, str]]  # Sliding window of past messages for context
    llm_provider: str                   # Which model to use ("groq" or "ollama")

    # ── Agent outputs ────────────────────────────────────────────────────────
    planner_output: Optional[PlannerOutput]
    evidence_packets: Annotated[List[EvidencePacket], operator.add]
    calculation_packets: Annotated[List[CalculationPacket], operator.add]
    final_answer: Optional[FinalAnswer]

    # ── Counter fields (enforce hard limits) ─────────────────────────────────
    # Annotated[int, operator.add] means LangGraph will SUM the deltas returned
    # by parallel branches rather than overwriting with the last writer's value.
    llm_call_count: Annotated[int, operator.add]
    reformulation_count: int            # retrieval reformulations (≤ 2)
    synthesis_revision_count: int       # synthesis revisions      (≤ 1)
    planner_restart_count: int          # full planner restarts    (≤ 1)

    # ── Routing / trace ──────────────────────────────────────────────────────
    route_decision: Optional[Literal["PASS", "REVISE", "RETRIEVE_MORE", "ABSTAIN"]]
    retrieval_gap: Optional[str]        # precise gap for RETRIEVE_MORE
    needs_calculation: bool             # planner signals tabular branch required
    errors: List[str]                   # non-fatal warnings / error messages
    # Annotated[List[str], operator.add] means LangGraph will CONCATENATE the
    # trace entries returned by parallel branches (each node returns just its
    # own entry, not the full accumulated list).
    execution_trace: Annotated[List[str], operator.add]
    evidence_id_allowlist: Optional[List[str]]



# ─────────────────────────────────────────────────────────────────────────────
# Helper: safe initial state
# ─────────────────────────────────────────────────────────────────────────────
def make_initial_state(
    user_id: str,
    session_id: str,
    authorized_manifest: List[str],
    question: str,
    chat_history: List[Dict[str, str]] = None,
    llm_provider: str = "groq",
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
        chat_history=chat_history or [],
        llm_provider=llm_provider,
        # agent outputs
        planner_output=None,
        evidence_packets=[],
        calculation_packets=[],
        final_answer=None,
        # counters – all start at zero
        llm_call_count=0,
        reformulation_count=0,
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
    """Returns a one-element list with node_name.
    LangGraph concatenates this with the existing trace via the
    operator.add reducer defined on execution_trace.
    Each node must return only its OWN entry — never the full trace.
    """
    return [node_name]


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


def _safe_abstention(state: GraphState, reason: str) -> Dict[str, Any]:
    """Never publish an unverified draft when a retry cannot finish safely."""
    return {
        "final_answer": FinalAnswer(
            decision="ABSTAIN",
            answer_text="Insufficient verified evidence to answer this question.",
            missing_evidence=[reason],
        ),
        "route_decision": "ABSTAIN",
        "retrieval_gap": reason,
        "llm_call_count": 0,
        "execution_trace": ["safe_abstention"],
    }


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
    new_call_count = _guard_llm_calls(state, increment=1)
    try:
        from app.agents.planner import run_planner  # Intern 1

        planner_output = run_planner(
            question=state["question"],
            authorized_manifest=state["authorized_manifest"],
            user_id=state["user_id"],
            session_id=state["session_id"],
            llm_call_count=new_call_count,
            chat_history=state["chat_history"],
            llm_provider=state["llm_provider"],
        )
    except Exception as e:
        raise RuntimeError(f"Planner error: {e}")

    used_fallback = any(
        task.task_id == "T_FALLBACK" for task in planner_output.tasks
    )

    return {
        "planner_output": planner_output,
        "needs_calculation": bool(planner_output.calculation_requirements),
        "llm_call_count": 1,  # delta: planner always makes exactly 1 LLM call
        "execution_trace": _trace(
            state,
            "planner_fallback" if used_fallback else "planner",
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 1B – Chit-Chat Bypass
# ─────────────────────────────────────────────────────────────────────────────
def node_chitchat(state: GraphState) -> Dict[str, Any]:
    """
    Bypasses retrieval when planner detects conversational input.
    """
    from app.contracts import FinalAnswer
    planner_output = state["planner_output"]
    return {
        "final_answer": FinalAnswer(
            decision="PASS",
            answer_text=planner_output.chitchat_response or "Hello!",
            citations=[]
        ),
        "execution_trace": _trace(state, "chitchat"),
    }

# ─────────────────────────────────────────────────────────────────────────────
# Node 1C – Blocked Bypass
# ─────────────────────────────────────────────────────────────────────────────
def node_blocked(state: GraphState) -> Dict[str, Any]:
    """
    Bypasses retrieval when planner detects out-of-domain input.
    """
    from app.contracts import FinalAnswer
    planner_output = state["planner_output"]
    return {
        "final_answer": FinalAnswer(
            decision="PASS",
            answer_text=planner_output.blocked_response or "I cannot answer that question.",
            citations=[]
        ),
        "execution_trace": _trace(state, "blocked"),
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

    is_retry = state.get("route_decision") == "RETRIEVE_MORE"
    effective_reformulation_count = state["reformulation_count"]
    if is_retry:
        effective_reformulation_count += 1

    packets, new_reformulation_count, extra_llm_calls = run_document_agent(
        planner_output=state["planner_output"],
        user_id=state["user_id"],
        session_id=state["session_id"],
        authorized_manifest=state["authorized_manifest"],
        reformulation_count=effective_reformulation_count,
        llm_call_count=state["llm_call_count"],
        llm_provider=state["llm_provider"],
    )

    logger.debug(f"[document_evidence] Returning {len(packets)} evidence packets")
    for i, p in enumerate(packets):
        logger.debug(f"  Packet {i}: evidence_id={p.evidence_id}, doc_id={p.document_id}, score={p.relevance_score:.3f}")

    return {
        "evidence_packets": packets,  # delta only - reducer will concatenate
        "reformulation_count": new_reformulation_count,
        # Hybrid retrieval is deterministic; only reformulation invokes an LLM.
        "llm_call_count": extra_llm_calls,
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

    In the parallel graph this node is ALWAYS entered from the planner.
    If needs_calculation is False, it skips immediately with 0 LLM calls.
    """
    from app.agents.tabular_agent import run_tabular_agent  # late import

    # In the parallel graph, this node is always entered from the planner.
    # If no calculations are required, skip immediately — no LLM calls consumed.
    if not state["needs_calculation"]:
        logger.info("Tabular analysis: no calculation required by planner; skipping.")
        return {
            "calculation_packets": [],
            "llm_call_count": 0,  # delta: 0 LLM calls
            "execution_trace": _trace(state, "tabular_analysis_skipped"),
        }

    logger.info("node_tabular_analysis: Executing Agent 3 (Tabular)")
    
    # We assume the Tabular Agent no longer takes calculation_correction_count.
    packets, extra_llm_calls = run_tabular_agent(
        planner_output=state["planner_output"],
        user_id=state["user_id"],
        session_id=state["session_id"],
        authorized_manifest=state["authorized_manifest"],
    )

    logger.debug(f"[tabular_analysis] Returning {len(packets)} calculation packets")
    for i, p in enumerate(packets):
        logger.debug(f"  Packet {i}: operation={p.operation}, status={p.status}, source_file={p.source_file}")

    return {
        "calculation_packets": packets,  # delta only - reducer will concatenate
        # delta: actual LLM calls consumed
        "llm_call_count": extra_llm_calls,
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
    logger.debug(f"[join] Received evidence_packets: {len(state.get('evidence_packets', []))}, calculation_packets: {len(state.get('calculation_packets', []))}")
    
    errors = list(state["errors"])

    if not state["evidence_packets"] and not state["calculation_packets"]:
        errors.append("JOIN: no evidence or calculation packets received from either branch.")

    allowlist = [p.evidence_id for p in state["evidence_packets"]]
    logger.debug(f"[join] Allowlist: {allowlist}")

    return {
        "errors": errors,
        "execution_trace": _trace(state, "join"),
        "evidence_id_allowlist": allowlist,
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
    logger.debug(f"[synthesis] Received evidence_packets: {len(state.get('evidence_packets', []))}, calculation_packets: {len(state.get('calculation_packets', []))}, allowlist: {state.get('evidence_id_allowlist')}")
    
    if state["llm_call_count"] + 2 > MAX_LLM_CALLS:
        return _safe_abstention(state, "LLM budget cannot cover synthesis and verification.")
    new_call_count = _guard_llm_calls(state, increment=1)

    try:
        from app.agents.synthesis_agent import run_synthesis  # Intern 7
        final_answer = run_synthesis(
            evidence_packets=state["evidence_packets"],
            calculation_packets=state["calculation_packets"],
            planner_output=state["planner_output"],
            llm_call_count=new_call_count,
            evidence_id_allowlist=state["evidence_id_allowlist"],
            question=state["question"],
            chat_history=state["chat_history"],
            llm_provider=state["llm_provider"],
        )
    except (ImportError, NotImplementedError, Exception) as e:
        logger.error(f"Synthesis module crashed: {e}", exc_info=True)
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
        "llm_call_count": 1,  # delta: synthesis always makes exactly 1 LLM call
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
    before any semantic approval. Validation failures are fail-closed: an
    unexpected gate error becomes a validation error and can never silently
    approve an answer.
    """
    try:
        from app.validation.checks import run_validation  # Intern 8
        validation_errors = run_validation(
            final_answer=state["final_answer"],
            evidence_packets=state["evidence_packets"],
            calculation_packets=state["calculation_packets"],
            authorized_manifest=state["authorized_manifest"],
            user_id=state["user_id"],
            session_id=state["session_id"],
            tasks=state["planner_output"].tasks if state.get("planner_output") else [],
        )
    except Exception as exc:
        logger.exception("Deterministic validation gate failed")
        validation_errors = [
            "Deterministic validation could not be completed; answer approval is blocked. "
            f"Reason: {type(exc).__name__}."
        ]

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
    If the verifier is unavailable, fail closed with ABSTAIN.
    """
    final = state.get("final_answer")
    if final is None or final.decision == "ABSTAIN":
        return _safe_abstention(state, "No supported answer was produced.")
    if state["llm_call_count"] >= MAX_LLM_CALLS:
        return _safe_abstention(state, "LLM budget exhausted before semantic verification.")
    new_call_count = _guard_llm_calls(state, increment=1)

    try:
        from app.agents.verification_agent import run_verification  # Intern 7
        decision, retrieval_gap = run_verification(
            final_answer=state["final_answer"],
            evidence_packets=state["evidence_packets"],
            calculation_packets=state["calculation_packets"],
            errors=state["errors"],
            llm_call_count=new_call_count,
            llm_provider=state["llm_provider"],
        )
    except (ImportError, NotImplementedError) as exc:
        logger.exception("Grounding verifier is unavailable")
        decision = "ABSTAIN"
        retrieval_gap = (
            "Grounding verification could not be completed: "
            f"{type(exc).__name__}."
        )

    routing_state = dict(state, route_decision=decision, llm_call_count=new_call_count)
    if decision == "ABSTAIN" or (
        decision != "PASS" and route_after_verification(routing_state) == END
    ):
        result = _safe_abstention(state, retrieval_gap or "Retry limit reached without verified evidence.")
        result.update(llm_call_count=1, execution_trace=["verification", "safe_abstention"])
        return result

    return {
        "final_answer": final.model_copy(update={"decision": decision}),
        "route_decision": decision,
        "retrieval_gap": retrieval_gap,
        "llm_call_count": 1,  # delta: verification always makes exactly 1 LLM call
        "execution_trace": _trace(state, "verification"),
    }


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

    # Reserve synthesis and verification before admitting another retry.
    if state["llm_call_count"] + 2 > MAX_LLM_CALLS:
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
                if state.get("needs_calculation"):
                    return "tabular_analysis"
                # Prevent infinite loop if tabular_analysis would just skip
                return "document_evidence"
            return "document_evidence"
        # Reformulation limit reached – force abstention
        return END

    # Unexpected decision – safe default
    return END


# ─────────────────────────────────────────────────────────────────────────────
# Routing after planner
# ─────────────────────────────────────────────────────────────────────────────
def route_after_planner(state: GraphState) -> List[str]:
    planner_output = state.get("planner_output")
    if planner_output:
        if planner_output.query_type == "chitchat":
            return ["chitchat"]
        if planner_output.query_type == "blocked":
            return ["blocked"]
    # Parallel fan-out
    return ["document_evidence", "tabular_analysis"]


# ─────────────────────────────────────────────────────────────────────────────
# Graph builder
# ─────────────────────────────────────────────────────────────────────────────
def build_graph():
    """
    Builds and compiles the LangGraph StateGraph.

    Architecture (charter §2.7):
      planner ──┬──→ document_evidence ──┐
                └──→ tabular_analysis  ──┤  (true parallel branches)
                                         ↓
                                        join → synthesis → validation → verification

    document_evidence and tabular_analysis run in parallel because:
      - They operate on completely different data (text vs. tabular).
      - They share zero resources at runtime.
      - Ollama queues concurrent requests internally; no GPU contention.

    llm_call_count and execution_trace use operator.add reducers so LangGraph
    correctly accumulates deltas from parallel branches instead of last-write-wins.
    """
    builder = StateGraph(GraphState)

    # Register nodes
    builder.add_node("planner", node_planner)
    builder.add_node("chitchat", node_chitchat)
    builder.add_node("blocked", node_blocked)
    builder.add_node("document_evidence", node_document_evidence)
    builder.add_node("tabular_analysis", node_tabular_analysis)
    builder.add_node("join", node_join)
    builder.add_node("synthesis", node_synthesis)
    builder.add_node("validation", node_validation)
    builder.add_node("verification", node_verification)

    # Entry point
    builder.set_entry_point("planner")

    # ── Routing from planner ─────────────────────────────────────────────────
    # If blocked, goes straight to end.
    # Otherwise, parallel fan-out to document_evidence and tabular_analysis.
    builder.add_conditional_edges(
        "planner",
        route_after_planner,
        ["chitchat", "blocked", "document_evidence", "tabular_analysis"]
    )
    
    # Chit-chat and blocked skip the entire pipeline
    builder.add_edge("chitchat", END)
    builder.add_edge("blocked", END)

    # ── Both parallel branches converge at join ───────────────────────────────
    # LangGraph waits for BOTH to finish before executing join.
    builder.add_edge("document_evidence", "join")
    builder.add_edge("tabular_analysis", "join")

    # ── Linear pipeline after join ────────────────────────────────────────────
    builder.add_edge("join", "synthesis")
    builder.add_edge("synthesis", "validation")
    builder.add_edge("validation", "verification")

    # ── Verification router ───────────────────────────────────────────────────
    # PASS/ABSTAIN → END
    # REVISE       → synthesis (up to MAX_SYNTHESIS_REVISIONS times)
    # RETRIEVE_MORE→ targeted single branch (not full parallel re-run)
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
