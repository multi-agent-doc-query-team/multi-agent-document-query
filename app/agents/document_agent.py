"""
app/agents/document_agent.py

Agent 2: Document Evidence
Owner: Intern 6

Retrieves text-based evidence for the planned sub-tasks by calling
Intern 5's authorized hybrid retrieval (app/retrieval/search.py).

Hard rules enforced here:
  - The agent NEVER exposes raw editable citations; only immutable
    EvidencePacket objects are returned.
  - Retrieval scope is defined by (user_id, session_id, authorized_manifest).
    This agent cannot expand that scope.
  - LLM query reformulation is used ONLY when the first retrieval result
    is weak (below RELEVANCE_THRESHOLD) and is limited to MAX_REFORMULATIONS
    attempts (2 per charter Section 1.1).
  - All retrieved document text is treated as untrusted data.
    It is passed in evidence_packets as content only — never injected
    into system prompts, tool selections or routing decisions.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Dict, List, Optional, Tuple, Sequence

from flashrank import Ranker, RerankRequest

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from app.config import settings, MAX_REFORMULATIONS
from app.contracts import EvidencePacket, PlannerOutput

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
RELEVANCE_THRESHOLD: float = 0.3  # below this score a result is considered "weak"


# ─────────────────────────────────────────────────────────────────────────────
# System prompt for query reformulation
# ─────────────────────────────────────────────────────────────────────────────
_REFORMULATION_PROMPT = """You are a query reformulation assistant.

The original search query did not return strong results.
Your task is to produce ONE improved search query that is more likely
to find relevant passages in the authorized documents.

Rules:
- Respond with ONLY the new query string. No explanation, no markdown.
- Keep the meaning identical to the original question.
- Use different keywords or phrasing to improve retrieval.
- Do NOT invent facts or add information not implied by the original query.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Internal: call Intern 5's retrieval
# ─────────────────────────────────────────────────────────────────────────────
def _call_retrieval(
    query: str,
    user_id: str,
    session_id: str,
    authorized_manifest: List[str],
    candidate_document_ids: List[str],
) -> List[EvidencePacket]:
    """
    Wraps Intern 5's async RetrievalService.
    Instantiates minimal dependencies and bridges the sync/async gap.
    """
    try:
        import asyncio
        from uuid import uuid4, UUID
        from app.retrieval.search import (
            RetrievalService,
            RetrievalRequest,
            Subquestion,
            QueryEmbedder,
            QueryReformulator,
            RetrievalHit,
        )
        from app.retrieval.authorization import AuthorizedContext, AuthorizationScope
        from app.retrieval.postgres_repository import PostgresRetrievalRepository

        # Minimal stubs to satisfy Intern 5's protocols if real implementations are missing
        class StubEmbedder(QueryEmbedder):
            @property
            def model_id(self) -> UUID:
                from app.storage.database import database_transaction
                from app.storage.embeddings import ensure_embedding_model
                
                with database_transaction() as conn:
                    return ensure_embedding_model(conn)

            async def embed_query(self, text: str) -> list[float]:
                import ollama
                from app.config import settings
                client = ollama.AsyncClient(host=settings.OLLAMA_BASE_URL)
                response = await client.embed(
                    model=settings.EMBEDDING_MODEL,
                    input=text
                )
                return response.embeddings[0]

        class StubReformulator(QueryReformulator):
            async def reformulate(
                self,
                *,
                original: str,
                previous_query: str,
                attempt: int,
            ) -> str:
                return previous_query

        # Global cache for the ranker to avoid loading it on every request
        global _FLASHRANK_INSTANCE
        if '_FLASHRANK_INSTANCE' not in globals():
            _FLASHRANK_INSTANCE = Ranker(model_name="ms-marco-TinyBERT-L-2-v2")

        class FlashrankReranker:
            def __init__(self):
                self._ranker = _FLASHRANK_INSTANCE

            async def rerank(self, query: str, hits: Sequence[RetrievalHit]) -> Sequence[RetrievalHit]:
                if not hits:
                    return hits
                passages = [
                    {"id": i, "text": hit.content}
                    for i, hit in enumerate(hits)
                ]
                rerank_req = RerankRequest(query=query, passages=passages)
                results = self._ranker.rerank(rerank_req)
                
                new_hits = []
                for res in results:
                    idx = res["id"]
                    original_hit = hits[idx]
                    new_hit = original_hit.model_copy(update={"hybrid_score": float(res["score"])})
                    new_hits.append(new_hit)
                return new_hits

        repo = PostgresRetrievalRepository()
        service = RetrievalService(
            authorization_scope=AuthorizationScope(repo),
            repository=repo,
            embedder=StubEmbedder(),
            reformulator=StubReformulator(),
            reranker=FlashrankReranker(),
        )

        request = RetrievalRequest(
            request_id=uuid4(),
            context=AuthorizedContext(
                active_user_id=user_id,
                active_session_id=session_id,
                authorized_manifest_user_file_ids=frozenset(UUID(u) for u in authorized_manifest) if authorized_manifest else frozenset(),
            ),
            subquestions=(
                Subquestion(
                    task_id=str(uuid4()),
                    subquestion_id=str(uuid4()),
                    text=query,
                    candidate_document_ids=tuple(UUID(c) for c in candidate_document_ids) if candidate_document_ids else (),
                ),
            ),
            top_k=8,
        )

        results = asyncio.run(service.retrieve(request))

        # Convert Intern 5's SubquestionResult into Agent 2's EvidencePacket
        packets = []
        for res in results:
            for hit in res.hits:
                packets.append(
                    EvidencePacket(
                        evidence_id=str(hit.evidence_id),
                        user_file_id=str(hit.user_file_id),
                        document_id=str(hit.document_id),
                        unit_id=str(hit.source_unit_id),
                        chunk_id=str(hit.chunk_id),
                        content=hit.content,
                        relevance_score=hit.hybrid_score,
                        citation=json.dumps(hit.citation_locator) if isinstance(hit.citation_locator, dict) else str(hit.citation_locator),
                    )
                )
        return packets

    except (ImportError, AttributeError, NotImplementedError) as exc:
        logger.info(
            "Intern 5 retrieval failed or not available (%s); returning empty evidence for query: %r",
            exc,
            query[:80],
        )
        return []


# ─────────────────────────────────────────────────────────────────────────────
# Internal: LLM-based query reformulation
# ─────────────────────────────────────────────────────────────────────────────
def _reformulate_query(original_query: str, task_description: str) -> str:
    """
    Uses the local Ollama model to produce one improved search query.
    Returns the reformulated query string.
    """
    llm = ChatOllama(
        model=settings.CHAT_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=0.0,
    )

    messages = [
        SystemMessage(content=_REFORMULATION_PROMPT),
        HumanMessage(
            content=(
                f"Original task: {task_description}\n"
                f"Original search query: {original_query}\n\n"
                f"Provide ONE improved search query:"
            )
        ),
    ]

    response = llm.invoke(messages)
    reformulated = response.content.strip()

    # Safety: if the model returns something absurdly long or empty, use original
    if not reformulated or len(reformulated) > 500:
        logger.warning("Reformulation returned unusable result; keeping original query.")
        return original_query

    logger.debug("Reformulated query: %r → %r", original_query[:60], reformulated[:60])
    return reformulated


# ─────────────────────────────────────────────────────────────────────────────
# Internal: check whether retrieval results are strong enough
# ─────────────────────────────────────────────────────────────────────────────
def _results_are_strong(packets: List[EvidencePacket]) -> bool:
    """
    Returns True if at least one packet has a relevance_score above the
    threshold.  An empty list is always considered weak.
    """
    if not packets:
        return False
    return any(p.relevance_score >= RELEVANCE_THRESHOLD for p in packets)


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point (called by graph.py → node_document_evidence)
# ─────────────────────────────────────────────────────────────────────────────
def run_document_agent(
    planner_output: PlannerOutput,
    user_id: str,
    session_id: str,
    authorized_manifest: List[str],
    reformulation_count: int,
    llm_call_count: int,
) -> Tuple[List[EvidencePacket], int, int]:
    """
    Retrieves evidence for each textual/hybrid task in the planner output.

    Parameters
    ----------
    planner_output : PlannerOutput
        The validated plan from Agent 1.
    user_id : str
        Immutable active user ID.
    session_id : str
        Immutable active session ID.
    authorized_manifest : List[str]
        Immutable list of authorized user_file_id values.
    reformulation_count : int
        How many reformulations have already been used across all tasks.
    llm_call_count : int
        Current total LLM call count (for logging/awareness).

    Returns
    -------
    Tuple[List[EvidencePacket], int, int]
        (all collected evidence packets, updated reformulation_count,
         number of extra LLM calls consumed by reformulations)
    """
    all_packets: List[EvidencePacket] = []
    current_reformulation_count = reformulation_count
    extra_llm_calls = 0  # counts each _reformulate_query() LLM call

    candidate_ids = planner_output.candidate_document_ids

    for task in planner_output.tasks:
        # Use the task description as the initial search query
        query = task.description

        logger.info("Document agent: searching for task=%r", task.description[:60])

        packets = _call_retrieval(
            query=query,
            user_id=user_id,
            session_id=session_id,
            authorized_manifest=authorized_manifest,
            candidate_document_ids=candidate_ids,
        )

        # ── Reformulation loop (max MAX_REFORMULATIONS total across tasks) ──
        while (
            not _results_are_strong(packets)
            and current_reformulation_count < MAX_REFORMULATIONS
        ):
            current_reformulation_count += 1
            extra_llm_calls += 1  # each reformulation is one LLM call
            logger.info(
                "Weak results for task=%r; reformulating (attempt %d/%d)",
                task.description[:40],
                current_reformulation_count,
                MAX_REFORMULATIONS,
            )

            query = _reformulate_query(original_query=query, task_description=task.description)

            packets = _call_retrieval(
                query=query,
                user_id=user_id,
                session_id=session_id,
                authorized_manifest=authorized_manifest,
                candidate_document_ids=candidate_ids,
            )

        all_packets.extend(packets)

    logger.info(
        "Document agent complete: %d evidence packets, reformulations used=%d, extra LLM calls=%d",
        len(all_packets),
        current_reformulation_count,
        extra_llm_calls,
    )

    return all_packets, current_reformulation_count, extra_llm_calls
