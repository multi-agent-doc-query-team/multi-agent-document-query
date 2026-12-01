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
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from app.config import settings, MAX_REFORMULATIONS, MAX_LLM_CALLS
from app.contracts import EvidencePacket, PlannerOutput

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
RELEVANCE_THRESHOLD: float = 0.3  # below this score a result is considered "weak"


# ─────────────────────────────────────────────────────────────────────────────
# Internal: call Intern 5's retrieval
# ─────────────────────────────────────────────────────────────────────────────
def _call_retrieval(
    query: str,
    user_id: str,
    session_id: str,
    authorized_manifest: List[str],
    candidate_document_ids: List[str],
    llm_provider: str,
    max_reformulations: int = 2,
) -> Tuple[List[EvidencePacket], int]:
    """
    Wraps Intern 5's async RetrievalService.
    Instantiates minimal dependencies and bridges the sync/async gap.
    """
    logger.debug(f"[_call_retrieval] ENTRY: query={query[:60]}, manifest={authorized_manifest}, candidates={candidate_document_ids}")
    try:
        import asyncio
        from uuid import uuid4, UUID
        from app.retrieval.search import (
            RetrievalService,
            RetrievalRequest,
            Subquestion,
            QueryEmbedder,
            QueryReformulator,
            RetrievalPolicy,
        )
        from app.retrieval.authorization import AuthorizedContext, AuthorizationScope
        from app.retrieval.postgres_repository import PostgresRetrievalRepository

        logger.debug(f"[_call_retrieval] Imports OK, creating repo/service...")

        # Real implementations using Ollama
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
                client = ollama.Client(host=settings.OLLAMA_BASE_URL)
                response = client.embed(model=settings.EMBEDDING_MODEL, input=[text])
                return response.embeddings[0]

        class StubReformulator(QueryReformulator):
            async def reformulate(
                self,
                *,
                original: str,
                previous_query: str,
                attempt: int,
            ) -> str:
                from langchain_core.messages import HumanMessage
                from app.config import settings
                from app.llm_factory import get_llm
                
                from pathlib import Path
                _PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
                _PROMPT_TEMPLATE = (_PROMPTS_DIR / "document_reformulation_prompt.md").read_text(encoding="utf-8")
                
                llm = get_llm(llm_provider, json_mode=False, temperature=0.0)
                prompt = _PROMPT_TEMPLATE.format(attempt=attempt, original=original, previous_query=previous_query)
                response = llm.invoke([HumanMessage(content=prompt)])
                return response.content.strip()

        repo = PostgresRetrievalRepository()
        service = RetrievalService(
            authorization_scope=AuthorizationScope(repo),
            repository=repo,
            embedder=StubEmbedder(),
            reformulator=StubReformulator(),
            policy=RetrievalPolicy(max_reformulations=max_reformulations),
        )

        logger.debug(f"[_call_retrieval] Service created, building request...")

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
            minimum_score=settings.RETRIEVAL_MINIMUM_SCORE,
        )

        logger.debug(f"[_call_retrieval] Request built, calling service.retrieve...")
        results = asyncio.run(service.retrieve(request))

        logger.debug(f"[_call_retrieval] Retrieved {len(results)} subquestion results")
        for i, res in enumerate(results):
            logger.debug(f"  Subquestion {i}: task_id={res.task_id}, status={res.status}, hits={len(res.hits)}")
            for j, hit in enumerate(res.hits):
                logger.debug(f"    Hit {j}: evidence_id={hit.evidence_id}, score={hit.hybrid_score:.3f}")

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
                        citation=f"[{hit.original_filename}] {hit.citation_locator.get('citation', str(hit.citation_locator)) if isinstance(hit.citation_locator, dict) else str(hit.citation_locator)}",
                    )
                )
        logger.debug(f"[_call_retrieval] Returning {len(packets)} evidence packets")
        extra_calls = sum(max(0, res.retrieval_attempts - 1) for res in results)
        return packets, extra_calls

    except Exception as exc:
        logger.error(f"[_call_retrieval] Failed: {exc}", exc_info=True)
        return [], 0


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
    llm_provider: str = "groq",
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
        
        # Execute retrieval via Intern 5 wrapper
        packets, attempts = _call_retrieval(
            query=task.description,
            user_id=user_id,
            session_id=session_id,
            authorized_manifest=authorized_manifest,
            candidate_document_ids=candidate_ids,
            llm_provider=llm_provider,
            max_reformulations=max(0, min(
                MAX_REFORMULATIONS - current_reformulation_count,
                MAX_LLM_CALLS - llm_call_count - extra_llm_calls - 2,
            )),
        )
        
        logger.debug(f"[document_agent] _call_retrieval returned {len(packets)} packets for task={task.task_id}")
        for i, p in enumerate(packets):
            logger.debug(f"  Packet {i}: evidence_id={p.evidence_id}, score={p.relevance_score:.3f}")

        # The retrieval service (_retrieve_subquestion) internally handles 
        # reformulations via the provided QueryReformulator (StubReformulator).
        # We add the extra LLM calls to our budget counters.
        extra_llm_calls += attempts
        current_reformulation_count += attempts
        all_packets.extend(packets)

    logger.info(
        "Document agent complete: %d evidence packets, reformulations used=%d, extra LLM calls=%d",
        len(all_packets),
        current_reformulation_count,
        extra_llm_calls,
    )

    return all_packets, current_reformulation_count, extra_llm_calls
