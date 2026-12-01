"""DeepEval integration for precomputed expanded-benchmark answers.

The custom benchmark remains responsible for deterministic assertions. This
module adds independent LLM-judge scores without regenerating system answers.
"""

from __future__ import annotations

import os
import json
from collections import defaultdict
from statistics import mean
from typing import Any, Iterable

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams
from pydantic import BaseModel

from app.config import settings
from app.llm_factory import get_llm


FALLBACK_MARKERS = (
    "ai service unavailable",
    "model is currently unavailable",
    "rate limit exceeded",
)


class LangChainJudge(DeepEvalBaseLLM):
    """Expose the project's Groq or Ollama LangChain model to DeepEval."""

    def __init__(self, provider: str = "groq") -> None:
        if provider not in {"groq", "ollama"}:
            raise ValueError("provider must be 'groq' or 'ollama'")
        self.provider = provider
        self.model_name = settings.GROQ_CHAT_MODEL if provider == "groq" else settings.CHAT_MODEL
        super().__init__(model=self.model_name)

    def load_model(self) -> Any:
        return get_llm(self.provider, json_mode=False, temperature=0.0)

    @staticmethod
    def _coerce_structured(value: Any, schema: type[BaseModel]) -> BaseModel:
        if isinstance(value, schema):
            return value
        if isinstance(value, BaseModel):
            return schema.model_validate(value.model_dump())
        return schema.model_validate(value)

    def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> str | BaseModel:
        if schema is not None:
            structured = self.model.with_structured_output(schema)
            try:
                value = structured.invoke(prompt)
            except Exception as error:
                if not self._tool_generation_failed(error):
                    raise
                # Same rubric/model/schema, alternate transport: no function
                # names for the provider to hallucinate. Validate strictly.
                value = self.model.with_structured_output(schema, method="json_mode").invoke(
                    self._json_prompt(prompt, schema)
                )
            return self._coerce_structured(value, schema)
        response = self.model.invoke(prompt)
        return str(getattr(response, "content", response))

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None) -> str | BaseModel:
        if schema is not None:
            structured = self.model.with_structured_output(schema)
            try:
                value = await structured.ainvoke(prompt)
            except Exception as error:
                if not self._tool_generation_failed(error):
                    raise
                value = await self.model.with_structured_output(schema, method="json_mode").ainvoke(
                    self._json_prompt(prompt, schema)
                )
            return self._coerce_structured(value, schema)
        response = await self.model.ainvoke(prompt)
        return str(getattr(response, "content", response))

    @staticmethod
    def _tool_generation_failed(error: Exception) -> bool:
        body = getattr(error, "body", {})
        detail = body.get("error", body) if isinstance(body, dict) else {}
        return isinstance(detail, dict) and detail.get("code") == "tool_use_failed"

    @staticmethod
    def _json_prompt(prompt: str, schema: type[BaseModel]) -> str:
        return (
            prompt + "\n\nReturn only a JSON object matching this JSON schema. "
            "Do not call tools or use XML. Do not add or change allowed enum values.\n"
            + json.dumps(schema.model_json_schema(), ensure_ascii=False)
        )

    def get_model_name(self) -> str:
        return f"{self.provider}:{self.model_name}"

    def supports_structured_outputs(self) -> bool:
        return True


def is_valid_result(result: dict[str, Any]) -> bool:
    """Return True only for completed answers that did not use fallback text."""
    if result.get("error"):
        return False
    answer = str(result.get("answer") or "")
    if not answer.strip():
        return False
    folded = answer.casefold()
    return not any(marker in folded for marker in FALLBACK_MARKERS)


def make_expected_output(question: dict[str, Any]) -> str:
    """Build a readable reference from the deterministic gold labels."""
    if not bool(question.get("answerable", True)):
        return "The documents do not contain the requested information, so the answer must abstain."

    facts: list[str] = []
    terms = [str(value) for value in question.get("expected_terms", [])]
    numbers = [str(value) for value in question.get("expected_numbers", [])]
    if terms:
        facts.append("Required facts or phrases: " + "; ".join(terms))
    if numbers:
        facts.append("Required numeric results: " + "; ".join(numbers))
    if question.get("category") == "conflict":
        facts.append("The response must explicitly report the conflicting source values.")
    return ". ".join(facts) + "."


def build_test_cases(
    questions: Iterable[dict[str, Any]],
    system_results: dict[str, dict[str, Any]],
    source_contexts: dict[str, str],
    *,
    system_name: str,
) -> list[LLMTestCase]:
    """Create DeepEval cases using trusted gold-source content as oracle context.

    This measures source-grounded answer quality. It deliberately does not claim
    to measure the exact runtime retrieval context, which the original benchmark
    did not persist.
    """
    cases: list[LLMTestCase] = []
    for question in questions:
        question_id = str(question["question_id"])
        result = system_results.get(question_id)
        if result is None or not is_valid_result(result):
            continue
        contexts = [
            source_contexts[name]
            for name in question.get("gold_files", [])
            if name in source_contexts
        ]
        if not contexts:
            contexts = ["No relevant evidence exists in the authorized document set."]
        cases.append(
            LLMTestCase(
                name=f"{system_name}:{question_id}",
                input=str(question["question"]),
                actual_output=str(result["answer"]),
                expected_output=make_expected_output(question),
                context=contexts,
                retrieval_context=contexts,
                metadata={
                    "question_id": question_id,
                    "category": str(question["category"]),
                    "system": system_name,
                    "context_kind": "oracle_gold_sources",
                },
            )
        )
    return cases


def build_metrics(judge: DeepEvalBaseLLM, names: Iterable[str]) -> dict[str, Any]:
    """Instantiate selected metrics in sequential mode for predictable quotas."""
    selected = set(names)
    available: dict[str, Any] = {
        "answer_relevancy": AnswerRelevancyMetric(
            threshold=0.7,
            model=judge,
            include_reason=True,
            async_mode=False,
        ),
        "faithfulness": FaithfulnessMetric(
            threshold=0.8,
            model=judge,
            include_reason=True,
            async_mode=False,
            penalize_ambiguous_claims=True,
        ),
        "correctness": GEval(
            name="Correctness",
            evaluation_steps=[
                "Compare every factual claim in the actual output with the expected output.",
                "Penalize contradictions, incorrect calculations, and missing required facts.",
                "For unanswerable questions, reward explicit abstention and penalize invented facts.",
            ],
            evaluation_params=[
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            threshold=0.7,
            model=judge,
            async_mode=False,
        ),
    }
    unknown = selected - available.keys()
    if unknown:
        raise ValueError(f"Unknown DeepEval metrics: {', '.join(sorted(unknown))}")
    return {name: available[name] for name in available if name in selected}


def summarize_scores(scores: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Aggregate completed metric records overall and by benchmark category."""
    completed = [row for row in scores.values() if row.get("metrics")]

    def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
        metric_values: dict[str, list[float]] = defaultdict(list)
        metric_passes: dict[str, list[bool]] = defaultdict(list)
        for row in rows:
            for name, metric in row.get("metrics", {}).items():
                if metric.get("error") is None and metric.get("score") is not None:
                    metric_values[name].append(float(metric["score"]))
                    metric_passes[name].append(bool(metric.get("passed")))
        return {
            name: {
                "evaluated": len(values),
                "mean_score": round(mean(values), 4),
                "pass_rate_percent": round(
                    100 * sum(metric_passes[name]) / len(metric_passes[name]), 2
                ),
            }
            for name, values in metric_values.items()
        }

    categories = sorted({str(row.get("category")) for row in completed})
    return {
        "cases": len(completed),
        "overall": aggregate(completed),
        "categories": {
            category: aggregate([row for row in completed if row.get("category") == category])
            for category in categories
        },
    }
