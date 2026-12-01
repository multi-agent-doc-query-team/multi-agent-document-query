import asyncio
from typing import Literal
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from pydantic import BaseModel, ValidationError
from app.evaluation.deepeval_runner import LangChainJudge


class Verdict(BaseModel):
    verdict: Literal["yes", "no"]


def setup_judge():
    model = MagicMock()
    with patch("app.evaluation.deepeval_runner.get_llm", return_value=model):
        judge = LangChainJudge("groq")
    error = RuntimeError("invalid tool name")
    error.body = {"error": {"code": "tool_use_failed"}}
    tool, json_model = MagicMock(), MagicMock()
    model.with_structured_output.side_effect = [tool, json_model]
    return judge, model, tool, json_model, error


def test_tool_name_failure_uses_strict_json_transport():
    judge, model, tool, json_model, error = setup_judge()
    tool.invoke.side_effect = error
    json_model.invoke.return_value = {"verdict": "yes"}
    assert judge.generate("Original rubric", Verdict).verdict == "yes"
    assert model.with_structured_output.call_args.kwargs == {"method": "json_mode"}
    prompt = json_model.invoke.call_args.args[0]
    assert "Original rubric" in prompt
    assert '"enum": ["yes", "no"]' in prompt


def test_json_transport_does_not_repair_invalid_verdict():
    judge, _, tool, json_model, error = setup_judge()
    tool.invoke.side_effect = error
    json_model.invoke.return_value = {"verdict": "borderline"}
    with pytest.raises(ValidationError):
        judge.generate("rubric", Verdict)


def test_other_provider_errors_do_not_trigger_transport_fallback():
    judge, model, tool, _, _ = setup_judge()
    tool.invoke.side_effect = RuntimeError("429 quota")
    with pytest.raises(RuntimeError, match="429"):
        judge.generate("rubric", Verdict)
    assert model.with_structured_output.call_count == 1


def test_async_transport_fallback():
    judge, _, tool, json_model, error = setup_judge()
    tool.ainvoke = AsyncMock(side_effect=error)
    json_model.ainvoke = AsyncMock(return_value={"verdict": "no"})
    assert asyncio.run(judge.a_generate("rubric", Verdict)).verdict == "no"
