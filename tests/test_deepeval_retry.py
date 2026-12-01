from unittest.mock import MagicMock, patch
import pytest
from scripts.evaluate_deepeval import _measure_with_retry


def test_temporary_judge_error_retries_but_does_not_retry_low_score():
    metric = MagicMock()
    metric.measure.side_effect = [RuntimeError("429 temporary cooldown"), 0.2]
    with patch("scripts.evaluate_deepeval.time.sleep") as sleep:
        assert _measure_with_retry(metric, object()) == 0.2
    assert metric.measure.call_count == 2
    sleep.assert_called_once_with(25)


def test_exhausted_judge_capacity_stops_without_retry():
    metric = MagicMock()
    metric.measure.side_effect = RuntimeError("All configured cloud credentials are unavailable")
    with patch("scripts.evaluate_deepeval.time.sleep") as sleep:
        with pytest.raises(RuntimeError):
            _measure_with_retry(metric, object())
    sleep.assert_not_called()
    assert metric.measure.call_count == 1


def test_malformed_tool_output_retries_without_score_selection():
    metric = MagicMock()
    error = RuntimeError("invalid generated tool response")
    error.body = {"error": {"code": "tool_use_failed"}}
    metric.measure.side_effect = [error, 0.1]
    with patch("scripts.evaluate_deepeval.time.sleep"):
        assert _measure_with_retry(metric, object()) == 0.1
    assert metric.measure.call_count == 2


def test_malformed_output_stops_after_three_attempts():
    metric = MagicMock()
    error = RuntimeError("tool failed")
    error.body = {"error": {"code": "tool_use_failed"}}
    metric.measure.side_effect = error
    with patch("scripts.evaluate_deepeval.time.sleep") as sleep:
        with pytest.raises(RuntimeError):
            _measure_with_retry(metric, object())
    assert metric.measure.call_count == 3
    assert sleep.call_count == 2


def test_unrelated_bad_request_is_not_retried():
    metric = MagicMock()
    metric.measure.side_effect = ValueError("400 unsupported request parameter")
    with patch("scripts.evaluate_deepeval.time.sleep") as sleep:
        with pytest.raises(ValueError):
            _measure_with_retry(metric, object())
    sleep.assert_not_called()
