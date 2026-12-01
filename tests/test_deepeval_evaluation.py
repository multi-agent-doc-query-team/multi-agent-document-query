from app.evaluation.deepeval_runner import (
    build_test_cases,
    is_valid_result,
    make_expected_output,
    summarize_scores,
)


def test_invalid_fallback_and_error_results_are_rejected() -> None:
    assert not is_valid_result({"answer": "AI Service Unavailable"})
    assert not is_valid_result({"answer": "valid", "error": "rate limited"})
    assert is_valid_result({"answer": "A supported answer."})


def test_expected_output_handles_answerable_and_unanswerable_questions() -> None:
    answerable = make_expected_output(
        {
            "answerable": True,
            "category": "calculation",
            "expected_terms": ["revenue"],
            "expected_numbers": [42.5],
        }
    )
    assert "revenue" in answerable
    assert "42.5" in answerable

    unanswerable = make_expected_output({"answerable": False})
    assert "must abstain" in unanswerable


def test_build_test_cases_uses_only_gold_source_context() -> None:
    questions = [
        {
            "question_id": "Q1",
            "category": "direct",
            "question": "Where?",
            "expected_terms": ["Kochi"],
            "expected_numbers": [],
            "gold_files": ["profile.html"],
            "answerable": True,
        }
    ]
    cases = build_test_cases(
        questions,
        {"Q1": {"answer": "Kochi [profile.html]"}},
        {"profile.html": "The headquarters is in Kochi.", "other.html": "Secret."},
        system_name="multi_agent",
    )
    assert len(cases) == 1
    assert cases[0].retrieval_context == ["The headquarters is in Kochi."]
    assert "Secret" not in " ".join(cases[0].retrieval_context)
    assert cases[0].metadata["context_kind"] == "oracle_gold_sources"


def test_summary_reports_mean_and_pass_rate() -> None:
    scores = {
        "Q1": {
            "category": "direct",
            "metrics": {"faithfulness": {"score": 1.0, "passed": True, "error": None}},
        },
        "Q2": {
            "category": "direct",
            "metrics": {"faithfulness": {"score": 0.5, "passed": False, "error": None}},
        },
    }
    summary = summarize_scores(scores)
    assert summary["cases"] == 2
    assert summary["overall"]["faithfulness"]["mean_score"] == 0.75
    assert summary["overall"]["faithfulness"]["pass_rate_percent"] == 50.0
