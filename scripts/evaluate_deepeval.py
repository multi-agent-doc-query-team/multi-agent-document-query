"""Score saved expanded-benchmark answers with DeepEval.

Run this after or between expanded benchmark sessions. It does not regenerate
answers and checkpoints every metric result.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation.deepeval_runner import (  # noqa: E402
    LangChainJudge,
    build_metrics,
    build_test_cases,
    summarize_scores,
)

EXPANDED_DIR = PROJECT_ROOT / "evaluation" / "expanded"
QUESTIONS_PATH = EXPANDED_DIR / "questions.json"
ANSWERS_PATH = EXPANDED_DIR / "results.json"
OUTPUT_PATH = EXPANDED_DIR / "deepeval_results.json"
REPORT_PATH = EXPANDED_DIR / "deepeval_report.md"


def _source_contexts() -> dict[str, str]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evaluate_expanded import corpus

    contexts: dict[str, str] = {}
    for filename, payload, content_type in corpus():
        text = payload.decode("utf-8", errors="replace")
        if "html" in content_type or "xml" in content_type:
            text = BeautifulSoup(text, "lxml").get_text(" ", strip=True)
        contexts[filename] = text
    return contexts


def _load_checkpoint(provider: str, model: str, metric_names: list[str]) -> dict[str, Any]:
    if OUTPUT_PATH.exists():
        data = json.loads(OUTPUT_PATH.read_text(encoding="utf-8-sig"))
        if data.get("judge_provider") != provider or data.get("judge_model") != model:
            raise RuntimeError("Existing DeepEval checkpoint uses a different judge configuration.")
        return data
    return {
        "version": 1,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "judge_provider": provider,
        "judge_model": model,
        "context_kind": "oracle_gold_sources",
        "metrics_requested": metric_names,
        "systems": {"baseline": {}, "multi_agent": {}},
    }


def _save(data: dict[str, Any]) -> None:
    OUTPUT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _write_report(data: dict[str, Any]) -> None:
    lines = [
        "# DeepEval Quality Report",
        "",
        f"Judge: **{data['judge_provider']}:{data['judge_model']}**  ",
        "Context: **trusted gold-source text (oracle context)**  ",
        "",
        "> These scores measure answer quality against trusted source content. They do not replace the deterministic exact-answer, retrieval, security, or isolation tests.",
        "",
    ]
    for system_name in ("baseline", "multi_agent"):
        summary = summarize_scores(data["systems"].get(system_name, {}))
        lines.extend([
            f"## {system_name.replace('_', ' ').title()}",
            "",
            f"Completed cases: **{summary['cases']}**",
            "",
            "| Metric | Evaluated | Mean score | Pass rate |",
            "|---|---:|---:|---:|",
        ])
        for metric_name, metric in summary["overall"].items():
            lines.append(
                f"| {metric_name.replace('_', ' ').title()} | {metric['evaluated']} | "
                f"{metric['mean_score']:.4f} | {metric['pass_rate_percent']:.2f}% |"
            )
        lines.append("")
    lines.extend([
        "## Interpretation limits",
        "",
        "- The judge is probabilistic; repeat important comparisons and report variation.",
        "- The judge must not be the only evidence for correctness claims.",
        "- Runtime retrieval context was not persisted by the original benchmark, so this run uses trusted gold-source content.",
        "- Use the custom evaluator for Recall@K, MRR, calculations, citations, conflicts, isolation, and deduplication.",
    ])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _measure_with_retry(metric, case):
    """Retry transport/malformed judge output up to three times, never low scores."""
    from pydantic import ValidationError
    from langchain_core.exceptions import OutputParserException

    for attempt in range(3):
        try:
            return metric.measure(case)
        except Exception as error:
            message = str(error).casefold()
            body = getattr(error, "body", {})
            detail = body.get("error", body) if isinstance(body, dict) else {}
            code = detail.get("code") if isinstance(detail, dict) else None
            malformed = (
                isinstance(error, (ValidationError, OutputParserException))
                or code == "tool_use_failed"
                or "'code': 'tool_use_failed'" in message
            )
            temporary = any(value in message for value in ("429", "timeout", "connection"))
            if attempt == 2 or not (temporary or malformed):
                raise
            if "tokens per day" in message or "all configured cloud credentials" in message:
                raise
            print(f"Judge metric retry {attempt + 1}/2: {'malformed output' if malformed else 'temporary provider error'}", flush=True)
            time.sleep(25)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", choices=("groq", "ollama"), default="groq")
    parser.add_argument("--system", choices=("baseline", "multi", "both"), default="both")
    parser.add_argument("--input-dir", type=Path, default=EXPANDED_DIR)
    parser.add_argument("--category", choices=("direct", "multi_document", "calculation", "conflict", "unanswerable"))
    parser.add_argument("--metrics", default="correctness,answer_relevancy,faithfulness")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--delay", type=float, default=20.0)
    parser.add_argument("--stop-on-error", action="store_true")
    args = parser.parse_args()

    global QUESTIONS_PATH, ANSWERS_PATH, OUTPUT_PATH, REPORT_PATH
    QUESTIONS_PATH = args.input_dir / "questions.json"
    ANSWERS_PATH = args.input_dir / "results.json"
    OUTPUT_PATH = args.input_dir / "deepeval_results.json"
    REPORT_PATH = args.input_dir / "deepeval_report.md"

    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8-sig"))
    answers = json.loads(ANSWERS_PATH.read_text(encoding="utf-8-sig"))
    if args.category:
        questions = [item for item in questions if item["category"] == args.category]
    if args.limit is not None:
        questions = questions[: args.limit]

    metric_names = [value.strip() for value in args.metrics.split(",") if value.strip()]
    judge = LangChainJudge(args.judge)
    checkpoint = _load_checkpoint(args.judge, judge.model_name, metric_names)
    contexts = _source_contexts()
    systems = ("baseline", "multi_agent") if args.system == "both" else (("multi_agent",) if args.system == "multi" else ("baseline",))

    for system_name in systems:
        cases = build_test_cases(
            questions,
            answers.get(system_name, {}),
            contexts,
            system_name=system_name,
        )
        bucket = checkpoint["systems"][system_name]
        for position, case in enumerate(cases, start=1):
            question_id = str(case.metadata["question_id"])
            row = bucket.setdefault(
                question_id,
                {"question_id": question_id, "category": case.metadata["category"], "metrics": {}},
            )
            print(f"[{system_name} {position}/{len(cases)}] {question_id}", flush=True)
            for metric_name, metric in build_metrics(judge, metric_names).items():
                existing = row["metrics"].get(metric_name)
                if existing and existing.get("error") is None:
                    continue
                try:
                    _measure_with_retry(metric, case)
                    score = float(metric.score)
                    row["metrics"][metric_name] = {
                        "score": round(score, 6),
                        "threshold": float(metric.threshold),
                        "passed": score >= float(metric.threshold),
                        "reason": str(metric.reason or ""),
                        "error": None,
                    }
                except Exception as error:
                    row["metrics"][metric_name] = {
                        "score": None,
                        "threshold": float(metric.threshold),
                        "passed": False,
                        "reason": "",
                        "error": f"{type(error).__name__}: {error}",
                    }
                _save(checkpoint)
                _write_report(checkpoint)
                if args.stop_on_error and row["metrics"][metric_name].get("error"):
                    raise RuntimeError(
                        f"DeepEval stopped at {system_name}:{question_id}:{metric_name}; "
                        "checkpoint saved; inspect metric error before resuming."
                    )
                if args.delay:
                    time.sleep(args.delay)

    _write_report(checkpoint)
    print(json.dumps({"results": str(OUTPUT_PATH), "report": str(REPORT_PATH)}, indent=2))


if __name__ == "__main__":
    main()
