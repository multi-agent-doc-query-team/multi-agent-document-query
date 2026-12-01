# Evaluation status — 29 October 2026

## Verified checkpoint

| System | Valid completed cases | Correct | Technical failures |
|---|---:|---:|---:|
| Basic hybrid RAG | 100/100 | 80 | 0 |
| Five-agent RAG | 23/100 | 22 | 1 (D024) |

D023 abstained and remains an incorrect answer. It must not be silently replaced
by a successful rerun. D024 has no valid answer and may be retried.

## Blocking cause

The diagnostic request returned HTTP 429: Groq's 200,000-token daily limit for
the configured model/organization was exhausted. This is not evidence of a
malformed D024 plan. The earlier planner fallback obscured the actual error.

Provider quota/authentication failures now propagate immediately from the
planner. The evaluator does not retry exhausted daily/monthly quotas. These
changes passed an 83-test targeted regression suite; this is not a claim that
the complete repository test suite passed.

## Resume without restarting

Run from the repository root after quota is available:

```powershell
$env:GROQ_CHAT_MODEL='qwen/qwen3.8-27b'
.\venv\Scripts\python.exe -u scripts\evaluate_expanded.py --provider groq --system both --baseline-delay 2 --multi-delay 2 --stop-on-error --output-dir evaluation\clean-2026-10-29
```

Do not add `--rerun-incorrect`: completed wrong answers belong in the benchmark.
The runner skips valid completed rows and retries only technical failures or
missing cases. Keep the same model for a comparable run.

## Remaining work

1. Finish the 77 missing/failed multi-agent cases.
2. Review incorrect answers and measure coverage across all categories.
3. Run a five-case DeepEval pilot and inspect its scores/errors.
4. Run the full DeepEval evaluation against this directory with `--input-dir`.
5. Consolidate retrieval, ingestion, security, and quality evidence into the
   final report, leaving unmeasured values blank.

DeepEval has not started. These partial scores are not final resume claims.
Earlier evaluation outputs remain in `evaluation/archives/pre-clean-2026-10-29`.
