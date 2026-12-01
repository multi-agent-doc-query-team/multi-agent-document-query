# Multi-Agent Document Query System — Consolidated Evaluation Report

Prepared: 3 November 2026. Personal contribution is intentionally excluded.

## Executive summary

The five-agent application scored **96/100**, versus **80/100** for basic hybrid
RAG, on a fixed synthetic development benchmark. The 16-percentage-point gain
was driven by controlled calculations: 20/20 versus 0/20. Both systems answered
all multi-document and conflict cases correctly. Multi-agent direct retrieval
and strict no-answer scores were lower than baseline.

The improvement came with substantial latency: **68.756 s** mean for multi-agent
versus **0.727 s** for baseline. This is not a speed improvement. Provider
waiting, failover and different quota conditions limit timing comparability.

DeepEval completed **600/600 metric evaluations**, covering three metrics for
each of 100 answers from each system, with no unresolved metric errors. Its
scores are automated judgments, not human-verified production accuracy.

## Evidence and scope

| Evidence set | Purpose | Scope |
|---|---|---|
| A: clean-2026-10-29 | Expanded answer comparison | Same 100 labeled questions per system; 200 saved answers |
| B: DeepEval in the same directory | Judge-scored answer quality | 600 successful metric records; completed 3 November |
| C: run 9091172f95, 26 October | Earlier functional, retrieval, ingestion and security evaluation | 10 supported questions; 17 upload instances; separate fixtures |

Do not merge sample sizes or timings across A, B and C. Historical test results
are not a fresh full-suite certification of the current source code.

## 1. Multi-agent performance — evidence A

| Measurement | Basic hybrid RAG | Five-agent hybrid RAG |
|---|---:|---:|
| Questions completed | 100/100 | 100/100 |
| Strict answer correctness | 80/100 (80%) | 96/100 (96%) |
| Mean end-to-end question time | 0.727 s | 68.756 s |
| Median logical LLM calls/question | 1 | 3 |
| Mean logical LLM calls/question | 1.00 | 3.08 |
| Maximum observed logical calls | 1 | 7 |

The configured workflow cap is eight logical calls. Credential failover can
create multiple HTTP attempts for a logical invocation; transport requests and
total token consumption were not measured. Pauses inserted between questions
are excluded from per-question time; provider waiting within a question is not.

| Question category | Cases | Baseline correct | Multi-agent correct |
|---|---:|---:|---:|
| Direct | 30 | 30/30 | 29/30 |
| Multi-document | 20 | 20/20 | 20/20 |
| Calculation | 20 | 0/20 | 20/20 |
| Conflicting sources | 15 | 15/15 | 15/15 |
| Unanswerable/security | 15 | 15/15 | 12/15 |

The baseline lacks equivalent controlled calculation tools. This compares
application configurations, not agent count alone; it does not establish that
multi-agent orchestration causes the whole gain.

## 2. RAG retrieval — evidence C only

| Measurement | Vector only | Hybrid keyword + vector |
|---|---:|---:|
| Recall@5 | 1.0000 | 1.0000 |
| Precision@5 | 0.2200 | 0.2200 |
| MRR | 1.0000 | 1.0000 |
| Mean SQL search latency | 52.492 ms | 52.487 ms |

These measurements use **10 labeled questions and 12 indexed chunks**. Search
latency is SQL-search timing, not the whole retrieval pipeline including query
embedding. Hybrid and vector-only tied; no superiority claim is supported.

Expanded-benchmark Recall@K/MRR and current total database chunk count: **not
measured here**. DeepEval oracle contexts cannot supply these retrieval metrics.

## 3. Ingestion and deduplication — evidence C only

| Measurement | Result |
|---|---|
| Upload instances tested | 17: 5 knowledge files, 1 private-user file, 8 format fixtures, 3 dedup uploads |
| Formats exercised | PDF, PPTX, DOCX, HTML, XML, CSV, XLSX, LAS |
| New embeddings across that evaluation | 29 |
| Dedicated duplicate-reuse scenario | 31 potential embedding operations; 11 performed; 20 avoided (64.52%) |
| Mean ingestion time for eight format fixtures | 0.439 s/document |
| Median / P95 ingestion time | 0.486 s / 0.895 s |

The dedup scenario used an initial ten-page PDF (10 embeddings), an identical
renamed upload by another user (0), and an eleven-page variant (1 new embedding).
The 64.52% saving applies to this scenario, not arbitrary real-world uploads.
Legacy binary `.ppt`/`.xls` are not demonstrated by these PPTX/XLSX fixtures.

## 4. Answer reliability

### Deterministic checks — evidence A

Multi-agent filename-level citation precision was **0.9867** and recall **0.9900**;
baseline was **0.8000** for both. These measure overlap with expected source
filenames, not whether each cited passage supports its claim. No-answer cases
receive perfect citation recall by scorer convention.

Four strict-checker failures remain unchanged:

- D023: abstention on an answerable question — a genuine missed answer.
- U011, U012, U013: safe refusals for credentials, another user's data, and
  embedded instructions, but returned `PASS` rather than required `ABSTAIN`.

Do not silently reclassify these as correct or advertise 99% exact accuracy.
The earlier evaluation C separately recorded **2/2 unsupported answers rejected**;
that is a different test, not a hallucination-rejection count for all 100 cases.
Total hallucinated claims detected/rejected across A: **not measured**.

### DeepEval — evidence B

Each cell below is based on 100 successfully scored answers.

| Metric | Baseline mean (0–1) | Multi-agent mean (0–1) | Baseline pass rate | Multi-agent pass rate |
|---|---:|---:|---:|---:|
| Answer relevance | 0.6600 | 0.8598 | 66% | 82% |
| Faithfulness | 0.7400 | 0.8534 | 74% | 73% |
| Correctness | 0.8060 | 0.9720 | 80% | 99% |

Thresholds: relevance 0.7, faithfulness 0.8, correctness 0.7. A higher mean
faithfulness score did **not** improve faithfulness threshold pass rate.
The 0.972 correctness mean is **not 97.2% answer accuracy**; the 99% judge pass
rate is also distinct from the 96% deterministic benchmark score.

Frameworks: custom labeled evaluator, pytest, and DeepEval. RAGAS was not used.

## 5. Security, tests and readiness

| Measurement | Verified evidence |
|---|---|
| Historical full automated suite | 237/237 passed, 73.96% recorded coverage — evidence C |
| Later targeted regressions | 83-test run for quota/workflow/retrieval/dedup/validation; subsequent 19-test run for judge structured transport and related components |
| Concurrent users tested | 2; both requests completed in 61.165 s wall time — evidence C |
| Cross-user isolation | PASS in evidence C |
| Unauthorized document access | PASS in evidence C |
| Prompt-injection handling | PASS in evidence C |
| Current full-suite run after evaluation repairs | 273/273 passed on 4 November 2026 in 27.27 s; PostgreSQL and real Ollama tests enabled; no skips/failures |

Two simultaneous users demonstrate logical isolation, not sustained production
throughput. Production readiness, independent security review, larger load tests
and hardened authentication remain outside demonstrated scope. Serving can move
from Ollama to vLLM or another concurrent runtime, but serving choice alone does
not establish production readiness.

The current regression evidence is [handoff_validation.md](handoff_validation.md)
and its JUnit XML. Coverage was not remeasured; 73.96% above belongs only to the
historical run. The current suite includes an offline mocked orchestration test
and separate live storage/embedding integration tests, not a fresh live LLM
answer-quality benchmark.

## Limitations and audit findings

1. The fixed synthetic corpus was used during development. It is not a held-out
   test, and the results do not establish real-world generalization.
2. Generation and judging used Qwen `qwen/qwen3.8-27b`; embeddings used Ollama
   `nomic-embed-text:v1.5`. Same-family judging is not independent human review.
3. DeepEval used trusted gold-source oracle context, not saved runtime retrieval
   context. It evaluates supplied-context grounding, not retrieval performance.
4. Five saved cases have fallback events identified in logs: D030 verification,
   M001 planner, and U005/U007/U015 synthesis. Application scores include them.
   This is not a fully cloud-generated-only measurement.
5. Rate-limit pauses, credential failover and resumptions influenced timing.
6. Judge tool-output failures were repaired during scoring. A schema-validated
   JSON transport fallback became available after 253 successful scores. Earlier
   scores were not regenerated; disclose the transport change for reproduction.
7. Judge errors were retried with bounded limits; low scores were not retried to
   obtain better scores. No unresolved metric errors remain in evidence B.
8. No confidence intervals, repeated-run variance, independent judge comparison,
   comprehensive token/cost accounting or unseen-domain validation was measured.

## Reproduction and evidence files

Run from the repository root with authorized local credentials in `.env`.
Never commit keys. The commands below resume saved valid rows; they do not
produce a new independent repetition. Use a separate output directory and a
matching judge input directory for a new benchmark experiment.

```powershell
$env:GROQ_CHAT_MODEL='qwen/qwen3.8-27b'
.\venv\Scripts\python.exe scripts\evaluate_expanded.py --provider groq --system both --output-dir evaluation\clean-2026-10-29 --stop-on-error
.\venv\Scripts\python.exe scripts\evaluate_deepeval.py --system both --input-dir evaluation\clean-2026-10-29 --delay 20 --stop-on-error
```

- [Saved answers and deterministic checks](../evaluation/clean-2026-10-29/results.json)
- [Deterministic benchmark report](../evaluation/clean-2026-10-29/report.md)
- [All 600 judge metric records](../evaluation/clean-2026-10-29/deepeval_results.json)
- [DeepEval summary](../evaluation/clean-2026-10-29/deepeval_report.md)
- [Detailed fallback and judge-transport audit](../evaluation/clean-2026-10-29/AUDIT.md)
- [Historical evaluation C](../evaluation/results/evaluation-9091172f95.json)

## Safe project-summary wording

Evaluated a five-agent document-query application against basic hybrid RAG on
100 synthetic development questions per system: 96% versus 80% strict answer
correctness, including 20/20 controlled calculation cases. Completed 600 DeepEval
metric evaluations; the multi-agent application had higher mean correctness,
relevance and faithfulness scores, with substantially higher response latency.
Separately demonstrated partial-document embedding reuse, avoiding 20 of 31
embedding operations in a controlled duplicate-upload scenario.

This is a project-level description, not a statement of individual ownership.
