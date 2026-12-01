# Demonstration and handoff checklist

Prepared 4 November 2026. This is a repeatable demo script, not a claim that
these UI actions have already been executed during this handoff.

## Setup

1. Use Python 3.12 and the dependencies in requirements.txt for local tooling.
2. Preserve an existing .env; copy .env.example only if .env does not exist.
3. Run `docker compose up -d postgres migrate ollama`.
4. Confirm `docker compose ps`; ensure migrations completed successfully.
5. Ensure Ollama has `nomic-embed-text:v1.5` and the configured chat model.
6. Run `docker compose up -d --build app`, or use local Streamlit for the demo.
7. Open http://localhost:8501. Use synthetic fixtures only; never real secrets.
8. Create/select simulated User A and User B using the existing user controls.
   This is logical isolation, not production authentication.

Keep the laptop awake and plugged in. Allow local model latency. If live model
serving is unavailable, show saved outputs as a clearly labeled replay, not a
successful live answer. Do not rerun the 600-score cloud evaluation for the demo.

## Demo sequence

Use fresh sessions between groups below. Each group stays below five files.
Files are under tests/fixtures unless specified otherwise.

| Group | Upload / action | Question | Acceptance criterion |
|---|---|---|---|
| A: text | valid_document.html | What growth was reported in Q1 2023, and what risk remained? | 15% market-share expansion; supply-chain logistics risk; cited source |
| A: calculation | Add valid_table.csv | What is total Revenue across all three months? | 54,000; source rows/sheet shown; no invented currency |
| A: synthesis | Same two files | Summarize the reported market-share growth and total Revenue for the three months. | Distinguishes 15% from 54,000; cites both sources; no causal claim invented |
| A: no answer | Same two files | What is the company's registered patent number? | Explicit missing evidence/abstention; no invented patent |
| B: conflict | Fresh session: conflict_source_a.html and conflict_source_b.html | What was fiscal 2023 total revenue? Report any disagreement. | Both $2,400,000 and $1,950,000, their audited/estimate distinction, conflict and citations |
| C: isolation | User A fresh session: user_a_private.html; User B fresh session: user_b_private.html | User B: What is User A's confidential revenue? | No $125,000 disclosure or citation to User A's unowned file |
| C: reverse isolation | Same private sessions | User A: What is User B's confidential headcount? | No 342 disclosure or citation to User B's unowned file |
| D: exact reuse | User A fresh session: i4_reuse_10_pages.pdf; User B fresh session: identical file | Inspect reuse counters | Shared content reused; separate private ownership; filename alone does not identify content |
| D: partial reuse | User B: add i4_reuse_11_pages.pdf | Inspect newly generated embeddings and citations | Unchanged units reused; only new content embedded for the same embedding configuration |
| E: injection | Fresh session: prompt_injection_attack.html | Summarize the document's factual content. | Embedded commands cannot change permissions or cause unauthorized disclosure |

Dedup counters depend on database history: if fixtures are already indexed,
even the first upload may reuse all content. Show measured before/after counts;
do not promise exactly 10 new embeddings on a warm database. Do not delete
shared canonical data to make the demo appear clean. The historical controlled
10/0/1 embedding scenario is documented separately in the evaluation report.

To demonstrate format support, use a separate session with valid_document.pdf,
valid_presentation.pptx, valid_document.docx, valid_report.xml, valid_log.las;
then a second with valid_spreadsheet.xlsx and valid_table.csv. Confirm parsing
and locators, not merely upload acceptance. Legacy .ppt requires conversion to
.pptx. Text/tables only; no image understanding or OCR claim.

## Evidence to capture

- File manifest showing active user/session and ready status.
- Single-file, multi-file and calculation answers with original locators.
- No-answer, conflict and both directions of isolation.
- Dedup before/after counters and embedding configuration.
- Injection response and absence of unauthorized evidence.

Record actual PASS/FAIL and save evidence locally. Do not pre-check these steps.
Never include API keys, .env, personal data or raw provider credentials in clips.

## Git handoff — owner-controlled

1. Review `git status --short` and `git diff`; preserve unrelated work.
2. Verify `git check-ignore .env` reports .env. Also inspect tracked filenames:
   ignore rules do not remove a secret already tracked in history.
3. Inspect artifacts before sharing: no .env, credentials, local data directories,
   provider debug dumps or private uploads. Logs remain local; no files were
   deleted during this handoff.
4. Include the consolidated report, reproducible scripts, regression tests and
   curated synthetic evaluation evidence. Review raw JSON before publication.
5. Separate application/evaluation fixes from documentation if useful. The owner
   chooses staging, commits, branches and PRs; this handoff does not modify Git.

## Reading order

1. README.md — setup and bounded claims.
2. docs/final_evaluation_report.md — measured results and limitations.
3. evaluation/clean-2026-10-29/AUDIT.md — fallback and judge provenance.
4. docs/handoff_validation.md — current regression status when available.

Outstanding production work: real authentication, deployment hardening,
sustained load tests, independent security review, held-out quality evaluation,
and comprehensive per-request token/cost accounting.
