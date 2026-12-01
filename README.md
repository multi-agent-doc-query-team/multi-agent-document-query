# Multi-Agent Multi-Format Document Query System

A local-first RAG application that accepts mixed PDF, PPTX, DOCX, HTML, XML,
CSV, XLS/XLSX and LAS uploads, then answers natural-language questions from
one document or across the current session. It uses five logical AI agents
coordinated by LangGraph, deterministic parsing/calculation/validation,
PostgreSQL + pgvector, Ollama, and Streamlit.

## Non-negotiable guarantees

- **User and session isolation:** retrieval starts from the active user's
  `session_manifest_entries` and `user_files`; authorization is applied before
  keyword or vector ranking.
- **No redundant embeddings:** raw-file, normalized-document, source-unit and
  chunk SHA-256 identities allow exact and partial reuse. Embeddings are keyed
  by canonical chunk plus embedding-model configuration.
- **Grounded output:** citation ownership, authorized-document membership,
  calculation integrity, required-task coverage and prompt-injection echoes
  are checked deterministically before semantic verification.
- **Bounded agents:** at most 8 LLM calls per question, 2 retrieval
  reformulations, 1 synthesis revision and 1 planner restart.
- **Controlled calculations:** the model can select only approved operations;
  it cannot execute arbitrary SQL or Python.

## Supported files and limits

| Type | Extensions | Parser |
|---|---|---|
| PDF | `.pdf` | PyMuPDF |
| PowerPoint | `.pptx` | python-pptx |
| Word | `.docx` | python-docx |
| Web/XML | `.html`, `.htm`, `.xml` | Beautiful Soup, lxml, defusedxml |
| Tabular | `.csv`, `.xls`, `.xlsx` | pandas, xlrd, openpyxl |
| Well logs | `.las` | lasio |

The demo accepts up to **5 files per session**, **20 MB per file**, and
**5,000 tabular rows per file**. Legacy binary `.ppt` is not parsed directly;
save it as `.pptx` first.

## Quick start with Docker

Prerequisites: Docker Desktop and Git. The Compose stack supplies PostgreSQL,
pgvector and Ollama; Python 3.12 is only needed for local development.

```powershell
Copy-Item .env.example .env
docker compose up -d postgres migrate ollama
docker compose exec ollama ollama pull nomic-embed-text:v1.5
docker compose exec ollama ollama pull llama3.2:3b
docker compose up -d --build app
```

Open <http://localhost:8501>. Confirm the stack with:

```powershell
docker compose ps
python scripts/setup_check.py
```

Inside Compose, the application connects to `postgres:5432`. From the host,
local tools and tests connect to `localhost:5499`.

## Local development

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
Copy-Item .env.example .env
```

Start PostgreSQL and Ollama with Compose, then run the app locally:

```powershell
docker compose up -d postgres migrate ollama
streamlit run app/main.py
```

Ollama is the default and required demo provider. Groq remains an optional UI
fallback only when `GROQ_API_KEY` is configured.

## Verification

Fast tests without external services:

```powershell
pytest -q -m "not integration and not slow"
```

Full PostgreSQL + real Ollama run:

```powershell
$env:RUN_POSTGRES_TESTS="1"
$env:RUN_OLLAMA_TESTS="1"
$env:POSTGRES_HOST="localhost"
$env:POSTGRES_PORT="5499"
$env:OLLAMA_BASE_URL="http://localhost:11434"
pytest -q
```

The consolidated results and limitations are in
[docs/final_evaluation_report.md](docs/final_evaluation_report.md).
The latest full regression run passed **273/273 tests**, with PostgreSQL and
real Ollama embedding tests enabled, on 4 November 2026. See
[docs/handoff_validation.md](docs/handoff_validation.md) for evidence and scope.
On 100 synthetic development questions per system, strict answer correctness
was **96/100 for the five-agent application versus 80/100 for basic hybrid RAG**.
Mean recorded question time was **68.756 s versus 0.727 s**; this is a quality/
capability trade-off, not a speedup. Controlled calculation tools differ between
the systems, so the gain cannot be attributed to agent count alone.

All **600 DeepEval metric scores** completed: multi-agent mean correctness
**0.9720**, relevance **0.8598**, and faithfulness **0.8534**, versus **0.8060**,
**0.6600**, and **0.7400** for baseline. These are automated judge scores, not
production accuracy. Faithfulness pass rate was **73% versus 74%**, despite a
higher multi-agent mean. Five saved cases have logged fallback behavior.

The judge used the same Qwen model family and gold-source oracle context,
not recorded runtime retrieval context. The dataset was used during development;
it is not held out. See the [audit](evaluation/clean-2026-10-29/AUDIT.md) and
[quality report](evaluation/clean-2026-10-29/deepeval_report.md).

Historical retrieval/deduplication/security measurements are a separate run in
[evaluation/results/evaluation-9091172f95.md](evaluation/results/evaluation-9091172f95.md).
Do not combine its sample sizes or timings with the expanded benchmark.
For the live presentation, follow [docs/demo_handoff.md](docs/demo_handoff.md).

Cloud keys belong only in local `.env`, which Git ignores. Optional numbered
credentials and failover limits are documented in
[docs/cloud_key_failover.md](docs/cloud_key_failover.md). The workflow's eight-call
limit counts logical model invocations, not all HTTP attempts during failover.

## Architecture summary

1. Validate the file and detect its actual format.
2. Calculate the raw-file SHA-256 and reuse an exact file when possible.
3. Parse and normalize all readable text/tables deterministically.
4. Hash the normalized document, source units and chunks.
5. Reuse canonical content and embed only missing chunks with
   `nomic-embed-text:v1.5`.
6. Create a private `user_files` ownership record and current-session manifest.
7. Plan the question only over manifest IDs supplied by the server.
8. Run authorization-first hybrid retrieval and controlled tabular analysis.
9. Synthesize from an immutable evidence-ID allowlist.
10. Validate deterministically, verify grounding, and return a cited answer or
    abstain when evidence is missing.

For production concurrency, replace Ollama with vLLM or an equivalent batched
serving layer. The current laptop demo intentionally proves logical isolation
and correctness rather than concurrent throughput.
