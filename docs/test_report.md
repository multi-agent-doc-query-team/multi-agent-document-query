# Verified Test and Quality Report

**Verification date:** 26 October 2026

**Runtime:** Windows, Python 3.12.10, PostgreSQL 16 + pgvector, Ollama 0.40.4

**Embedding model:** `nomic-embed-text:v1.5` (768 dimensions)

## Final result

| Check | Result |
|---|---:|
| Collected tests | 237 |
| Passed with PostgreSQL and real Ollama enabled | **237** |
| Failed | **0** |
| Skipped | **0** |
| Total application coverage | **73.96%** |
| Fast non-service suite | 205 passed in 37.18 s |
| Full live suite with coverage | 237 passed in 99.94 s |

The live command enabled both `RUN_POSTGRES_TESTS=1` and
`RUN_OLLAMA_TESTS=1`, used PostgreSQL on `localhost:5499`, and used Ollama on
`localhost:11434`. It therefore exercised real pgvector persistence and real
Nomic embeddings rather than mocks.

## Coverage by capability

| Capability | Verified behavior |
|---|---|
| Upload validation | Type, size, file count and 5,000-row limits |
| Parsing | PDF, PPTX, DOCX, HTML, XML, CSV, XLS, XLSX and LAS |
| Excel fidelity | Merged headers, hidden/empty rows, formulas and displayed values |
| LAS fidelity | Depth interval, units, null marker, curves and unitless data |
| Deduplication | Raw file, normalized document, source unit, chunk and embedding reuse |
| Partial reuse | A 10-page PDF reused inside an 11-page PDF; only the new page is embedded |
| Isolation | Different users and different sessions cannot retrieve each other's data |
| Retrieval | Authorization-first keyword/vector hybrid ranking and bounded reformulation |
| Calculations | Approved deterministic tools, input validation, units and source rows |
| Agents | Planner manifest restriction, parallel evidence/calculation branches, join and limits |
| Grounding | Evidence allowlist, citation ownership, task coverage and calculation integrity |
| Safety | Prompt-injection text treated as document data; unsupported answers abstain |
| Deployment | Migrations, pgvector schema, Ollama embeddings and Compose service addressing |

## Duplicate-reuse demonstration

The database integration test uploads three logical inputs:

1. User A uploads a 10-page PDF: 10 new chunks/embeddings.
2. User B uploads the same content under another filename: 0 new embeddings.
3. User B uploads an 11-page version whose first 10 pages match: 10 chunks are
   reused and only 1 new chunk/embedding is created.

The canonical store contains 11 embeddings instead of the 31 that naive
per-upload embedding would create: **20 embedding operations avoided (64.5%)**
for this scenario.

## Performance facts and limits

- The full automated live suite with branch coverage completed in **99.94 seconds** on the test
  laptop; this is a QA-suite duration, not end-user query latency.
- A five-run median parser benchmark across eight representative fixture types
  produced 13 source units, with a mean per-document median of **3.65 ms** and
  an overall median of **2.21 ms**. Reproduce it with
  `python scripts/benchmark_parsers.py`.
- Maximum LLM calls per question: **8**. A normal evidence question uses the
  planner, evidence agent, synthesis agent and verification agent; retries and
  calculations increase the count within the hard cap.
- A real upload-to-answer Ollama smoke run completed ingestion in **0.033 s**
  and the cited query in **61.392 s**, using **6 LLM calls** and returning PASS.
  This is one reproducible sample (`python scripts/benchmark_live_query.py`),
  not a statistically valid average. The earlier configuration took 154.805 s
  and 8 calls; aligning the hybrid sufficiency threshold and supplying planned
  task IDs to synthesis reduced this sample by **60.3%**.
- A labelled 10-question benchmark using Groq Qwen chat generation and local
  Ollama Nomic embeddings measured **Recall@5 1.0000**, **MRR 1.0000**, and
  **Precision@5 0.2200** for both vector-only and hybrid retrieval on this
  compact corpus. Mean SQL search latency was **52.492 ms** for vector-only and
  **52.487 ms** for hybrid search.
- The five-agent workflow answered **10/10 supported questions correctly** with
  **100% expected-source citation correctness**, a mean response time of
  **42.288 s**, and a median of **4 LLM calls**. The basic single-agent baseline
  also answered 10/10 correctly, but averaged **0.648 s** and one LLM call.
- Two simultaneous user requests completed successfully. This validates logical
  isolation under simultaneous requests, not production throughput. Production
  should replace laptop-oriented serving with vLLM or another concurrent runtime.

## Repairs made during final verification

- Added `.xls` to accepted upload extensions.
- Corrected merged Excel header detection and preservation of physical rows.
- Combined LAS header context and records into one retrievable interval unit.
- Returned real deterministic calculation findings instead of placeholders.
- Increased retrieval reformulation allowance to the approved maximum of two.
- Corrected the Compose application database address to `postgres:5432`.
- Made Ollama the default UI and service provider.
- Changed deterministic validation/verifier fallbacks to fail closed.
- Corrected completed query responses from `processing` to `success`.
- Isolated a global parser mock that previously contaminated later tests.

## Remaining honest limitations

- Legacy binary `.ppt` requires conversion to `.pptx`.
- Scanned/image-only documents are outside the text/table-only project scope.
- The Streamlit interface is not included in Python line coverage because it is
  an interactive UI; its service handoffs and answer contracts are tested.
- Quality comparison against a single-agent RAG baseline still requires a
  labelled evaluation dataset and an agreed grading rubric.
