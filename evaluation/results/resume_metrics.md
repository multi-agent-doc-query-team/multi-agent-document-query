# Verified Project Metrics

Evaluation run: `9091172f95` on 26 October 2026  
Chat generation: Groq `qwen/qwen3.8-27b`  
Embeddings: Ollama `nomic-embed-text:v1.5`  

All values below are measured. The answer and retrieval benchmark uses a small,
purpose-built labelled corpus, so the sample size must be stated with the result.

## 1. Multi-agent performance

| Requested measurement | Verified answer |
|---|---|
| Average response time | 42.288 seconds across 10 supported questions |
| Typical LLM calls | Median 4 calls; mean 4; maximum observed 4; configured hard limit 8 |
| Queries tested | 10 supported questions, plus 4 reliability/security questions and 2 simultaneous-user requests |
| Baseline comparison | Yes. Five-agent RAG: 10/10 correct, 42.288 s mean, 4 median calls. Basic single-agent RAG: 10/10 correct, 0.648 s mean, 1 call. |

The benchmark did not show an accuracy advantage over basic RAG on this small,
simple corpus. It demonstrated the multi-agent system's additional authorization,
conflict handling, deterministic validation, citation control and abstention path,
at a substantial latency cost.

## 2. RAG retrieval

| Requested measurement | Vector only | Hybrid keyword + vector |
|---|---:|---:|
| Recall@5 | 1.0000 | 1.0000 |
| Precision@5 | 0.2200 | 0.2200 |
| MRR | 1.0000 | 1.0000 |
| Mean SQL search latency | 52.492 ms | 52.487 ms |
| Median SQL search latency | 53.276 ms | 51.782 ms |

Indexed chunks in the labelled retrieval corpus: **12**. Hybrid and vector-only
retrieval tied on this compact benchmark; no superiority claim is made.

## 3. Ingestion and deduplication

| Requested measurement | Verified answer |
|---|---|
| Documents/upload instances tested | 17 total: 5 labelled knowledge files, 1 private-user file, 8 format fixtures and 3 deduplication uploads |
| Formats tested | PDF, PPTX, DOCX, HTML, XML, CSV, XLSX and LAS |
| Embeddings generated | 29 new embeddings across the complete evaluation run |
| Duplicate embeddings avoided | 20 of 31 potential operations (64.52%) in the dedicated 10-page/10-page/11-page scenario |
| Average ingestion time | 0.439 seconds per document across the 8-format test; median 0.486 s; P95 0.895 s |

In the deduplication scenario, the first 10-page PDF generated 10 embeddings, an
identical renamed upload by another user generated 0, and an 11-page version
generated only 1 new embedding.

## 4. Answer reliability

| Requested measurement | Verified answer |
|---|---|
| Supported-answer accuracy | 10/10 (100%) on the labelled benchmark |
| Citation presence | 10/10 (100%) |
| Citation correctness | 10/10 (100%) against expected source filenames |
| Unsupported answers rejected | 2/2 |
| Evaluation framework | Custom labelled evaluator plus pytest; RAGAS and DeepEval were not used |

## 5. Security and tests

| Requested measurement | Verified answer |
|---|---|
| Automated tests | 237/237 passed |
| Application coverage | 73.96% branch-aware coverage |
| Concurrent users tested | 2 simultaneous users; both requests completed in 61.165 seconds wall time |
| Cross-user isolation | PASS |
| Prompt-injection handling | PASS |
| Unauthorized document access | PASS |

The two-user run demonstrates logical isolation under simultaneous requests. It
is not a production load test. Production serving should use vLLM or another
runtime designed for concurrent inference.

## 6. Personal contribution

| Requested field | Answer |
|---|---|
| Built by | Eight-intern team |
| My components |  |
| Project status | Functional end-to-end laptop demonstration; production-scale deployment and sustained-load testing remain future work |

Fill in **My components** only with modules you personally implemented. Do not
claim sole ownership of an eight-person team project.

## Resume-ready project bullet

Collaborated in an eight-intern team to build and evaluate a five-agent
LangGraph document-query system supporting eight file formats, PostgreSQL/
pgvector hybrid retrieval, Nomic embeddings, citation validation and
authorization-first user isolation; achieved Recall@5/MRR of 1.00 on a
10-question labelled benchmark, avoided 64.52% of embedding operations in a
partial-duplicate scenario, and passed 237 automated tests with 73.96% coverage.

