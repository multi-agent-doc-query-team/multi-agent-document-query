# Measured Evaluation Report

Generated: 2026-10-26 17:40:23  
Run ID: `9091172f95`

All values below were produced by `scripts/evaluate_system.py`; none are estimates.
Chat-model provider: **groq**. Embeddings: **Ollama `nomic-embed-text:v1.5`**.

## 1. Multi-agent performance

| Measurement | Result |
|---|---:|
| Supported queries tested | 10 |
| Correct supported answers | 10/10 (100.0%) |
| Average response time | 42.288 s |
| Median / P95 response time | 44.477 s / 65.945 s |
| Typical LLM calls (median) | 4.0 |
| Maximum observed LLM calls | 4 |

### Single-agent baseline

| System | Accuracy | Citation presence | Mean response | Median LLM calls |
|---|---:|---:|---:|---:|
| Five-agent LangGraph | 100.0% | 100.0% | 42.288 s | 4.0 |
| Basic single-agent RAG | 100.0% | 100.0% | 0.648 s | 1 |

## 2. RAG retrieval

| Retrieval mode | Recall@5 | Precision@5 | MRR | Mean SQL search latency |
|---|---:|---:|---:|---:|
| Vector only | 1.0000 | 0.2200 | 1.0000 | 52.492 ms |
| Hybrid keyword + vector | 1.0000 | 0.2200 | 1.0000 | 52.487 ms |

Indexed chunks in the labelled corpus: **12**.

## 3. Ingestion and deduplication

| Measurement | Result |
|---|---:|
| File formats ingested | 8 |
| Total upload instances tested | 17 |
| Total embeddings generated during evaluation | 29 |
| Embeddings generated for format test | 6 |
| Average full ingestion time | 0.439 s/document |
| Dedup upload instances | 3 |
| Potential embeddings without reuse | 31 |
| Actual embeddings generated | 11 |
| Duplicate embeddings avoided | 20 (64.52%) |

## 4. Answer reliability

| Measurement | Result |
|---|---:|
| Answer accuracy on supported questions | 100.0% |
| Citation-presence pass rate | 100.0% |
| Citation correctness against expected source files | 100.0% |
| Unsupported answers correctly rejected | 2/2 |
| Evaluation framework | Labelled custom evaluator + pytest |

Citation correctness is scored against the expected source filename(s) for every supported question; the retrieval metrics separately establish whether the expected evidence was retrieved.

## 5. Security and tests

| Measurement | Result |
|---|---:|
| Automated tests | 237/237 passed; 73.96% coverage (live PostgreSQL and Ollama regression) |
| Simultaneous users tested | 2 |
| Simultaneous requests completed | 2/2 |
| Cross-user isolation | PASS |
| Prompt-injection handling | PASS |

## 6. Personal contribution

Built by: **Eight-intern team**  
My components:  
Project status: **Functional end-to-end laptop demonstration; production-scale concurrency and deployment hardening remain future work.**

## Scope notes

- The answer benchmark uses a fixed labelled corpus and 10 supported questions.
- Retrieval uses the same 10 labelled questions for both modes.
- Latency depends on this test laptop, the selected chat provider, local Ollama embeddings, network conditions, and provider rate limits; it is not a production capacity estimate.
- The two-user check validates simultaneous-request correctness and isolation, not sustained high-throughput capacity.
