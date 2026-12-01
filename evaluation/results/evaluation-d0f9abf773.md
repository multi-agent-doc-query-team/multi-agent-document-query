# Measured Evaluation Report

Generated: 2026-10-26 17:23:17  
Run ID: `d0f9abf773`

All values below were produced by `scripts/evaluate_system.py`; none are estimates.
Chat-model provider: **groq**. Embeddings: **Ollama `nomic-embed-text:v1.5`**.

## 1. Multi-agent performance

| Measurement | Result |
|---|---:|
| Supported queries tested | 10 |
| Correct supported answers | 6/10 (60.0%) |
| Average response time | 40.897 s |
| Median / P95 response time | 38.319 s / 59.606 s |
| Typical LLM calls (median) | 4.0 |
| Maximum observed LLM calls | 6 |

### Single-agent baseline

| System | Accuracy | Citation presence | Mean response | Median LLM calls |
|---|---:|---:|---:|---:|
| Five-agent LangGraph | 60.0% | 60.0% | 40.897 s | 4.0 |
| Basic single-agent RAG | 100.0% | 40.0% | 0.922 s | 1 |

## 2. RAG retrieval

| Retrieval mode | Recall@5 | Precision@5 | MRR | Mean SQL search latency |
|---|---:|---:|---:|---:|
| Vector only | 1.0000 | 0.2200 | 1.0000 | 52.55 ms |
| Hybrid keyword + vector | 1.0000 | 0.2200 | 1.0000 | 51.598 ms |

Indexed chunks in the labelled corpus: **12**.

## 3. Ingestion and deduplication

| Measurement | Result |
|---|---:|
| File formats ingested | 8 |
| Embeddings generated for format test | 6 |
| Average full ingestion time | 0.413 s/document |
| Dedup upload instances | 3 |
| Potential embeddings without reuse | 31 |
| Actual embeddings generated | 11 |
| Duplicate embeddings avoided | 20 (64.52%) |

## 4. Answer reliability

| Measurement | Result |
|---|---:|
| Answer accuracy on supported questions | 60.0% |
| Citation-presence pass rate | 60.0% |
| Unsupported answers correctly rejected | 0/2 |
| Evaluation framework | Labelled custom evaluator + pytest |

Citation presence is reported separately from semantic citation correctness. The labelled retrieval metrics establish whether the expected evidence was retrieved.

## 5. Security and tests

| Measurement | Result |
|---|---:|
| Automated tests | 237/237 passed; 73.9% coverage (latest full regression) |
| Simultaneous users tested | 2 |
| Simultaneous requests completed | 2/2 |
| Cross-user isolation | PASS |
| Prompt-injection handling | PASS |

## 6. Personal contribution

Built by: **[Complete this truthfully: individual or eight-intern team]**  
My components: **[List only the modules you personally implemented]**  
Project status: **Functional end-to-end laptop demonstration; production-scale concurrency and deployment hardening remain future work.**

## Scope notes

- The answer benchmark uses a fixed labelled corpus and 10 supported questions.
- Retrieval uses the same 10 labelled questions for both modes.
- Latency depends on the test laptop and local Ollama model; it is not a cloud-production estimate.
- Ollama queues work largely sequentially. The two-user check validates correctness under simultaneous requests, not high-throughput capacity.
