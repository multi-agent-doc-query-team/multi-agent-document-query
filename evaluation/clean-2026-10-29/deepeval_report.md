# DeepEval Quality Report

Judge: **groq:qwen/qwen3.8-27b**  
Context: **trusted gold-source text (oracle context)**  

> These scores measure answer quality against trusted source content. They do not replace the deterministic exact-answer, retrieval, security, or isolation tests.

## Baseline

Completed cases: **100**

| Metric | Evaluated | Mean score | Pass rate |
|---|---:|---:|---:|
| Answer Relevancy | 100 | 0.6600 | 66.00% |
| Faithfulness | 100 | 0.7400 | 74.00% |
| Correctness | 100 | 0.8060 | 80.00% |

## Multi Agent

Completed cases: **100**

| Metric | Evaluated | Mean score | Pass rate |
|---|---:|---:|---:|
| Answer Relevancy | 100 | 0.8598 | 82.00% |
| Faithfulness | 100 | 0.8534 | 73.00% |
| Correctness | 100 | 0.9720 | 99.00% |

## Interpretation limits

- The judge is probabilistic; repeat important comparisons and report variation.
- The judge must not be the only evidence for correctness claims.
- Runtime retrieval context was not persisted by the original benchmark, so this run uses trusted gold-source content.
- Use the custom evaluator for Recall@K, MRR, calculations, citations, conflicts, isolation, and deduplication.
