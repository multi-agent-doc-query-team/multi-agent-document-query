# DeepEval Quality Report

Judge: **groq:llama-3.3-70b-versatile**  
Context: **trusted gold-source text (oracle context)**  

> These scores measure answer quality against trusted source content. They do not replace the deterministic exact-answer, retrieval, security, or isolation tests.

## Baseline

Completed cases: **0**

| Metric | Evaluated | Mean score | Pass rate |
|---|---:|---:|---:|

## Multi Agent

Completed cases: **0**

| Metric | Evaluated | Mean score | Pass rate |
|---|---:|---:|---:|

## Interpretation limits

- The judge is probabilistic; repeat important comparisons and report variation.
- The judge must not be the only evidence for correctness claims.
- Runtime retrieval context was not persisted by the original benchmark, so this run uses trusted gold-source content.
- Use the custom evaluator for Recall@K, MRR, calculations, citations, conflicts, isolation, and deduplication.
