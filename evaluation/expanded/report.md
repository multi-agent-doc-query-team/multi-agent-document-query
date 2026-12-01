# Expanded 100-Question Evaluation

Provider: **groq**  
Baseline completed: **100/100**  
Multi-agent completed: **89/100**  
Baseline failed attempts: **0**  
Multi-agent failed attempts: **11**

## Overall comparison

| System | Accuracy | Citation precision | Citation recall | Mean latency | Mean LLM calls |
|---|---:|---:|---:|---:|---:|
| Basic hybrid RAG | 80.0% | 0.8000 | 0.8000 | 1.458 s | 1.00 |
| Five-agent hybrid RAG | 96.63% | 1.0000 | 1.0000 | 37.427 s | 4.07 |

## Category breakdown

| Category | Questions | Baseline accuracy | Multi-agent accuracy | Baseline citation recall | Multi-agent citation recall |
|---|---:|---:|---:|---:|---:|
| Direct | 30 | 100.0% | 100.0% | 1.0000 | 1.0000 |
| Multi Document | 20 | 100.0% | 100.0% | 1.0000 | 1.0000 |
| Calculation | 20 | 0.0% | 100.0% | 0.0000 | 1.0000 |
| Conflict | 15 | 100.0% | 100.0% | 1.0000 | 1.0000 |
| Unanswerable | 15 | 100.0% | 25.0% | 1.0000 | 1.0000 |

## Interpretation guardrails

- This is a deterministic synthetic benchmark, not a production-domain survey.
- Report category sample sizes with every percentage.
- A higher-quality claim is justified only after both systems complete all 100 questions.
- Latency includes provider waiting and rate-limit effects.
