# DeepEval Quality Evaluation

The project uses two complementary evaluation layers:

1. `scripts/evaluate_expanded.py` performs deterministic checks for exact facts,
   calculations, citations, conflicts, abstention, latency and LLM-call counts.
2. `scripts/evaluate_deepeval.py` independently judges correctness, answer
   relevancy and faithfulness with DeepEval.

DeepEval does not replace the deterministic security, isolation, deduplication,
retrieval or calculation tests.

## Context limitation

The original expanded benchmark did not persist the exact retrieved chunk text.
The DeepEval runner therefore evaluates saved answers against the trusted full
text of their labeled gold source files. Reports label this clearly as
`oracle_gold_sources`. This supports source-grounded quality claims, but it must
not be described as runtime contextual precision or recall.

Future benchmark versions should persist ordered evidence IDs and retrieved
chunk text so DeepEval contextual precision, recall and relevancy can be added.

## Commands

Run a small pilot after the main benchmark is idle:

```powershell
.\venv\Scripts\python.exe .\scripts\evaluate_deepeval.py --system both --limit 5 --delay 20
```

Run all valid saved answers:

```powershell
.\venv\Scripts\python.exe .\scripts\evaluate_deepeval.py --system both --delay 20
```

Use Ollama as the judge when cloud quota is unavailable:

```powershell
.\venv\Scripts\python.exe .\scripts\evaluate_deepeval.py --judge ollama --system both --delay 0
```

Outputs:

- `evaluation/expanded/deepeval_results.json`
- `evaluation/expanded/deepeval_report.md`

The runner checkpoints after every metric, skips valid completed metric records,
and excludes rate-limit fallbacks and errored system answers.
