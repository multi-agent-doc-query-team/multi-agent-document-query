# Cloud credential failover

Configure authorized credentials locally using `GROQ_API_KEY`,
`GROQ_API_KEY_2`, `GROQ_API_KEY_3`, and `GROQ_API_KEY_4` (optional fifth:
`GROQ_API_KEY_5`). Never commit credentials. Identical values are deduplicated.

The same `GROQ_CHAT_MODEL` is used for every credential and both benchmark
systems. Structured and asynchronous calls use the same process-wide pool.
HTTP 401/403/429 and selected server failures disable that credential for the
current process. Each request tries each remaining credential at most once;
schema/validation errors do not cause rotation. Exhaustion raises a sanitized
error and preserves the benchmark checkpoint. Restart after quota replenishes
to make disabled credentials eligible again.

Use only credentials and capacity you are authorized to use, consistent with
the provider's terms. This does not add or guarantee provider capacity.

Limitations: no automatic cooldown/reactivation, no streaming support, and no
distributed coordination between separate application processes. Workflow
LLM-call counters track logical model invocations; transport attempts during
failover can exceed that count. Latency includes failed transport attempts.
Do not describe the logical eight-call limit as eight total HTTP requests.

Tests: `tests/test_llm_failover.py` covers bounded exhaustion, shared structured
state, async calls, secret-free exhaustion messages, and schema-error behavior.

The clean benchmark resumed at D024 without rerunning completed wrong answers.
Both baseline and multi-agent results must complete before final comparison.
