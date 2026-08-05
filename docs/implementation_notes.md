# Implementation Notes — Multi-Agent Document Query System

This document records the implementation details, design decisions, and usage guide for each intern's module. Refer to `docs/project_charter.md` for the full system specification.

---

## Intern 7 — UI, Evidence Synthesis & Verification

**Owner:** Intern 7 (Akash Prasanth)
**Files:** `app/main.py`, `app/agents/synthesis_agent.py`, `app/agents/verification_agent.py`, `app/styles.py`, `tests/test_ui_synthesis.py`

---

### 1. Streamlit UI (`app/main.py`)

#### 1.1 User Identity & Session Management

- Users enter a **Display Name** in the sidebar and click **▶ Start New Session**.
- A `user_id` (UUID) is retrieved or created in the `users` table via `get_or_create_user`.
- A fresh `session_id` (UUID) is created in the `sessions` table for every session.
- Both `user_id` and `session_id` are stored **server-side in `st.session_state`** — they are never accepted from user query text.
- Clicking **🔄 New Session** creates a fresh `session_id` while keeping the same `user_id`, and resets `chat_history` and `manifest_file_count`.
- When `session_id` changes, all session-scoped state (`chat_history`, `manifest_file_count`) is cleared immediately via `_reset_session_state()`.

#### 1.2 Multi-File Upload

- Supports **all 8 file types** required by the project charter:
  `PDF`, `PPT/PPTX`, `DOCX`, `CSV`, `XLS/XLSX`, `LAS`, `HTML/HTM`, `XML`
- Calls `validate_upload_request()` from `app/services.py` before any file is stored.
  - Enforces **5-file session limit** (via `MAX_FILES_PER_SESSION`).
  - Enforces **20 MB per-file size limit**.
  - Enforces tabular row limits (5,000 rows for CSV, XLS, LAS).
- If a file with the same SHA-256 hash is already uploaded by the user, it is **reused** (no re-ingestion). The user sees a ♻️ reuse notice.
- Files are stored in `user_files` and linked to the current `session_id` via `session_manifest_entries`.

#### 1.3 Document Manifest

- The **Your Documents** table is loaded live from the database (`user_files` joined to `session_manifest_entries` by `session_id` and `user_id`).
- No hardcoded or mock filenames are used.
- Columns shown: Document Name, Type, Status, Uploaded.

#### 1.4 Chat Q&A Interface

- Uses Streamlit's native `st.chat_message` and `st.chat_input` for a persistent chat-style interface.
- Chat history is stored in `st.session_state.chat_history` and rendered in full on every rerun.
- On each question:
  1. The **authorized manifest** (list of `user_file_id` strings for the session) is loaded from the DB.
  2. If the manifest is empty, the user is shown a friendly warning — no pipeline is called.
  3. Otherwise, `make_initial_state()` builds the `GraphState` and `graph.invoke()` runs the full Agent 1→2→3→4→5 pipeline (Intern 6's LangGraph).
  4. The resulting `FinalAnswer` is rendered with all five sections:
     - ✅ Confirmed Findings
     - 🔢 Calculated Results
     - ⚠️ Conflicting Sources (with both values and citations)
     - 🔍 Partial Answers
     - 📚 Citations
  5. If `decision == "ABSTAIN"` or `final_answer is None`, a friendly "I couldn't find a confident answer" message is shown.
  6. Validation warnings from Intern 8's gate are shown under **Notices**.
  7. An expandable **Agent trace** shows node execution order (for debugging).

#### 1.5 Session Isolation

- The DB queries for manifest (`_get_manifest_ids`) and document list (`_get_session_files`) always filter by **both** `user_id` and `session_id` — a user can never see another user's files.
- `graph.invoke()` receives the `authorized_manifest` directly from server-side state — it is never read from or influenced by the question text.

---

### 2. Agent 4 — Evidence Synthesis (`app/agents/synthesis_agent.py`)

#### 2.1 Inputs

| Parameter | Type | Source |
|---|---|---|
| `evidence_packets` | `List[EvidencePacket]` | Agent 2 (Document Evidence) |
| `calculation_packets` | `List[CalculationPacket]` | Agent 3 (Tabular Analysis) |
| `planner_output` | `Optional[PlannerOutput]` | Agent 1 (Planner) |
| `llm_call_count` | `int` | LangGraph state |
| `evidence_id_allowlist` | `Optional[Set[str]]` | Caller-provided (charter §1.4 step 9) |

#### 2.2 Evidence-ID Allowlist (Charter §1.4 step 9)

Before any evidence content is processed or sent to the LLM:
- `_filter_by_allowlist()` filters `evidence_packets` to only those whose `evidence_id` is in the `allowlist` set.
- Packets with unauthorized IDs are **silently rejected** (logged at WARNING level).
- If `allowlist=None`, all packets pass through (backward-compatible default).
- If `allowlist=set()` (empty), all packets are rejected → `ABSTAIN`.

#### 2.3 Output: `FinalAnswer`

Five structured sections:
1. `confirmed_findings` — text evidence from documents with citations
2. `calculated_findings` — results from tabular calculations
3. `conflicting_sources` — when two sources contradict each other
4. `partial_answers` — when evidence is incomplete
5. `missing_evidence` — what additional data would be needed

#### 2.4 LLM + Deterministic Fallback

- Tries `ChatOllama` (model: `settings.CHAT_MODEL`, default `llama3.1:8b`) first.
- On any LLM failure (connection error, JSON parse error, validation error), falls back to `_deterministic_synthesis()` which builds a structured answer directly from the packet fields.
- Always returns a schema-valid `FinalAnswer`.

#### 2.5 Config Note

The Ollama model is read from `settings.CHAT_MODEL` (not `OLLAMA_MODEL`) — matching the field name in `app/config.py`.

---

### 3. Agent 5 — Grounding and Verification (`app/agents/verification_agent.py`)

#### 3.1 Inputs

| Parameter | Type | Source |
|---|---|---|
| `final_answer` | `Optional[FinalAnswer]` | Agent 4 output |
| `evidence_packets` | `List[EvidencePacket]` | Accumulated from Agent 2 |
| `calculation_packets` | `List[CalculationPacket]` | Accumulated from Agent 3 |
| `errors` | `List[str]` | Intern 8's deterministic validation gate |
| `llm_call_count` | `int` | LangGraph state |

#### 3.2 Output

Returns `(decision, retrieval_gap)` tuple:
- `decision`: one of `"PASS"`, `"REVISE"`, `"RETRIEVE_MORE"`, `"ABSTAIN"`
- `retrieval_gap`: string description of what's missing (for `RETRIEVE_MORE`), or `None`

#### 3.3 Hard-Block Gate (Charter §1.4 step 11)

**Agent 5 can never return `PASS` if the deterministic gate raised errors.**

This is enforced in two places:
1. **Deterministic fallback path** (`_deterministic_verification`): returns `REVISE` immediately if `errors` list is non-empty.
2. **LLM path (post-LLM override)**: After the LLM returns its decision, if `errors` is non-empty and the LLM returned `PASS`, the decision is overridden to `REVISE` with a gap message. The LLM is advisory; the gate is authoritative.

#### 3.4 Routing Logic

| Condition | Decision |
|---|---|
| `final_answer` is `None` | `ABSTAIN` |
| `final_answer.decision == "ABSTAIN"` | `ABSTAIN` |
| `errors` list is non-empty | `REVISE` |
| No evidence + no calculations | `ABSTAIN` |
| Good answer with findings | `PASS` |

---

### 4. Test Suite (`tests/test_ui_synthesis.py`)

| Test ID | Class | What it tests |
|---|---|---|
| I7-U01 | `TestI7U01SessionState` | `session_id` creation, isolation, reset on session change |
| I7-U02 | `TestI7U02EvidenceAllowlist` | Allowlist filters E999, passes E1, rejects all on empty set |
| I7-U03 | `TestI7U03ConflictCalculationDisplay` | `FinalAnswer` 5-section schema, calc + conflict fields |
| I7-U04 | `TestI7U04Agent5Decisions` | All 4 routing decisions from deterministic path |
| I7-INT01 | `TestI7INT01GateIntegration` | Gate errors block PASS in both fallback and LLM path |
| I7-INT02 | `TestI7INT02FailureStates` | ABSTAIN on empty evidence, empty packets, None answer |
| I7-E2E01 | `TestI7E2E01UserJourney` | Full Agent 4 → Agent 5 pipeline for PASS, ABSTAIN, REVISE cases |

Run tests:
```powershell
.venv\Scripts\pytest tests/test_ui_synthesis.py -v
```

---

### 5. Demo Recovery Script

If the Streamlit app crashes or Ollama is not running, follow these steps:

**Step 1: Start Docker + PostgreSQL**
```powershell
docker-compose up -d
```

**Step 2: Start Ollama (if using local LLM)**
```powershell
ollama serve
ollama pull llama3.1:8b
ollama pull nomic-embed-text:v1.5
```

**Step 3: Launch the app**
```powershell
cd multi-agent-document-query
.venv\Scripts\streamlit run app/main.py
```

**Step 4: Use the app**
1. Enter your name in the sidebar and click **▶ Start New Session**.
2. Go to **📁 Upload Documents** — upload a PDF, DOCX, or CSV file.
3. Switch to **🔍 Ask Questions** — type a question and press Enter.
4. The AI pipeline will search, calculate, and synthesize an answer with citations.

**What to do if the answer is "ABSTAIN":**
- Check that your document was uploaded successfully (green status in the document table).
- Try rephrasing your question to be more specific.
- If Ollama is offline, the system uses deterministic fallback — answers may be less detailed.

---

## Other Interns

*(To be filled by respective interns)*

### Intern 1
*Pending.*

### Intern 2
*Pending.*

### Intern 3 — CSV, Excel, LAS Ingestion & Controlled Calculations

**Owner:** Intern 3  
**Files:** `app/ingestion/tabular.py`, `app/calculations/tools.py`, `app/ingestion/registry.py`, `tests/test_tabular_calculations.py`

#### 1. Ingestion Adapters (`app/ingestion/tabular.py`)

- **Normalized table schema**: Every table exposes a deterministic `table_id`, file/sheet identity, row and column counts, typed column metadata, normalized rows, formula policy, and format-specific metadata.
- **Stable row identity**: Every row contains a deterministic `row_id`, physical `row_number`, JSON-safe normalized `values`, and a source-specific `citation_locator`. Row identity includes table identity, physical position, and values, so duplicate values on different rows remain independently traceable.
- **Shared integration boundary**: Normalized rows are also exposed through `SourceUnit.metadata["rows"]`, allowing storage, chunking, retrieval, and calculation modules to consume row traceability without importing Intern 3's internal models.
- **Units policy**: CSV and Excel accept units only when explicitly declared in headers such as `Revenue [USD]` or `Depth (m)`. Missing units are not guessed. LAS units come from curve metadata. `unit_source` is `header`, `las_curve`, or `unspecified`.
- **`CSVParser`**: Parses `.csv` files, detects encoding, enforces the 5,000-row limit, and emits a table-identified `SourceUnit` with normalized row metadata.
- **`ExcelParser`**: Parses `.xlsx` and `.xls`, reads all sheets, and enforces a cumulative 5,000-row limit. Each sheet has independent table and row identities. For `.xlsx`, formula metadata records cell, formula text, cached displayed value, and availability without executing formulas. The policy is `cached_displayed_values_no_formula_execution`; missing cached values generate warnings. Merged ranges, hidden rows, and empty physical rows are recorded under `excel_structure`. Merged values remain at anchor cells, hidden-row values remain included, and empty-row positions are reported. Legacy `.xls` parsing remains available through pandas/xlrd, with a warning when openpyxl cannot inspect formula and structure metadata.
- **`LASParser`**: Parses Log ASCII Standard well logs, including header data, curve metadata and units, depth ranges, null markers, and depth-indexed records with row IDs and depth citations. Emits `SourceUnit` (`unit_type="las_interval"`).
- **`ParserRegistry` Integration**: All three parsers are registered in `app/ingestion/registry.py` for MIME types `text/csv`, `application/vnd.openxmlformats-officedocument.spreadsheetml.sheet`, `application/vnd.ms-excel`, and `application/vnd.las`.

#### 2. Controlled Calculations Engine (`app/calculations/tools.py`)

Implements 8 fixed, deterministic calculation tools for **Agent 3 (Tabular Analysis Agent)**:
1. `inspect_schema`: Returns column names, data types, row counts, null counts.
2. `filter_rows`: Applies criteria filtering (`==`, `>`, `<`, `>=`, `<=`, `!=`, `in`).
3. `sum_column`: Computes total sum of a numeric column.
4. `average_column`: Computes average of a numeric column.
5. `group_and_sum`: Performs group-by aggregation and sums target column.
6. `calculate_percentage_change`: Computes relative percentage change `((v2 - v1) / abs(v1)) * 100`.
7. `compare_columns`: Compares summary statistics across two columns.
8. `analyze_las_interval`: Computes curve metrics (min, max, mean, null count) within a depth interval.
- **Safety**: Rejects arbitrary SQL/Python string execution attempts and returns schema-validated `CalculationPacket` objects. Contract immutability is tracked separately under Intern 3 task 7.

#### 3. Test Coverage (`tests/test_tabular_calculations.py`)

- `I3-U01`: Row limits; deterministic table IDs; filename-independent identity; content-change identity; stable and unique row IDs; duplicate-row traceability; row-level `SourceUnit` exposure; explicit units without guessing.
- `I3-U02`: Excel multi-sheet identities and citations; formula/display metadata; no-formula-execution policy; merged ranges; hidden rows; empty-row handling.
- `I3-U03`: LAS curve metadata, authoritative units, null values, depth intervals, stable rows, and depth citations.
- `I3-U04`: Tool safety, column validation, divide-by-zero, rejection of unapproved operations.
- `I3-INT01`: Agent 3 tool handoff returning a schema-valid `CalculationPacket` with operation, inputs, filters, result, source rows, file, and sheet.


### Intern 4
*Pending.*

### Intern 5
*Pending.*

### Intern 6 (LangGraph Orchestration & Agents 1-3)

**Owner:** Intern 6
**Files:** `app/agents/graph.py`, `app/agents/planner.py`, `app/agents/document_agent.py`, `app/agents/tabular_agent.py`, `tests/test_langgraph_agents.py`

#### 1. Graph State (`app/agents/graph.py`)
- **Immutable Context:** `user_id`, `session_id`, `authorized_manifest`, `question`. These are set once by `make_initial_state` and never mutated by nodes.
- **Mutable Accumulators:** `evidence_packets`, `calculation_packets`, `errors`.
- **Counters:** `llm_call_count`, `reformulation_count`, `calculation_correction_count`, `synthesis_revision_count`, `planner_restart_count`.

#### 2. Nodes and Routing
- **Sequential Execution:** While the architecture diagram depicts Agent 2 (Document) and Agent 3 (Tabular) executing in parallel, they are currently implemented sequentially (`document_evidence` -> `tabular_analysis`). This is an intentional simplification for local Ollama setups, where parallel LLM calls can cause resource contention.
- **Routing:**
  - `route_after_planner` always routes to `document_evidence`.
  - `route_after_evidence` routes to `tabular_analysis` if `needs_calculation` is True; otherwise, it jumps to `join`.
  - `route_after_verification` routes to `END` on PASS or ABSTAIN, to `synthesis` on REVISE, and to `document_evidence`/`tabular_analysis` on RETRIEVE_MORE based on the `retrieval_gap`.

#### 3. Execution Limits and Retry Policy
- Defined centrally in `app/config.py`:
  - `MAX_LLM_CALLS = 8`: Hard cap on LLM interactions across the entire graph. Enforced by `_guard_llm_calls`.
  - `MAX_REFORMULATIONS = 2`: Maximum query reformulation attempts in Agent 2.
  - `MAX_CALC_CORRECTIONS = 1`: Maximum error correction attempts in Agent 3.
  - `MAX_SYNTHESIS_REVISIONS = 1`: Maximum times Agent 5 can reject Agent 4's answer.
- **Deferred Implementation:** The `planner_restart_count` exists in the state, but `MAX_PLANNER_RESTARTS` logic is intentionally deferred. Currently, the graph does not route back to the planner.

#### 4. Execution Trace Interpretation
- The `execution_trace` in the graph state records the sequence of visited nodes (e.g., `['planner', 'document_evidence', 'tabular_analysis', ...]`). This trace is essential for debugging routing logic and identifying where execution budgets are consumed.

#### 5. Task Mapping Note
- `EvidencePacket` currently does not contain a `task_id`. Agent 4 (Synthesis) synthesizes the provided evidence collectively. Task-to-evidence mapping is deferred or left as an enhancement for Intern 5 (Retrieval) if strict per-task verification is needed later.

### Intern 8
*Pending.*
