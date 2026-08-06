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

### Intern 1 — HTML & XML Ingestion Adapters

**Owner:** Intern 1
**Files:** `app/ingestion/html_xml.py`, `tests/test_html_xml.py`, `tests/test_end_to_end.py`
**Dependencies:** `app/ingestion/registry.py` (Intern 2), `app/contracts.py`

---

#### 1. Overview

Intern 1 implements two deterministic document adapters — `HTMLParser` and `XMLParser` — that convert raw HTML and XML files into normalized `ParsedDocument` objects. Both parsers:

- Are registered with Intern 2's `ParserRegistry` at module import time under the MIME types they handle.
- Return `ParsedDocument` objects that satisfy Intern 2's `ParserAdapter` protocol contract.
- Never execute document content as code (no `eval`, no external entity resolution, no JavaScript rendering).
- Produce stable, deterministic `document_id` and `unit_id` values from SHA-256 content hashes, so re-ingesting an unchanged file always returns identical IDs.

---

#### 2. Supported HTML Structures

**Parser class:** `HTMLParser`
**Backend:** [BeautifulSoup](https://pypi.org/project/beautifulsoup4/) (primary: `lxml`; fallback: `html.parser`)
**Registered MIME types:** `text/html`
**Size limit:** 20 MB (raises `Exception` for oversized inputs)

| HTML Element     | Handling                                                                                           |
|------------------|----------------------------------------------------------------------------------------------------|
| `<h1>`–`<h6>`    | Treated as section boundary markers. Text becomes the section title and appears in `citation_locator` as `"Section: <title>"`. |
| `<p>`            | Text extracted and appended to the current section's content block.                                |
| `<ul>`, `<ol>`   | Items prefixed with `- ` (unordered) or `1. ` (ordered). Nested lists are flattened.              |
| `<li>`           | Extracted only as part of their parent `<ul>`/`<ol>` — never double-processed via `processed_ids` guard. |
| `<a>`            | Formatted as `[Link: <text>](<href>)` and appended to the current section's content.              |
| `<table>`        | Extracted separately as its own `SourceUnit`. Headers from `<thead>`/`<th>` rows; data from `<tbody>`/`<td>`. Represented as a CSV-like text block. |
| `<script>`       | **Stripped before any extraction.** Content never reaches normalized output.                       |
| `<style>`        | **Stripped before any extraction.** Content never reaches normalized output.                       |

**Section boundary strategy:**
- Parsing starts in an implicit `"Document Start"` section.
- Each heading tag (`h1`–`h6`) finalizes the current section (flushing it as a `SourceUnit`) and opens a new section named after the heading text.
- Tables always trigger a section finalization before being emitted as their own `SourceUnit`.
- After the last element, the final section is flushed via `finalize_section()`.

**Nested tag guard:**
The `already_inside_processed(tag)` helper and `processed_ids` set prevent `<a>`, `<li>`, or other elements nested inside an already-processed `<p>` or `<ul>` from being double-counted.

---

#### 3. Supported XML Patterns

**Parser class:** `XMLParser`
**Backend:** [`defusedxml.ElementTree`](https://pypi.org/project/defusedxml/) (safe XML parsing)
**Registered MIME types:** `application/xml`, `text/xml`
**Size limit:** 20 MB (raises `Exception` for oversized inputs)

| XML Pattern                 | Handling                                                                                                              |
|-----------------------------|-----------------------------------------------------------------------------------------------------------------------|
| Flat root-level elements    | Each element with text content becomes a `SourceUnit`.                                                                |
| Namespaced elements         | Namespace URIs (`{http://...}tagname`) are stripped; only the local name is used. Namespaces do not affect XPath locators. |
| Nested/hierarchical XML     | Fully recursive walk. Each element with text content at any depth becomes a `SourceUnit` with a depth-aware XPath locator. |
| Repeated sibling elements   | Disambiguated by occurrence index: `/records[1]/record[2]` is the second `<record>` child of the first `<records>` element. |
| Element attributes          | Attributes are captured in `SourceUnit.metadata["attributes"]` and appended to the content string as `(attributes: key=value, ...)`. |
| Empty elements              | Elements with no text and no attributes are silently skipped (no `SourceUnit` emitted for them).                      |

**Namespace stripping:**
`_strip_namespace(tag)` removes the `{URI}` prefix from ElementTree tag strings. This means `{http://example.com/catalog}book` becomes `book` in all IDs, XPaths, and metadata.

---

#### 4. Citation Locator Format

Citation locators are the strings Intern 5 uses to resolve citations back to specific locations within a document.

| Parser      | Locator format                                    | Example                                        |
|-------------|---------------------------------------------------|------------------------------------------------|
| HTMLParser  | `"Section: <heading text>"`                       | `"Section: Financial Summary"`                 |
| HTMLParser  | `"Table N in Section: <heading text>"` (tables)   | `"Table 1 in Section: Sales Breakdown"`        |
| XMLParser   | `"Element: /<path>"`                              | `"Element: /report[1]/section[1]/metric[3]"`   |

**Note for Intern 5:** The `citation_locator` field is on every `SourceUnit` object within `ParsedDocument.source_units`. Tables are additionally identifiable by `SourceUnit.metadata["is_table"] == True` and the `"Table N in Section: ..."` locator prefix.

---

#### 5. Warning Types

Both parsers emit non-fatal warnings to `ParsedDocument.warnings` (a `List[str]`). Warnings never prevent a `ParsedDocument` from being returned.

| Warning message pattern                                                              | Cause                                                                                    |
|--------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------|
| `"{filename} is empty or contains no content."`                                      | `file_bytes` is `b""` or whitespace-only.                                                |
| `"{filename} contains no recognizable content elements (headings, paragraphs, ...)."` | HTML body has no `h1`–`h6`, `p`, `ul`, `ol`, `a`, or `table` tags.                     |
| `"{filename} produced no extractable content after parsing."`                        | Parsing completed but all elements were empty.                                           |
| `"List found in section '...' contained no extractable items."`                      | A `<ul>`/`<ol>` element existed but all `<li>` children were empty or whitespace.        |
| `"Table extraction failed for table N in section '...': <reason>"`                   | A `<table>` was found but cell extraction raised an exception.                           |
| `"lxml parsing encountered issues, falling back to html.parser: <reason>"`          | lxml backend failed; html.parser was used as fallback.                                   |
| `"Maximum XML depth exceeded at <path>"`                                             | XML nesting exceeded `MAX_XML_DEPTH = 100`; subtree below that depth is skipped.         |

---

#### 6. Normalization Approach

**Whitespace normalization** (`_normalize_whitespace`):
All extracted text strings are passed through `re.sub(r"\s+", " ", text).strip()` before being stored. This collapses newlines, tabs, and repeated spaces into a single space and removes leading/trailing whitespace. Applied to every heading, paragraph, list item, cell, and element text value.

**Section-based chunking (HTML):**
HTML content is divided into sections by heading tags. Each heading starts a new section. A section's content is the concatenation (newline-joined) of all paragraphs, list item groups, and link texts that follow the heading before the next heading. Sections with no content after normalization are silently dropped.

**Element-based units (XML):**
Each XML element that has non-empty text content becomes exactly one `SourceUnit`. The `citation_locator` uses a slash-delimited XPath built from ancestor element names and occurrence indices, ensuring uniqueness even for repeated sibling elements.

**Deterministic IDs** (`_generate_deterministic_id`):
`SourceUnit.unit_id` and `ParsedDocument.document_id` are both derived from `SHA-256(prefix + content)[:16]`. This means:
- Re-ingesting the same file always produces the same IDs.
- Any change to the file content changes all affected IDs.
- IDs are safe for use as stable database keys (Intern 4 storage).

---

#### 7. Security Measures

| Threat                        | Defense                                                                                                   |
|-------------------------------|-----------------------------------------------------------------------------------------------------------|
| Prompt injection via HTML     | `<script>` and `<style>` tags are decomposed (removed) **before** any text extraction begins.            |
| JavaScript execution          | No JavaScript engine is invoked. BeautifulSoup is a static DOM parser only.                               |
| XXE / external entities (XML) | `defusedxml` blocks DTD parsing, external entity references, and entity expansion bombs at library level. |
| XML entity bombs              | `defusedxml` prevents expansion of recursive/billion-laughs-style entity attacks.                         |
| Deeply nested XML / stack OOM | `MAX_XML_DEPTH = 100` in the recursive `walk()` function. Exceeding this emits a warning and stops recursion. |
| Oversized files / memory OOM  | `MAX_HTML_SIZE = 20 MB` and `MAX_XML_SIZE = 20 MB` size guards raise an exception before any parsing.     |
| Code execution via processing instructions | `defusedxml` forbids processing instructions that could trigger external interactions.       |

---

#### 8. Known Limitations

- **No JavaScript rendering:** HTML files that rely on JavaScript to inject content will only have their static DOM parsed. Server-side-rendered (SSR) or fully static HTML works correctly.
- **No CDATA section text extraction:** XML `<![CDATA[...]]>` sections are not explicitly handled. ElementTree may expose their text content, but this is library-dependent.
- **No XInclude / XPointer:** `defusedxml` disables XInclude processing. Documents that depend on `xi:include` will not have their included content resolved.
- **No CSS/style-hidden content detection:** HTML elements with `display:none` or similar CSS are parsed as-is (their text content is extracted). The parser cannot determine visual visibility.
- **Flat list extraction only:** Nested lists (`<ul>` inside `<li>`) are partially supported — the outer list is processed, but inner lists may be extracted as part of the `<li>` text rather than as separate structured items.
- **"Document Start" implicit section:** If an HTML file has content before any heading, it is placed in a `"Document Start"` section. This is correct behaviour but may produce a slightly misleading citation (`"Section: Document Start"`) for documents with no explicit headings.
- **No image / media extraction:** `<img>`, `<video>`, `<audio>`, and similar media elements are ignored. Only text content is extracted.
- **XML attributes included in content:** Element attributes are appended to the content string as `(attributes: key=value, ...)`. This is intentional for data completeness but may add noise for attributes that carry no semantic value (e.g., `id="1"`).

---

#### 9. Test Coverage

| Test ID    | Test class / method                                    | What it verifies                                                      |
|------------|--------------------------------------------------------|-----------------------------------------------------------------------|
| I1-U01     | `TestHTMLStructureParsing`                             | Headings, paragraphs, ordered and unordered list extraction           |
| I1-U01     | `TestHTMLTableExtraction`                              | Table headers, rows, and `table_metadata` summary                     |
| I1-U02     | `TestXMLNamespaceParsing`                              | Namespace stripping; element text extraction                          |
| I1-U03     | `TestEmptyInputHandling`                               | Empty/whitespace-only inputs for both parsers; graceful degradation   |
| I1-U03     | `TestMalformedAndUnsafeXMLHandling`                    | Malformed XML raises; exception references filename; XXE is blocked   |
| I1-U04     | `TestScriptAndStyleRemoval`                            | `<script>` and `<style>` content never appears in output             |
| I1-U04     | `TestDeterministicIDs`                                 | Same input → same IDs; different input → different IDs               |
| —          | `TestRegistryRegistration`                             | Registry dispatches `.html` → `HTMLParser`, `.xml` → `XMLParser`     |
| —          | `TestParsedDocumentContract`                           | All required `ParsedDocument` / `SourceUnit` fields present and typed |
| I1-INT01   | `TestI1INT01ParserToStorageCitationHandoff` (smoke)    | Citation locator format contracts verified (runs today, no pipeline)  |
| I1-INT01   | `test_full_pipeline_storage_and_citation_resolution`   | ⚠️ **xfail** — awaiting Intern 4 storage IDs + Intern 5 citation confirmation |
| I1-E2E01   | `TestI1E2E01HTMLXMLEndToEnd` (smoke)                   | Fixture files parse correctly end-to-end through registry             |
| I1-E2E01   | `test_user_a_uploads_html_xml_and_gets_cited_synthesis_answer` | ⚠️ **xfail** — awaiting full pipeline assembly           |

Run all Intern 1 tests:
```powershell
.venv\Scripts\pytest tests/test_html_xml.py tests/test_end_to_end.py -v
```

---

### Intern 2 — Backend, Configuration, and Shared Contracts

#### 1. Configuration (`app/config.py`)
- **Debug Flag:** The system uses `APP_DEBUG` as the environment variable to control application-wide debug settings, preventing collisions with general system `DEBUG` host settings (such as `DEBUG=release`). If needed, `Settings.DEBUG` is exposed as a read-only compatibility property.
- **Upload Limits:** Per-session file count is capped by `MAX_FILES_PER_SESSION` (default 5), file size is capped by `MAX_FILE_SIZE_MB` (default 20MB), and non-empty tabular data rows are capped by `MAX_TABLE_ROWS` (default 5000 rows). Excel physical rows, including empty and hidden rows, remain preserved for accurate citations but empty rows do not consume the upload limit.

#### 2. Ingestion & Document Verification (`app/services.py`)
- **Row limit checking:** Limits for CSV and Excel files are validated prior to storage:
  - Header rows are excluded from the data-row counts.
  - Row counts for Excel files are computed cumulatively across all sheets.
  - Empty Excel rows are retained for physical worksheet citations but excluded from the upload-limit count.
  - Invalid CSV files or files with encoding issues raise explicit validation errors.

### Intern 3 — CSV, Excel, LAS Ingestion & Controlled Calculations

**Owner:** Intern 3  
**Files:** `app/ingestion/tabular.py`, `app/calculations/tools.py`, `app/ingestion/registry.py`, `tests/test_tabular_calculations.py`

#### 1. Ingestion Adapters (`app/ingestion/tabular.py`)

- **Normalized table schema**: Every table exposes a deterministic `table_id`, file/sheet identity, row and column counts, typed column metadata, normalized rows, formula policy, and format-specific metadata.
- **Stable row identity**: Every row contains a deterministic `row_id`, physical `row_number`, JSON-safe normalized `values`, and a source-specific `citation_locator`. Row identity includes table identity, physical position, and values, so duplicate values on different rows remain independently traceable.
- **Shared integration boundary**: Normalized rows are also exposed through `SourceUnit.metadata["rows"]`, allowing storage, chunking, retrieval, and calculation modules to consume row traceability without importing Intern 3's internal models.
- **Units policy**: CSV and Excel accept units only when explicitly declared in headers such as `Revenue [USD]` or `Depth (m)`. Missing units are not guessed. LAS units come from curve metadata. `unit_source` is `header`, `las_curve`, or `unspecified`.
- **`CSVParser`**: Parses `.csv` files, detects encoding, enforces the 5,000-row limit, and emits a table-identified `SourceUnit` with normalized row metadata.
- **`ExcelParser`**: Parses `.xlsx` and `.xls`, reads all sheets, and enforces a cumulative 5,000-row limit. Each sheet has independent table and row identities. Formula provenance is persisted in `table_payload.formula_cells` using `coordinate`, `physical_row`, `normalized_column_name`, `expression`, `cached_displayed_value`, and `displayed_value_available`. The structured `formula_policy` prohibits formula execution, selects `cached_displayed_value`, rejects calculations when participating cached values are missing, and uses policy version `1.0`. Missing cached values also generate parser warnings. The committed `i3_excel_calculations.xlsx` fixture contains cached and unresolved formulas plus ordinary numeric values across two sheets. Merged ranges, hidden rows, and empty physical rows are recorded under `excel_structure`. Genuine BIFF8 `.xls` reading is verified through pandas/xlrd with `i3_legacy_excel.xls`; openpyxl-only formula and structure inspection remains unavailable for legacy workbooks and produces a warning.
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

##### Agent 3 calculation boundary

`execute_calculation` supports two deliberate entry paths. Direct DataFrame execution remains available for isolated deterministic-tool tests. The application path accepts `operation`, `arguments`, immutable `user_id`/`session_id`, and `authorized_manifest`. It first requires the selected `file_id` to be present in that manifest, then uses Intern 4's `list_authorized_tables` and `load_authorized_table` repository functions through a lazy adapter. A custom loader may still be installed with `configure_authorized_table_loader` for tests or alternate composition. Intern 4 owns the database authorization query; Intern 3 only adapts its authorized result. Percentage change is never accepted from free scalar operands: both values are resolved from explicit starting/ending row IDs and columns, and both row IDs are preserved in `CalculationPacket.source_rows`.

When `table_id` is omitted, the adapter automatically selects the table only if the authorized file exposes exactly one table. A unique `sheet_name` may select one table from a multi-sheet workbook. Otherwise the calculation returns a precise ambiguity error requiring `table_id` or a unique sheet. Intern 4's canonical UUID row IDs are converted to strings without adding or changing prefixes, preserving repository provenance in `CalculationPacket.source_rows`.

The loader returns the versioned `tabular_schema` emitted by ingestion. The calculation facade reconstructs rows using their stable parser-generated `row_id` values, so `CalculationPacket.source_rows` remains traceable to file/sheet citations. The schema also supplies column units. Sum, average, grouped-sum and LAS results propagate their source unit; percentage change returns `%`; comparison across known incompatible units is rejected. Missing units are not guessed and implicit unit conversion is not performed.

The canonical argument names are `column`, `filters`, `group_column`, `sum_column`, `start_row_id`, `start_column`, `end_row_id`, `end_column`, `col1`, `col2`, `curve`, `depth_curve`, `start_depth`, and `stop_depth`. Intern 6 currently emits a generic argument structure, so the Intern 3 boundary applies operation-specific compatibility mappings for `group_and_sum`, `compare_columns`, and LAS interval bounds. Percentage change requires the canonical row/column operands. Missing required arguments produce an immutable error packet rather than defaulting numeric values to zero.

Unexpected authorization-loader or repository failures are logged server-side and converted to a sanitized error packet; database/credential details are not returned to Agent 3. The generic compatibility contract is also advertised in each `tabular_schema` under `agent3_argument_contract`.

CSV decoding is strict: undecodable bytes are never silently replaced. Comma, semicolon, tab and pipe delimiters are detected deterministically, and encoding/header decisions are exposed in `csv_dialect`. Every CSV, Excel and LAS `SourceUnit` exposes `metadata["tabular_schema"]`; LAS additionally exposes its depth column/unit, null marker and curve metadata.

Every tabular `SourceUnit` also exposes Intern 4's persistence boundary: `metadata["content_kind"] == "table"` and `metadata["table_payload"]`. The persistence payload contains ordered column objects using singular `unit` and raw row-value objects only. Parser-specific row IDs, physical row numbers and citations remain in the richer `tabular_schema`; storage creates canonical UUID row IDs after authorization-aware retrieval.

#### 3. Test Coverage (`tests/test_tabular_calculations.py`)

- `I3-U01`: Row limits; deterministic table IDs; filename-independent identity; content-change identity; stable and unique row IDs; duplicate-row traceability; row-level `SourceUnit` exposure; explicit units without guessing.
- `I3-U02`: Excel multi-sheet identities and citations; formula/display metadata; no-formula-execution policy; merged ranges; hidden rows; empty-row handling.
- `I3-U03`: LAS curve metadata, authoritative units, null values, depth intervals, stable rows, and depth citations.
- `I3-U04`: Tool safety, column validation, divide-by-zero, rejection of unapproved operations.
- `I3-INT01`: Agent 3 tool handoff returning a schema-valid `CalculationPacket` with operation, inputs, filters, result, source rows, file, and sheet.
- `I3-INT01` also covers the authorized facade, Intern 4 `table_payload`, default repository adaptation, single/multiple-table selection, canonical UUID row preservation, manifest rejection, every Intern 6 generic argument mapping, sanitized loader failures and result-unit propagation. `I3-U04` covers incompatible-unit rejection.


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
