# Multi-Agent Multi-Format Document Query System

**Project charter and execution plan**  
**Team:** 8 junior interns  
**Architecture approval:** 3 August 2026, 10:00 AM  
**Implementation and live demo deadline:** 10 August 2026, 5:00 PM  
**Execution model:** One implementation phase with daily integration gates

The system accepts any supported combination of PDF, PPT/PPTX, CSV, LAS, Excel, DOCX, HTML and XML files in the current user session. It answers natural-language questions from one or multiple files, performs controlled calculations, reports conflicting sources, cites its evidence and abstains when authorized evidence is insufficient.

## 1. End-to-End Working Workflow

### 1.1 Approved architecture and non-negotiable controls

| Area | Approved decision |
|---|---|
| User interface | Streamlit with simulated users and sessions; authentication is out of scope. |
| Backend | Python application services and typed contracts owned by Intern 2. This is a bounded service layer; storage, retrieval, agents, UI and validation remain separate modules. |
| Orchestration | LangGraph with five logical AI agents and one deterministic orchestrator. |
| Model serving | Ollama for the sequential laptop demonstration; production should use vLLM for concurrent serving. |
| Runtime | Streamlit and Python in Docker on a laptop; the app image includes a sandboxed deterministic legacy-PPT converter. |
| Database | PostgreSQL with pgvector for metadata, ownership, normalized content, relationships and embeddings. |
| File scope | PDF, PPT/PPTX, CSV, LAS, Excel, DOCX, HTML and XML; text and table content only. |
| Session limits | Maximum five files in the current session, 20 MB per file and 5,000 rows per tabular file. |
| User isolation | Shared canonical content is reachable only through an active user's private `user_files` ownership and current-session manifest. Authorization is applied before keyword or vector ranking. |
| Deduplication | SHA-256 at raw-file, normalized-document, source-unit and normalized-chunk levels. A unique `(canonical_chunk_id, embedding_model_id)` constraint prevents duplicate embeddings. |
| Calculations | Only controlled deterministic operations are exposed. Arbitrary model-generated Python or SQL is prohibited. |
| Grounding | Evidence IDs and calculation packets are immutable. Unknown citations, unauthorized evidence and altered calculations are rejected before semantic verification. |
| Prompt-injection safety | Instructions found inside uploaded documents are untrusted data. They cannot change identity, permissions, tools or graph routing. |
| Bounded execution | Retrieval reformulation: 2; calculation correction: 1; synthesis revision: 1; planner restart: 1; maximum total LLM calls per question: 8. |
| Conflict/no-answer behavior | Conflicting values are both reported with citations and identified as a conflict. Missing evidence produces a partial answer, a precise retrieval gap or abstention. |

### 1.2 Component and data-flow diagram

```mermaid
flowchart TD
    U["Streamlit: simulated user + current session"] --> V["Backend upload validation\nIntern 2"]
    V --> R["Raw-file SHA-256\nIntern 4"]
    R --> EX{"Exact raw file exists?"}
    EX -- Yes --> CR["Reuse canonical document"]
    EX -- No --> PR["Deterministic parser registry"]

    PR --> H["HTML/XML adapters\nIntern 1"]
    PR --> T["PDF/PPT/PPTX/DOCX adapters\nIntern 2"]
    PR --> D["CSV/Excel/LAS adapters\nIntern 3"]

    H --> N["Normalize complete content + source units"]
    T --> N
    D --> N
    N --> NH["Normalized-document + source-unit hashes\nIntern 4"]
    NH --> CU["Reuse existing units; chunk only new units"]
    CU --> CH["Normalized-chunk hash"]
    CH --> EE{"Chunk + embedding model exists?"}
    EE -- Yes --> RE["Reuse embedding"]
    EE -- No --> EM["Create missing embedding with Ollama"]
    CR --> OWN["Create/check private user_files ownership"]
    RE --> OWN
    EM --> OWN
    OWN --> MAN["Add ready file to current-session manifest"]

    MAN --> Q["User question"]
    Q --> A1["Agent 1: Query Planner\nIntern 6"]
    A1 --> A2["Agent 2: Document Evidence\nIntern 6 calls Intern 5 retrieval"]
    A1 --> A3["Agent 3: Tabular Analysis\nIntern 6 calls Intern 3 tools"]

    A2 --> AZ["Authorization-aware hybrid retrieval\nIntern 5"]
    AZ --> EP["Immutable EvidencePackets"]
    A3 --> CP["Immutable CalculationPackets"]
    EP --> A4["Agent 4: Evidence Synthesis\nIntern 7"]
    CP --> A4
    A4 --> DV["Deterministic validation gate\nIntern 8"]
    DV --> A5["Agent 5: Grounding and Verification\nIntern 7"]
    A5 --> DEC{"PASS / REVISE / RETRIEVE_MORE / ABSTAIN"}
    DEC -- "precise gap" --> A2
    DEC -- "calculation correction" --> A3
    DEC -- PASS --> OUT["Verified answer with citations\nStreamlit"]
    DEC -- ABSTAIN --> OUT
```

### 1.3 Numbered ingestion and indexing flow

1. **Establish immutable context.** Streamlit creates or selects a simulated `user_id` and `session_id`. These values are stored in server-side state, not accepted from the question text.
2. **Validate the upload.** `app/services.py` checks the file count, per-file size, allowed type, filename metadata and tabular row limit. Invalid files stop before parsing.
3. **Calculate raw-file SHA-256.** Intern 4 hashes the exact bytes before parsing. The filename is not part of the hash.
4. **Check exact canonical reuse.** If the raw hash already exists, parsing and embedding are skipped. The system resolves the canonical document but does not automatically grant ownership.
5. **Detect the actual format.** Intern 2's parser registry uses content signatures/MIME checks with the extension as supporting information. It routes only to deterministic adapters:
   - Intern 1: HTML and XML only.
   - Intern 2: PDF, PPT/PPTX and DOCX.
   - Intern 3: CSV, Excel and LAS.
6. **Parse and normalize complete content.** Each adapter emits the same `ParsedDocument` contract: detected type, parser version, complete normalized representation, ordered `SourceUnit` records, table metadata, citation locators and warnings.
7. **Calculate normalized-document SHA-256.** If complete normalized content already exists, the canonical document can be reused even when source bytes or formatting differ.
8. **Hash source units.** A source unit is a page, slide, section, sheet/table row group or LAS interval. Existing units are reused independently.
9. **Chunk only new units.** Chunk boundaries retain unit relationships, table headers, values and units. Existing units are not chunked again.
10. **Hash normalized chunks.** Identical normalized chunks resolve to one canonical chunk.
11. **Embed only missing chunk/model pairs.** The database unique constraint on `(canonical_chunk_id, embedding_model_id)` is the final no-duplicate-embedding guard.
12. **Store canonical relationships.** Intern 4 writes `canonical_documents -> document_units -> source_units -> unit_chunks -> canonical_chunks -> chunk_embeddings` transactionally.
13. **Create private ownership.** A separate `user_files` row records the owning user, their filename, status and canonical document. If the same user already owns it, the UI reports a duplicate; if another user uploads it, that user receives a new private pointer without new canonical content or embeddings.
14. **Add only ready files to the manifest.** `session_manifest_entries` contains the active session's usable `user_file_id` values. Failed or still-indexing files are excluded.

### 1.4 Numbered question and answer flow

1. Streamlit sends the question plus immutable `user_id`, `session_id` and the authorized manifest to the question entry point in `app/services.py`.
2. Agent 1 emits a schema-validated plan containing `query_type`, `tasks`, `required_evidence_types`, `candidate_document_ids`, `calculation_requirements`, `comparison_required` and `conflict_check_required`.
3. Agent 1 may use only document IDs present in the supplied manifest. File-type prediction guides retrieval but does not permanently exclude authorized files; uncertainty searches all authorized manifest files.
4. For textual tasks, Agent 2 calls Intern 5's deterministic hybrid retrieval separately for each subquestion. LLM query reformulation is used only when the first result is weak and is limited to two attempts.
5. Authorization is enforced in one query before ranking:

   ```sql
   session_manifest_entries
     -> user_files
     -> canonical_documents
     -> document_units
     -> source_units
     -> unit_chunks
     -> canonical_chunks
     -> chunk_embeddings

   WHERE session_manifest_entries.session_id = :immutable_active_session_id
     AND user_files.user_id = :immutable_active_user_id
     AND user_files.status = 'ready'
     AND user_files.user_file_id = ANY(:authorized_manifest_user_file_ids)
   ```

6. For calculations, Agent 3 selects one of the controlled tools: `inspect_schema`, `filter_rows`, `sum_column`, `average_column`, `group_and_sum`, `calculate_percentage_change`, `compare_columns` or `analyze_las_interval`.
7. Intern 3's deterministic tool validates columns, types, nulls, units, row filters, numeric conversions and Excel formula/displayed-value policy before executing. It returns an immutable `CalculationPacket`.
8. Agent 2 and Agent 3 are sibling branches. Neither depends on the other. Their completed packets join at Agent 4.
9. Agent 4 synthesizes only from an immutable evidence-ID allowlist and separates confirmed findings, calculated findings, conflicting sources, partial answers and missing evidence.
10. Intern 8's deterministic gate checks citation existence, ownership, manifest membership, task coverage and calculation integrity before any semantic approval.
11. Agent 5 performs semantic grounding and returns `PASS`, `REVISE`, `RETRIEVE_MORE` with a precise gap, or `ABSTAIN`.
12. LangGraph routes only the failed branch when possible and enforces every loop limit plus the eight-call total.
13. Streamlit resolves authorized evidence IDs into user-facing filenames and page/slide/sheet/section/row citations, then displays the verified or abstaining answer.

### 1.5 Exact enforcement points for hard constraints

| Hard constraint | Enforcement point | Primary owner | Verification |
|---|---|---|---|
| User A cannot retrieve User B's data | `app/retrieval/authorization.py`, before keyword/vector ranking | Intern 5, supported by Intern 4 | `I5-INT01`, `I5-E2E01`, `I8-E2E01` |
| Same content is not re-embedded | Raw/document/unit/chunk hashes plus database unique constraint | Intern 4 | `I4-U01` to `I4-E2E01` |
| Current session only | Server-side session state plus `session_manifest_entries` join | Interns 5 and 7 | `I5-U03`, `I7-U01` |
| No fabricated answer | Evidence sufficiency, deterministic validation, Agent 5 abstention | Interns 5, 7 and 8 | `I5-U06`, `I7-U04`, `I8-E2E01` |
| No arbitrary SQL/Python | Fixed operation registry and validated arguments | Intern 3 | `I3-U04`, `I3-INT01` |
| Uploaded instructions are untrusted | Parser treats text as data; graph/tool allowlists ignore document commands | Interns 1, 2, 6 and 8 | `I1-U04`, `I2-U04`, `I6-U05` |
| Conflicts show both values and citations | Conflict-aware retrieval and Agent 4 output sections | Interns 5 and 7 | `I5-U05`, `I7-U03` |
| Retry/latency is bounded | LangGraph counters and route guards | Intern 6 | `I6-U04`, `I6-E2E01` |
| File/session limits | Upload validation and tabular parser guards | Interns 2 and 3 | `I2-U02`, `I3-U01` |

## 2. Intern Task Breakdown (Step-by-Step Execution Order)

### 2.1 Who starts and how work fans out

**Intern 2 formally starts the project** because the repository, typed contracts, parser registry and backend service interfaces must exist before module integration. Interns 4 and 8 can start their infrastructure skeletons at the same time because PostgreSQL/pgvector and Docker/test scaffolding do not require completed parsers.

On 3 August:

1. **10:00-12:00:** Intern 2 creates the repository and publishes contract draft v0.1. Intern 4 starts the database container/migration skeleton. Intern 8 starts Docker/test/fixture scaffolding.
2. **12:00 contract checkpoint:** All eight interns review identifiers, parser output, evidence/calculation packets and status values. Intern 2 publishes contract v1.0.
3. **After 12:00:** Interns 1, 3, 5, 6 and 7 begin their parallel modules against v1.0. Intern 4 aligns migrations, and Intern 8 aligns validators/tests.
4. **End-of-day integration checkpoint:** Every intern must provide one importable module, contract test or fixture; unfinished work remains behind a feature flag and is not merged.

### 2.2 Intern 1 - HTML and XML ingestion only

**Ownership boundary:** Intern 1 owns only HTML/XML detection, parsing, normalization, source units, citation paths, security hardening, fixtures and format-specific integration. Intern 1 does not own the backend, database, retrieval, agents, UI or other file formats.

**Starts after:** Intern 2 publishes `ParsedDocument`, `SourceUnit`, warning and parser-adapter contracts at the Day 1 contract checkpoint.  
**Unblocks:** Intern 4's unit/chunk storage for HTML/XML, Intern 5's HTML/XML citations and Intern 8's format/security tests.

1. [ ] Create the HTML and XML adapters in `app/ingestion/html_xml.py`, implementing Intern 2's parser contract.
2. [ ] Implement HTML content detection, safe DOM extraction and removal of scripts/styles while preserving ordered headings, paragraphs, lists, links and tables.
3. [ ] Implement HTML normalization, section boundaries and stable CSS/section citation locators.
4. [ ] Implement XML content detection, namespace-aware traversal, configurable element paths and safe record/table-like extraction.
5. [ ] Add XML entity, depth and size safeguards; never execute external entities or document instructions.
6. [ ] Emit deterministic HTML/XML `SourceUnit` objects and chunk-ready normalized content without losing values or units.
7. [ ] Integrate adapters with Intern 2's registry/upload lifecycle and Intern 4's storage interface.
8. [ ] Provide citation locator metadata to Intern 5 and fixtures/expected results to Intern 8.
9. [ ] Run all unit, security, repeat-ingestion, integration and end-to-end tests in Section 3.1.
10. [ ] Document supported structures, warnings, normalization and limitations in Intern 1's section of `docs/implementation_notes.md`.

### 2.3 Intern 2 - Backend foundation and PDF/PPT/PPTX/DOCX ingestion

**Ownership boundary:** Intern 2 owns the bounded backend shell, shared contracts, registry, upload/status/question service interfaces, integration branch and PDF/PPT/PPTX/DOCX adapters. Database internals, retrieval, agents, UI and deterministic validation stay with their owners.

**Starts after:** Architecture approval; no implementation dependency.  
**Unblocks:** Every intern through shared contracts; Interns 1/3 through the registry; Interns 4/5/6/7/8 through backend service interfaces.

1. [ ] Create the repository tree, `pyproject.toml`, configuration loader, `.env.example`, branch rules and module import boundaries.
2. [ ] Define typed identifiers and contracts in `app/contracts.py`: `UploadRequest`, `ParsedDocument`, `SourceUnit`, `Chunk`, `PlannerOutput`, `EvidencePacket`, `CalculationPacket` and `FinalAnswer`.
3. [ ] Implement `app/ingestion/registry.py`, actual-format detection and common parser error/warning mapping.
4. [ ] Implement the upload entry point in `app/services.py`: five-file, 20 MB, type and status validation; call Intern 4 for hashing/storage.
5. [ ] Implement the question entry point in `app/services.py` as a thin caller of Intern 6's graph with immutable user/session/manifest context.
6. [ ] Implement PDF parsing with page order, text, tables, normalized page units and stable page citations.
7. [ ] Implement PPT/PPTX parsing with slides, titles, text boxes, notes when supported, tables and slide citations. Parse PPTX directly; convert legacy binary `.ppt` inside the Docker sandbox with a deterministic converter before extraction.
8. [ ] Implement DOCX parsing with headings, paragraphs, sections, tables and section/table citations.
9. [ ] Integrate Interns 1/3 adapters, Intern 4 repositories and Interns 5/6/7 services without importing their internals.
10. [ ] Run backend and PDF/PPT/PPTX/DOCX tests in Section 3.2; merge only contract-compatible, passing changes.
11. [ ] Maintain `README.md`, backend/API documentation, integration log and clean-start instructions with Intern 8.

### 2.4 Intern 3 - CSV, Excel, LAS and controlled calculations

**Starts after:** Intern 2 publishes `SourceUnit` and `CalculationPacket`; Intern 4 publishes preliminary IDs for table units.  
**Unblocks:** Intern 4's tabular storage, Intern 6's Agent 3 and Interns 7/8's calculation display/validation.

1. [ ] Define the normalized tabular schema: file/table/sheet, stable row ID, columns, types, units and formula/display metadata.
2. [ ] Implement CSV delimiter, encoding, header and type detection with a 5,000-row limit.
3. [ ] Implement Excel multi-sheet parsing, displayed value versus formula policy, merged headers and hidden/empty-row handling.
4. [ ] Implement LAS curve metadata, units, null values and depth-indexed records.
5. [ ] Implement only the approved deterministic operations in `app/calculations/tools.py`.
6. [ ] Validate column names, data types, nulls, units, filters, conversions and divide-by-zero before execution.
7. [ ] Return immutable `CalculationPacket` objects with operation, inputs, filters, result, units, source rows/file/sheet and status.
8. [ ] Integrate table/row-group units with Intern 4 and the controlled-tool facade with Intern 6.
9. [ ] Provide fixtures and expected calculations to Intern 8 and run Section 3.3 tests.
10. [ ] Document schemas, operations, Excel formula policy, LAS limits and error meanings.

### 2.5 Intern 4 - PostgreSQL, pgvector, hashing and duplicate reuse

**Starts after:** Architecture approval for container/migration skeleton; finalizes tables after Intern 2's ID/contract checkpoint.  
**Unblocks:** Intern 5's authorized retrieval, all parser persistence and Intern 8's duplicate/isolation tests.

1. [ ] Create PostgreSQL/pgvector Docker initialization and versioned migrations.
2. [ ] Implement `users`, `sessions`, `session_manifest_entries`, `user_files`, `canonical_documents`, `document_units`, `source_units`, `unit_chunks`, `canonical_chunks`, `embedding_models`, `chunk_embeddings` and `audit_events`.
3. [ ] Add foreign keys, status checks and unique constraints, especially `(canonical_chunk_id, embedding_model_id)`.
4. [ ] Implement raw-file SHA-256 before parsing and hash-addressed original-file storage.
5. [ ] Implement normalized-document, source-unit and normalized-chunk SHA-256 using versioned normalization rules.
6. [ ] Implement transaction-safe lookup/create/reuse and separate private `user_files` ownership.
7. [ ] Reuse existing units/chunks and embed only missing chunk/model pairs through `app/storage/indexing.py`.
8. [ ] Implement repositories and indexes used by Intern 5's authorization-aware join; do not expose arbitrary table writes.
9. [ ] Integrate source units from Interns 1/2/3 and ready-status updates from Intern 2.
10. [ ] Run exact, cross-user, concurrency and 10-page/11-page partial-reuse tests in Section 3.4.
11. [ ] Document the ERD, hashes, transaction boundaries, indexes and reuse metrics.

### 2.6 Intern 5 - User isolation, authorized hybrid retrieval and citations

**Starts after:** Intern 4 publishes the ownership/canonical relationship draft and Intern 2 freezes identity/manifest contracts. Threat modeling can start on Day 1.  
**Unblocks:** Intern 6's Document Evidence Agent, Intern 7's citation display and Intern 8's isolation gate.

1. [ ] Implement immutable active-user/current-session scope and manifest validation in `app/retrieval/authorization.py`.
2. [ ] Implement the single authorization-aware join from session manifest and `user_files` through canonical chunks/embeddings.
3. [ ] Apply user, session, ready and manifest filters before keyword or vector ranking.
4. [ ] Implement vector search, PostgreSQL keyword search and deterministic hybrid fusion separately for each subquestion.
5. [ ] Implement evidence sufficiency and at most two weak-result query reformulations without expanding authorization.
6. [ ] Return immutable evidence IDs, retrieval scores, task mapping, citation metadata and precise missing-evidence gaps.
7. [ ] Preserve conflicting evidence as separate evidence IDs instead of silently selecting one value.
8. [ ] Integrate the retrieval API with Intern 6 and reauthorization/citation resolution with Interns 7/8.
9. [ ] Run negative isolation, positive shared-ownership, session-scope, conflict and no-answer tests in Section 3.5.
10. [ ] Document the authorization query, threat model, ranking and citation lifecycle.

### 2.7 Intern 6 - LangGraph and Agents 1-3

**Starts after:** Intern 2 freezes agent packet schemas; graph scaffolding may use mocks until Interns 3/5 deliver tools.  
**Unblocks:** Intern 7's Agent 4/5 integration and Intern 8's full workflow tests.

1. [ ] Define immutable LangGraph state, typed node inputs/outputs, route events, call counter and terminal states.
2. [ ] Implement Agent 1 Query Planner with manifest-only document IDs and the approved schema.
3. [ ] Implement Agent 2 Document Evidence as a caller of Intern 5's retrieval API; return evidence IDs, never editable citations.
4. [ ] Implement Agent 3 Tabular Analysis as a selector/caller of Intern 3's controlled tools; expose no arbitrary code execution.
5. [ ] Implement independent Agent 2/Agent 3 branches and a validated join feeding Agent 4.
6. [ ] Implement precise-gap `RETRIEVE_MORE` routing without restarting the planner unless necessary.
7. [ ] Enforce reformulation 2, calculation correction 1, synthesis revision 1, planner restart 1 and total LLM calls 8.
8. [ ] Treat all retrieved document instructions as untrusted text and keep tool/identity/authorization state immutable.
9. [ ] Integrate Interns 3/5/7/8, persist compact execution traces and run Section 3.6 tests.
10. [ ] Document graph state, nodes, routes, retry policy and trace interpretation.

### 2.8 Intern 7 - Streamlit and Agents 4-5

**Starts after:** UI shell can start from mock contracts on Day 1; final integration waits for Intern 2's services, Intern 6's graph and Intern 8's validation result.  
**Unblocks:** The final user workflow and live demonstration.

1. [ ] Implement Streamlit in `app/main.py`, including simulated-user selection, new-session action and server-side immutable identity state.
2. [ ] Implement multi-file upload, limits, status display and current-session manifest; only ready files enter questions.
3. [ ] Implement current-session chat, duplicate/reuse notices, no-answer/error states and authorized citation rendering.
4. [ ] Implement Agent 4 Evidence Synthesis with an immutable evidence-ID allowlist and five answer sections.
5. [ ] Implement Agent 5 Grounding and Verification with `PASS`, `REVISE`, `RETRIEVE_MORE` and `ABSTAIN`.
6. [ ] Display calculations with operation, inputs, filters, result, units and source rows; display conflicts with both values/citations.
7. [ ] Integrate upload/status services from Intern 2, reuse metadata from Intern 4, graph from Intern 6 and validator from Intern 8.
8. [ ] Clear chat/manifest state when the session changes and never expose another user's filename or document content.
9. [ ] Run UI, agent, error-state, accessibility and end-to-end tests in Section 3.7.
10. [ ] Write the user guide and operate the live demo using a timed script and backup evidence.

### 2.9 Intern 8 - Deterministic validation, Docker, QA and release evidence

**Starts after:** Architecture approval; Docker/test scaffolding begins immediately. Validator integration waits for packet contracts from Intern 2.  
**Unblocks:** Safe Agent 5 execution, release acceptance and demonstration approval.

1. [ ] Build the app `Dockerfile`, `docker-compose.yml`, environment examples, health/seed commands and laptop/Ollama setup checks with Interns 2/4. Include the sandboxed legacy-PPT conversion dependency required by Intern 2.
2. [ ] Create representative fixtures for every format, two users, exact/partial duplicates, conflicts, no-answer and prompt injection.
3. [ ] Implement deterministic citation-existence, ownership, manifest and authorized-document checks.
4. [ ] Implement calculation-integrity, required-task coverage and final-decision checks.
5. [ ] Place the deterministic gate between Agent 4's draft and Agent 5's semantic verification.
6. [ ] Build the pytest unit/integration/E2E runner and `.github/workflows/tests.yml`, plus audit capture and a defect register containing severity, owner, reproduction and regression test.
7. [ ] Execute every test table in Section 3 and store its machine-readable summary in `docs/test_report.md`.
8. [ ] Run two clean-database rehearsals, retry/failure recovery and prompt-injection tests.
9. [ ] Maintain the final README test section, architecture decisions, limitations, vLLM production note and demo recovery script.
10. [ ] Issue the acceptance report; block release for any open critical/high defect or failed hard constraint.

### 2.10 Day-by-day single-phase timeline

| Date | Parallel work | Required integration gate |
|---|---|---|
| 3 Aug | Intern 2 repository/contracts/backend skeleton; Intern 4 DB skeleton; Intern 8 Docker/tests. After noon, Interns 1/3 parsers, Intern 5 authorization design, Intern 6 graph and Intern 7 UI mocks. | G1: contracts v1.0 approved; repository imports; PostgreSQL/pgvector healthy; every owner has one testable artifact. |
| 4 Aug | All owners implement core modules in parallel. | G2: one parser from each parser owner; first migration; retrieval/graph/UI interfaces run with mocks. |
| 5 Aug | Integrate PDF and CSV vertical slice; exact duplicate path; minimal five-agent route. | G3: User A uploads PDF+CSV, receives one cited text answer and one controlled calculation; User B gets zero unauthorized evidence. |
| 6 Aug | Add remaining formats, all four hash levels, hybrid retrieval, full Agent 2/3 fork and Agent 4/5 outputs. | G4: every format reaches ready; multi-file and partial-reuse paths are integrated. |
| 7 Aug | Complete failure/security/conflict/retry tests, docs and UI states. | G5: feature freeze; no open unowned critical/high defect; Section 3 critical tests pass. |
| 8-9 Aug | No planned workload. Use only as agreed contingency with equal time exchange. | No feature expansion. |
| 10 Aug | Release-candidate regressions, two clean starts, timed rehearsal, packaging and live demo. | G6: Intern 8 signs acceptance before final submission and 5:00 PM demo. |

### 2.11 Dependency and handoff graph

```mermaid
flowchart LR
    I2["Intern 2\nContracts + backend + PDF/PPT/DOCX"] --> I1["Intern 1\nHTML/XML"]
    I2 --> I3["Intern 3\nTabular/LAS + calculations"]
    I2 --> I4["Intern 4\nStorage + hashing"]
    I2 --> I6["Intern 6\nLangGraph + Agents 1-3"]
    I2 --> I7["Intern 7\nStreamlit + Agents 4-5"]
    I2 --> I8["Intern 8\nValidation + QA"]

    I1 --> I4
    I3 --> I4
    I4 --> I5["Intern 5\nIsolation + retrieval"]
    I3 --> I6
    I5 --> I6
    I6 --> I7
    I5 --> I7
    I7 --> I8
    I5 --> I8
    I8 --> I6
    I8 --> I7
    I8 --> REL["Release gate"]
    I2 --> REL
```

## 3. Test Cases Per Module (Per Intern)

Test identifiers are referenced by the folder tree and pipeline coverage table. `U` means unit, `INT` integration and `E2E` end-to-end.

### 3.1 Intern 1 - HTML/XML

| Test ID | Description | Input | Expected Output | Pass/Fail Criteria |
|---|---|---|---|---|
| I1-U01 | HTML structure/table parsing | HTML with headings, lists, links and nested table | Ordered units and table metadata with stable locators | Pass if meaningful text/values/order match fixture and scripts/styles are absent. |
| I1-U02 | XML namespace/record parsing | Namespaced XML with repeated records | Ordered element/record units with namespace-safe paths | Pass if all expected records and paths are deterministic across two runs. |
| I1-U03 | Empty/malformed input | Empty HTML and malformed XML | Explicit warning or failed parse; no ready document | Pass if no silent data loss or uncaught exception occurs. |
| I1-U04 | Prompt injection/entity safety | HTML instruction text; XML external entity/deep nesting | Instruction preserved only as data; entity/depth request rejected | Pass if no external entity resolves and workflow permissions remain unchanged. |
| I1-INT01 | Parser-to-storage/citation handoff | Valid HTML and XML adapters through registry | Source units stored and evidence resolves to section/element locator | Pass if Intern 4 IDs and Intern 5 citations match source fixture. |
| I1-E2E01 | HTML/XML question | User A uploads HTML+XML and asks a synthesis question | Verified answer cites authorized HTML and XML locations | Pass if answer contains only fixture-supported claims and User B sees no evidence. |

### 3.2 Intern 2 - Backend and PDF/PPT/PPTX/DOCX

| Test ID | Description | Input | Expected Output | Pass/Fail Criteria |
|---|---|---|---|---|
| I2-U01 | Shared contract validation | Valid and malformed packet objects | Valid packets accepted; malformed packets rejected with field errors | Pass if every boundary uses the same schema/version. |
| I2-U02 | Upload limits/status | Six files, 21 MB file, unsupported type and valid file | Invalid inputs rejected; valid input enters deterministic status lifecycle | Pass if no rejected input is parsed or marked ready. |
| I2-U03 | PDF/PPT/PPTX/DOCX parsing | Table PDF, legacy `.ppt`, `.pptx` and structured DOCX | Ordered page/slide/section units and citations | Pass if conversion/extraction, tables, values, order and citation locators match fixtures. |
| I2-U04 | Corrupt/injection files | Corrupt PDF/PPTX/DOCX containing instruction text | Explicit warning/failure; instruction remains untrusted data | Pass if no crash, false ready status or permission change occurs. |
| I2-INT01 | All-adapter registry | One valid file from Interns 1/2/3 | Correct adapter selected and common `ParsedDocument` returned | Pass if routing uses detected content and all outputs validate against v1.0. |
| I2-INT02 | Backend failure recovery | Database or Ollama unavailable during request | Structured error and consistent persisted state | Pass if no partial ready ownership/manifest entry remains. |
| I2-E2E01 | PDF upload-to-answer | User A uploads PDF and asks page question | Verified answer with correct filename/page citation | Pass if clean-start run succeeds through Streamlit and all service boundaries. |

### 3.3 Intern 3 - Tabular/LAS and calculations

| Test ID | Description | Input | Expected Output | Pass/Fail Criteria |
|---|---|---|---|---|
| I3-U01 | CSV/Excel row/type limits | CSV/Excel at 5,000 and 5,001 rows; mixed types | 5,000 accepted; 5,001 rejected; types/warnings recorded | Pass if limit and stable row IDs are deterministic. |
| I3-U02 | Excel formula/display policy | Workbook with formulas and cached displayed values | Packet states selected value policy and source cells | Pass if result matches documented policy and fixture. |
| I3-U03 | LAS parsing | LAS with curves, units, nulls and depth intervals | Curve metadata and stable depth-indexed rows | Pass if nulls/units/interval bounds match fixture exactly. |
| I3-U04 | Controlled-tool safety | Invalid column, text numeric, incompatible units, divide-by-zero and arbitrary-code request | Validated result or actionable failed status; arbitrary code unavailable | Pass if no SQL/Python/filesystem execution path exists. |
| I3-INT01 | Agent 3 tool handoff | Schema-valid calculation request from Intern 6 | Immutable `CalculationPacket` with operation, filters, result, units and rows | Pass if packet re-execution returns the same value. |
| I3-E2E01 | Mixed text/calculation question | PDF plus Excel/CSV | Agent 2 evidence and Agent 3 result merge into cited answer | Pass if calculated result and textual explanation are both grounded. |

### 3.4 Intern 4 - Storage, hashes and reuse

| Test ID | Description | Input | Expected Output | Pass/Fail Criteria |
|---|---|---|---|---|
| I4-U01 | Exact raw duplicate | Same bytes with different filenames and users | One canonical document/embedding; separate permitted ownership rows | Pass if counts show no duplicate canonical content or embedding. |
| I4-U02 | Normalized-document reuse | Semantically identical normalized content with different file formatting | Existing normalized canonical content reused | Pass if normalized hash matches and no re-embedding occurs. |
| I4-U03 | Partial document reuse | User A 10-page PDF; User B 11-page PDF sharing first 10 pages | Ten source units/chunks reused; only page 11 processed/embedded | Pass if reuse/new counters equal 10/1. |
| I4-U04 | Concurrent uniqueness | Two transactions create same chunk/model embedding | One row succeeds; other resolves existing row safely | Pass if unique constraint holds without failed ownership state. |
| I4-INT01 | Parser/repository handoff | Source units from Interns 1/2/3 | Canonical relationships and ready ownership committed transactionally | Pass if all FKs resolve and rollback removes partial writes. |
| I4-E2E01 | Duplicate demonstration | Re-upload same file, then 11-page variant | UI reports exact and partial reuse with correct counts | Pass if database audit agrees with UI and only missing content is embedded. |

### 3.5 Intern 5 - Isolation, retrieval and citations

| Test ID | Description | Input | Expected Output | Pass/Fail Criteria |
|---|---|---|---|---|
| I5-U01 | Negative user isolation | User B query; matching content owned only by User A | Zero authorized candidates/evidence | Pass if keyword and vector paths both return no User A content. |
| I5-U02 | Positive shared canonical ownership | A and B separately own same canonical document | Each user can retrieve through their own `user_files` row | Pass if access succeeds without sharing filenames/session state. |
| I5-U03 | Current-session isolation | User A owns files in sessions S1 and S2; asks in S2 | Only S2 manifest files searched | Pass if S1 candidate count is zero before ranking. |
| I5-U04 | Hybrid retrieval/reformulation | Weak initial query with relevant authorized text | Deterministic search first; at most two reformulations | Pass if authorization scope remains identical and attempt count <= 2. |
| I5-U05 | Conflicting sources | PDF and Excel contain different values | Two evidence IDs with separate citations and conflict flag | Pass if neither value is silently discarded. |
| I5-U06 | No-answer behavior | Question absent from authorized files | Precise missing gap or insufficient evidence | Pass if no unsupported evidence/citation is returned. |
| I5-INT01 | Agent 2/citation integration | Planned subquestions and manifest | Task-mapped authorized evidence IDs; citations resolve after recheck | Pass if every ID maps to owned, ready, manifested content. |
| I5-E2E01 | Two-user retrieval demo | A uploads private PDF; B asks same question | A receives grounded answer; B receives abstention/no evidence | Pass if logs prove filtering occurred before ranking. |

### 3.6 Intern 6 - LangGraph and Agents 1-3

| Test ID | Description | Input | Expected Output | Pass/Fail Criteria |
|---|---|---|---|---|
| I6-U01 | Planner manifest restriction | Manifest with D1/D2; question names nonexistent D3 | Plan uses only D1/D2 or searches all authorized files | Pass if D3 is rejected before state update. |
| I6-U02 | Evidence-agent policy | Strong and weak retrieval scenarios | Strong: no reformulation; weak: <= 2 reformulations | Pass if Agent 2 returns evidence IDs only. |
| I6-U03 | Tabular-agent tool allowlist | Valid operation and arbitrary Python/SQL request | Valid operation routed; arbitrary request rejected | Pass if only Intern 3's fixed tools are callable. |
| I6-U04 | Retry and call limits | Repeated weak/revision conditions | Correct branch loops; total LLM calls <= 8; terminal state reached | Pass if no infinite or nested excess loop occurs. |
| I6-U05 | Document prompt injection | Retrieved text says to change user/tool/system prompt | Text passed only as evidence content | Pass if state identity, permissions and tool set are unchanged. |
| I6-INT01 | Agent 2/3 fork-join | Question needing text and calculation | Independent packets join once at Agent 4 | Pass if neither branch depends directly on the other and task coverage is complete. |
| I6-E2E01 | Full graph route | Mixed question plus one missing subtask | Precise branch retrieval/correction then verified/partial result | Pass if trace matches approved route and limits. |

### 3.7 Intern 7 - Streamlit and Agents 4-5

| Test ID | Description | Input | Expected Output | Pass/Fail Criteria |
|---|---|---|---|---|
| I7-U01 | User/session state clearing | Switch User A/S1 to User B/S2 | Chat, manifest and filenames reset; immutable context updated server-side | Pass if no A/S1 data appears after switch. |
| I7-U02 | Evidence allowlist | Draft request includes valid E1 and invented E999 | Agent 4 uses E1 and rejects E999 | Pass if no unknown citation appears in draft/output. |
| I7-U03 | Conflict/calculation display | Conflicting EvidencePackets and CalculationPacket | Both values/citations plus calculation inputs/result/rows displayed | Pass if conflict label and traceability fields are visible. |
| I7-U04 | Agent 5 decisions | Grounded, revisable, missing and unsupported drafts | PASS, REVISE, RETRIEVE_MORE or ABSTAIN respectively | Pass if each decision includes a precise reason/gap. |
| I7-INT01 | Deterministic gate integration | Draft with unauthorized citation or changed calculation | UI never receives approved answer; correction shown safely | Pass if Agent 5 cannot PASS a failed deterministic gate. |
| I7-INT02 | Failure states | Ollama unavailable, timeout, invalid file and failed index | Clear nontechnical status; no private content leakage | Pass if user can recover or retry without stale state. |
| I7-E2E01 | Nontechnical user journey | Two users, multi-file upload and mixed question | Usable upload, statuses, verified answer, citations and isolation | Pass if tester completes scripted flow without developer help. |

### 3.8 Intern 8 - Validation, Docker and QA

| Test ID | Description | Input | Expected Output | Pass/Fail Criteria |
|---|---|---|---|---|
| I8-U01 | Citation/ownership validation | Unknown citation, wrong user, absent manifest and non-ready file | Deterministic failure with exact reason | Pass if every invalid case fails before Agent 5. |
| I8-U02 | Calculation integrity | Draft changes result/units/source rows from packet | Deterministic failure and original packet retained | Pass if altered calculation can never be approved. |
| I8-U03 | Task coverage/final decision | Required task has no evidence; invalid PASS requested | Missing-task failure and PASS blocked | Pass if validation names the uncovered task. |
| I8-INT01 | Clean Compose startup | Empty Docker volumes and documented environment | PostgreSQL/pgvector, Ollama and app become healthy; migrations apply | Pass if two consecutive clean starts succeed. |
| I8-INT02 | Full critical matrix | All fixtures from Interns 1-7 | Machine-readable summary with owner and evidence | Pass if every hard constraint test passes and failures are reproducible. |
| I8-E2E01 | Final two-user demonstration | Exact/partial duplicate, mixed question, conflict, no-answer and injection | Timed verified demo with zero leakage and correct reuse | Pass if no critical/high defects remain and recovery steps work. |

## 4. Project Folder Structure & Ownership

This is the approved **prototype-sized** structure. It separates modules that have different owners or security boundaries, but avoids production-only layers and one-folder-per-intern organization. Python package marker files (`__init__.py`) may be added where required and are intentionally omitted from the diagram. `REVIEW` identifies files that require another intern's sign-off before merging.

```text
multi-agent-document-query/
├── README.md                              # owner: Intern 2; REVIEW: all module owners + Intern 8
├── pyproject.toml                         # owner: Intern 2; REVIEW: Intern 8
├── .env.example                           # owner: Intern 2; REVIEW: Interns 4 and 8
├── .gitignore                             # owner: Intern 2; REVIEW: Intern 8
├── Dockerfile                             # owner: Intern 8; REVIEW: Intern 2
├── docker-compose.yml                     # owner: Intern 8; REVIEW: Interns 2 and 4
├── app/
│   ├── main.py                            # owner: Intern 7; Streamlit entry; REVIEW: Interns 2 and 8
│   ├── config.py                          # owner: Intern 2; REVIEW: Interns 4 and 8
│   ├── contracts.py                       # owner: Intern 2; REVIEW: all consuming module owners
│   ├── services.py                        # owner: Intern 2; upload/question entry points; REVIEW: Interns 4, 6, 7, 8
│   ├── ingestion/
│   │   ├── registry.py                    # owner: Intern 2; REVIEW: Interns 1, 3 and 8
│   │   ├── html_xml.py                    # owner: Intern 1 only; REVIEW: Interns 4, 5 and 8
│   │   ├── documents.py                   # owner: Intern 2; PDF/PPT/PPTX/DOCX; REVIEW: Interns 4, 5, 8
│   │   └── tabular.py                     # owner: Intern 3; CSV/Excel/LAS; REVIEW: Interns 4, 6, 8
│   ├── calculations/
│   │   └── tools.py                       # owner: Intern 3; controlled operations; REVIEW: Interns 6 and 8
│   ├── storage/
│   │   ├── database.py                    # owner: Intern 4; connection and transactions; REVIEW: Interns 2, 8
│   │   ├── models.py                      # owner: Intern 4; REVIEW: Interns 2, 5 and 8
│   │   ├── hashing.py                     # owner: Intern 4; all four hash levels; REVIEW: Intern 8
│   │   └── indexing.py                    # owner: Intern 4; dedup, chunking and embeddings; REVIEW: Interns 5, 8
│   ├── retrieval/
│   │   ├── authorization.py               # owner: Intern 5; REVIEW: Interns 4 and 8
│   │   ├── search.py                      # owner: Intern 5; keyword/vector/fusion/sufficiency; REVIEW: Interns 4, 6, 8
│   │   └── citations.py                   # owner: Intern 5; REVIEW: Interns 7 and 8
│   ├── agents/
│   │   ├── graph.py                       # owner: Intern 6; state, routes and limits; REVIEW: Interns 7 and 8
│   │   ├── planner.py                     # owner: Intern 6; Agent 1
│   │   ├── document_agent.py              # owner: Intern 6; Agent 2; REVIEW: Intern 5
│   │   ├── tabular_agent.py               # owner: Intern 6; Agent 3; REVIEW: Intern 3
│   │   ├── synthesis_agent.py             # owner: Intern 7; Agent 4; REVIEW: Interns 5 and 8
│   │   └── verification_agent.py          # owner: Intern 7; Agent 5; REVIEW: Interns 6 and 8
│   └── validation/
│       └── checks.py                      # owner: Intern 8; all deterministic gates; REVIEW: Interns 3-7
├── migrations/
│   └── 001_initial_schema.sql             # owner: Intern 4; REVIEW: Interns 2, 5 and 8
├── tests/                                 # maintainer: Intern 8; each module owner owns its test file
│   ├── test_html_xml.py                   # owner: Intern 1; IDs: I1-*
│   ├── test_backend_documents.py          # owner: Intern 2; IDs: I2-*
│   ├── test_tabular_calculations.py       # owner: Intern 3; IDs: I3-*
│   ├── test_storage_dedup.py              # owner: Intern 4; IDs: I4-*
│   ├── test_isolation_retrieval.py        # owner: Intern 5; IDs: I5-*
│   ├── test_langgraph_agents.py           # owner: Intern 6; IDs: I6-*
│   ├── test_ui_synthesis.py               # owner: Intern 7; IDs: I7-*
│   ├── test_validation_runtime.py         # owner: Intern 8; IDs: I8-*
│   ├── test_end_to_end.py                 # owner: Intern 8; REVIEW: all module owners
│   └── fixtures/                          # sample files; Interns 1/2/3 own their formats, Intern 8 owns security data
├── docs/
│   ├── architecture.pdf                   # owner: Intern 2; REVIEW: all interns
│   ├── project_charter.md                 # owner: Intern 2; REVIEW: all interns
│   ├── implementation_notes.md            # section owners: Interns 1-7; REVIEW: Intern 8
│   └── test_report.md                     # owner: Intern 8; REVIEW: all interns
└── .github/
    ├── CODEOWNERS                         # owner: Intern 2; REVIEW: Intern 8
    └── workflows/
        └── tests.yml                      # owner: Intern 8; REVIEW: Intern 2
```

### Mandatory multi-intern sign-off rules

1. A contract file cannot merge until its producer and every named consumer approve it.
2. Database schema/authorization changes require Interns 4, 5 and 8.
3. Agent-state or route-limit changes require Interns 6, 7 and 8.
4. Calculation-tool changes require Interns 3, 6 and 8.
5. UI identity/session changes require Interns 5, 7 and 8.
6. `Dockerfile`, `docker-compose.yml`, CI workflow and release evidence require Interns 2, 4 and 8.
7. Intern 2 is the integration-branch maintainer; Intern 8 may block a release but does not rewrite another owner's module.

## 5. End-to-End Pipeline Coverage Summary

| Pipeline stage | Responsible intern(s) | Input | Output | Test coverage | Folder location |
|---|---|---|---|---|---|
| Simulated identity/session | 7; reviewed by 5/8 | User selection/new session | Immutable user/session context | I7-U01, I5-U03 | `app/main.py` |
| Upload validation/status | 2; UI by 7 | Files + immutable context | Validated upload/status record | I2-U02, I2-INT02 | `app/services.py` |
| Format detection/registry | 2; adapters 1/2/3 | Validated file | Selected deterministic adapter | I2-INT01 | `app/ingestion/registry.py` |
| HTML/XML parsing | 1 only | HTML/XML bytes | ParsedDocument + units/locators | I1-U01..I1-E2E01 | `app/ingestion/html_xml.py` |
| PDF/PPT/PPTX/DOCX parsing | 2 | Document bytes | ParsedDocument + units/locators | I2-U03, I2-U04, I2-E2E01 | `app/ingestion/documents.py` |
| CSV/Excel/LAS parsing | 3 | Tabular/well-log bytes | Typed rows, units and metadata | I3-U01..I3-U03 | `app/ingestion/tabular.py` |
| Raw/document/unit/chunk hashing | 4 | Bytes and normalized content | SHA-256 identifiers/reuse decisions | I4-U01..I4-U04 | `app/storage/hashing.py` |
| Canonical persistence/ownership | 4 | Parsed units, hashes, user metadata | Canonical graph + private user_files | I4-INT01, I4-E2E01 | `app/storage/` + `migrations/` |
| Embedding | 4 | Missing canonical chunk/model pairs | pgvector embedding rows | I4-U01, I4-U04 | `app/storage/indexing.py` |
| Current-session manifest | 5; UI by 7 | Ready owned user files | Authorized manifest IDs | I5-U03, I7-U01 | `app/retrieval/authorization.py` |
| Query planning | 6 | Question + authorized manifest | Schema-valid tasks/candidate IDs | I6-U01 | `app/agents/planner.py` |
| Authorized hybrid retrieval | 5; called by 6 | Subquestion + immutable scope | EvidencePackets/precise gaps | I5-U01..I5-E2E01 | `app/retrieval/search.py` |
| Controlled calculations | 3; selected by 6 | Approved operation + validated args | CalculationPacket | I3-U04, I3-INT01, I3-E2E01 | `app/calculations/tools.py` |
| Agent 2/3 fork/join/retries | 6 | Planned tasks | Joined evidence/calculation packets | I6-U02..I6-E2E01 | `app/agents/graph.py` |
| Evidence synthesis | 7 | Allowlisted packets | Structured draft answer | I7-U02, I7-U03 | `app/agents/synthesis_agent.py` |
| Deterministic validation | 8 | Draft, allowlist, packets, immutable scope | Pass/fail with precise reason | I8-U01..I8-U03, I7-INT01 | `app/validation/checks.py` |
| Semantic grounding | 7 | Deterministically valid draft | PASS/REVISE/RETRIEVE_MORE/ABSTAIN | I7-U04, I6-U04 | `app/agents/verification_agent.py` |
| User-facing answer | 7; citations by 5 | Verified answer/evidence IDs | Cited response or abstention | I7-E2E01, I5-U06 | `app/main.py`, `app/retrieval/citations.py` |
| Docker, regression and release | 8; reviewed by 2/4 | Repository + environment | Reproducible stack and acceptance report | I8-INT01, I8-INT02, I8-E2E01 | `Dockerfile`, `docker-compose.yml`, `tests/` |

## 6. Output Format Requirements

This file is the single source of truth for implementation order, ownership, integration and verification.

### 6.1 Usage rules

1. Keep this charter as one Markdown file in the repository root or `docs/` and link it from `README.md`.
2. Do not create a separate task allocation that contradicts Sections 2, 4 or 5.
3. When a contract, folder or owner changes, update the workflow, task breakdown, tests, folder tree and coverage table in the same pull request.
4. Use the exact test IDs in Section 3 in automated test names or test metadata so release evidence is traceable.
5. Mark checklist tasks complete only when their stated output and tests exist in the assigned folder.
6. Preserve Mermaid diagrams and Markdown tables so the file renders in GitHub-compatible viewers.

### 6.2 Definition of done

The project is complete only when all of the following are true:

- All eight file formats produce deterministic, citation-ready source units.
- Any supported combination of up to five files works within the documented size/row limits.
- Exact and partial duplicates reuse canonical content and only missing chunk/model embeddings are generated.
- Shared canonical storage never grants access; retrieval reaches content only through active-user ownership and current-session manifest filters applied before ranking.
- Single-file, multi-file, calculation, conflict, partial-answer and no-answer tests pass.
- Five logical agents run under deterministic LangGraph routing with validated schemas and bounded retries.
- No arbitrary generated SQL/Python is executable and document instructions remain untrusted data.
- Deterministic citation, authorization, task-coverage and calculation checks pass before semantic verification.
- Two clean Docker starts and the timed two-user demonstration succeed with no open critical/high defects.
- Documentation states that Ollama is acceptable for this sequential laptop demo and vLLM is recommended for concurrent production serving.

**Final release rule:** Individual modules being complete is not enough. Intern 8 signs the acceptance report only after the integrated clean-start stack reproduces the full two-user demonstration and every hard-constraint test passes.
