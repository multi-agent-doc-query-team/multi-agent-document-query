# Storage Integration Guide

## 1. Purpose

This document explains how the document parsers and application upload workflow integrate with the PostgreSQL, pgvector, hashing, canonical reuse, and embedding components.

The storage layer is responsible for:

- validating the active user and session;
- calculating deterministic hashes;
- storing original files using content-addressed storage;
- creating private file-ownership records;
- reusing canonical documents, source units, chunks, and embeddings;
- creating embeddings only for missing chunk/model pairs;
- recording reuse statistics and audit events;
- rolling back incomplete database changes after failures.

The storage layer does not parse PDF, DOCX, PPTX, CSV, Excel, HTML, XML, or LAS files. Format-specific parsers must first produce a valid `ParsedDocument`.

---

## 2. Overall Integration Workflow

```text
User uploads a file
        |
        v
Validate user and active session
        |
        v
Select the correct parser
        |
        v
Parser produces ParsedDocument
        |
        v
index_parsed_document()
        |
        +-- Calculate raw-file SHA-256
        +-- Calculate normalized document hash
        +-- Calculate source-unit hashes
        +-- Calculate normalized chunk hashes
        +-- Reuse existing canonical records
        +-- Create private user/session ownership
        +-- Claim only missing embedding rows
        |
        v
IndexingResult
        |
        v
embed_claimed_chunk_ids()
        |
        +-- Call Ollama Nomic embedding model
        +-- Validate 768-dimensional vectors
        +-- Store vectors in PostgreSQL/pgvector
        +-- Mark successful rows as ready
        +-- Mark unsuccessful rows as failed
```

Indexing and embedding are separate operations. The indexing transaction commits canonical content and creates pending embedding rows. Embedding processing happens after the indexing transaction succeeds.

---

## 3. Public Storage Functions

The application should import storage functions through `app.storage`.

```python
from app.storage import (
    create_simulated_user_session,
    embed_claimed_chunk_ids,
    embed_missing_chunks,
    index_parsed_document,
)
```

### `create_simulated_user_session()`

```python
session = create_simulated_user_session("User 1")
```

This creates:

- one unique user;
- one session owned by that user;
- immutable `user_id` and `session_id` values.

This function is intended for the local demonstration and automated tests. If the application has already created the user and session, it should reuse those identifiers.

### `index_parsed_document()`

This is the main parser-to-storage entry point.

```python
indexing_result = index_parsed_document(
    user_id=user_id,
    session_id=session_id,
    filename=filename,
    media_type=media_type,
    file_bytes=file_bytes,
    parsed_document=parsed_document,
)
```

The application must not insert directly into canonical storage tables.

### `embed_claimed_chunk_ids()`

This embeds only the chunk/model pairs claimed by the completed indexing operation.

```python
embedding_result = embed_claimed_chunk_ids(
    embedding_model_id=indexing_result.embedding_model_id,
    canonical_chunk_ids=indexing_result.claimed_embedding_chunk_ids,
)
```

If `claimed_embedding_chunk_ids` is empty, all required embeddings already exist or are already claimed. No redundant embedding call is needed.

### `embed_missing_chunks()`

This function can be used to check a list of canonical chunk IDs and claim any embeddings still missing for the default model.

```python
embedding_result = embed_missing_chunks(
    indexing_result.canonical_chunk_ids
)
```

The normal upload workflow should prefer `embed_claimed_chunk_ids()` immediately after indexing.

---

## 4. Parsed Document Input Contract

Format-specific parsers must return `app.contracts.ParsedDocument`.

```python
from app.contracts import ParsedDocument, SourceUnit
```

A parsed document contains:

| Field | Type | Purpose |
|---|---|---|
| `document_id` | `str` | Parser-generated document identifier |
| `detected_type` | `str` | Detected document format |
| `parser_version` | `str` | Version of the parser that generated the output |
| `complete_normalized_content` | `str` | Complete normalized document content |
| `source_units` | `list[SourceUnit]` | Ordered pages, slides, sections, sheets, row groups, or LAS intervals |
| `table_metadata` | `dict` | Optional document-level table information |
| `warnings` | `list[str]` | Non-fatal parsing warnings |

Each source unit contains:

| Field | Type | Purpose |
|---|---|---|
| `unit_id` | `str` | Unique unit identifier inside the parsed document |
| `unit_type` | `str` | `page`, `slide`, `section`, `sheet`, `row_group`, or `las_interval` |
| `content` | `str` | Extracted text or deterministic text representation |
| `metadata` | `dict` | Page, sheet, section, row, or parser-specific metadata |
| `citation_locator` | `str` | Human-verifiable page, slide, sheet, section, or interval reference |

Duplicate `unit_id` values inside the same parsed document are rejected.

### Table and spreadsheet units

For `sheet` and `row_group` source units, structured table data must be placed in:

```python
source_unit.metadata["table_payload"]
```

The table payload must preserve the meaningful row and column structure. It is included in deterministic table hashing and canonical storage.

Parsers should not store a table once as plain text and again as a second duplicate extraction. They should create one reusable source unit containing the text representation and structured table payload.

---

## 5. Indexing Call Example

```python
from app.storage import (
    embed_claimed_chunk_ids,
    index_parsed_document,
)

indexing_result = index_parsed_document(
    user_id=active_user_id,
    session_id=active_session_id,
    filename=uploaded_file.name,
    media_type=uploaded_file.type,
    file_bytes=uploaded_file_bytes,
    parsed_document=parsed_document,
)

embedding_result = embed_claimed_chunk_ids(
    embedding_model_id=indexing_result.embedding_model_id,
    canonical_chunk_ids=indexing_result.claimed_embedding_chunk_ids,
)
```

The application must pass the exact active `user_id` and `session_id`. It must never accept a user or session identifier generated by document content or an LLM.

---

## 6. Indexing Result

`index_parsed_document()` returns an `IndexingResult`.

| Field | Purpose |
|---|---|
| `user_file_id` | Private ownership record for this user’s file |
| `canonical_document_id` | Reusable canonical document identifier |
| `raw_file_hash` | SHA-256 hash of the original uploaded bytes |
| `duplicate_kind` | Classification of the detected reuse |
| `statistics` | Counts of new and reused records |
| `canonical_chunk_ids` | All canonical chunks belonging to this uploaded document |
| `embedding_model_id` | Registered embedding-model configuration |
| `claimed_embedding_chunk_ids` | Only chunks requiring embedding for this model |

Possible `duplicate_kind` values are:

| Value | Meaning |
|---|---|
| `new` | No reusable document, unit, or chunk content was found |
| `exact_file_reuse` | The exact uploaded bytes were already stored |
| `normalized_document_reuse` | Different file bytes produced the same normalized document |
| `partial_content_reuse` | Some source units or chunks were reused, but other content was new |

The reuse statistics contain:

- `raw_file_reused`;
- `canonical_document_reused`;
- `ownership_reused`;
- `new_units`;
- `reused_units`;
- `new_chunks`;
- `reused_chunks`.

These values can be displayed in the demonstration without revealing whether another user previously uploaded the same content.

---

## 7. Hashing and Duplicate Reuse

The storage workflow uses SHA-256 at multiple levels.

### Raw-file hash

The original uploaded bytes are hashed before parsing.

```text
SHA-256(original file bytes)
```

Matching raw hashes indicate exact byte-level duplicates.

### Normalized-document hash

The parser’s normalized document content is hashed with a versioned normalization profile.

This allows reuse when two files have different binary formatting but produce the same normalized content.

### Source-unit hash

Every page, slide, section, sheet, row group, or LAS interval is normalized and hashed separately.

For example, if User 1 uploads a 10-page PDF and User 2 uploads an 11-page PDF containing the same first 10 pages, the first 10 canonical source units can be reused. Only page 11 requires new storage, chunks, and embeddings.

### Canonical-chunk hash

Each normalized text or structured-table chunk is hashed. Identical canonical chunks share one reusable chunk and one embedding for each embedding model.

Hash matching does not give a user access to another user’s files. It only allows the internal canonical content and embedding records to be reused.

---

## 8. User Isolation

Canonical content may be shared internally, but authorization is always private.

The following rule must be preserved:

```text
Shared canonical content is reachable only through an authorized
user → session → user_files/session manifest relationship.
```

If User 1 uploads `a.pdf` and `c.docx`, and User 2 uploads only the same `a.pdf`:

- both users may reference the canonical content and embeddings of `a.pdf`;
- User 1 has private ownership records for `a.pdf` and `c.docx`;
- User 2 has a private ownership record only for `a.pdf`;
- User 2 cannot retrieve or query `c.docx`;
- the system must never tell User 2 that another user uploaded `a.pdf`.

Similarity search must be restricted to authorized canonical document and chunk IDs before results are returned.

Shared hashes or embeddings must never be treated as proof of user authorization.

---

## 9. Main Database Tables

| Table | Purpose |
|---|---|
| `users` | Stores simulated users |
| `sessions` | Stores sessions owned by users |
| `raw_file_objects` | Stores hash-addressed original-file information |
| `canonical_documents` | Stores reusable normalized document identities |
| `user_files` | Private user ownership of canonical documents |
| `session_manifest_entries` | Makes owned files available inside an authorized session |
| `document_units` | Maps document-specific occurrences to reusable source units |
| `source_units` | Stores reusable pages, slides, sections, sheets, row groups, and intervals |
| `unit_chunks` | Maps ordered source units and chunking profiles to canonical chunks |
| `canonical_chunks` | Stores reusable normalized text and structured-table chunks |
| `embedding_models` | Stores model name, revision, dimension, metric, and configuration hash |
| `chunk_embeddings` | Stores one vector for each canonical chunk/model pair |
| `audit_events` | Stores indexing, reuse, and processing audit information |

There is no separate table for unique-file embeddings and shared-file embeddings. All embeddings are stored canonically in `chunk_embeddings`.

Private ownership tables determine which canonical content each user can access.

---

## 10. Embedding Rules

The configured embedding model is Nomic with 768-dimensional vectors.

The unique identity of an embedding is:

```text
(canonical_chunk_id, embedding_model_id)
```

The database constraint prevents the same canonical chunk from being embedded repeatedly with the same model configuration.

Embedding states are:

| Status | Meaning |
|---|---|
| `pending` | The embedding has been claimed but is not complete |
| `ready` | A valid vector has been stored |
| `failed` | Embedding generation failed and an error was recorded |

Vectors must:

- contain exactly 768 values;
- contain only finite numbers;
- not be zero vectors;
- be normalized before storage when required by the model profile.

Only `ready` embeddings should be used by retrieval.

---

## 11. Transactions, Concurrency, and Rollback

The storage layer uses database transactions and uniqueness constraints to prevent duplicate canonical records.

It includes:

- PostgreSQL advisory locking for concurrent raw-file ingestion;
- conflict-safe raw-file creation;
- conflict-safe private ownership creation;
- conflict-safe source-unit and chunk reuse;
- unique chunk/model embedding claims;
- authorization checking before raw-file storage;
- atomic filesystem replacement for original-file objects;
- cleanup of newly written raw-file objects after transaction failure.

If indexing fails before commit, incomplete database changes are rolled back.

Embedding processing occurs after the indexing transaction. Therefore, an Ollama failure does not remove successfully indexed canonical content. Instead, the related embedding row is marked `failed` and can be retried safely.

---

## 12. Integration Responsibilities

### Parser interns

Parser owners must:

- produce a valid `ParsedDocument`;
- preserve stable source-unit ordering;
- provide unique `unit_id` values;
- provide citation locators;
- provide structured `table_payload` data for sheets and row groups;
- avoid writing directly to PostgreSQL storage tables.

### Storage intern

The storage owner must:

- maintain migrations, tables, constraints, and indexes;
- maintain deterministic hashing;
- maintain canonical lookup/create/reuse;
- maintain private ownership mapping;
- maintain missing-embedding claims and vector persistence;
- provide integration tests and database verification queries.

### Application integration intern

The application integration owner must:

- call `index_parsed_document()` after successful parsing;
- call `embed_claimed_chunk_ids()` after indexing commits;
- pass immutable active user/session identifiers;
- show safe duplicate/reuse statistics;
- avoid exposing another user’s ownership information;
- handle indexing and embedding errors without fabricating success.

### Retrieval intern

The retrieval owner must:

- perform the authorization join before returning similarity results;
- restrict retrieval to files owned by the active user and available session;
- retrieve only `ready` embeddings;
- preserve citation ownership and source locators.

---

## 13. Required Integration Tests

The storage integration must demonstrate:

1. Exact duplicate reuse using the same bytes and different filenames.
2. Cross-user exact reuse with separate private ownership rows.
3. Normalized-document reuse for differently formatted equivalent content.
4. Partial reuse using a 10-page document and an 11-page variant.
5. Concurrent creation of the same canonical chunk/model embedding.
6. Rollback after a forced indexing error.
7. Structured table storage and hashing.
8. Embedding reuse without redundant Ollama calls.
9. User isolation during authorized retrieval.
10. Citation locators remaining connected to the correct document occurrence.

---

## 14. Expected Application Behaviour

For a new file, the application may show:

```text
File processed successfully.
New source units: 11
Reused source units: 0
New chunks: 15
Reused chunks: 0
```

For an exact re-upload by the same user, it may show:

```text
This file is already available in your session.
No duplicate embedding was created.
```

For partial reuse, it may show:

```text
File processed successfully.
Existing content was reused.
New source units: 1
Reused source units: 10
```

The application must not display:

```text
Another user previously uploaded this file.
```

---

## 15. Integration Completion Criteria

Storage integration is complete when:

- all migrations run successfully;
- PostgreSQL reports the embedding column as `vector(768)`;
- parser outputs can be indexed without contract errors;
- exact duplicates reuse canonical records;
- partial duplicates reuse common source units and chunks;
- only missing chunk/model pairs are embedded;
- every user receives a separate private ownership record;
- unauthorized retrieval returns no rows;
- citations remain linked to the correct document occurrence;
- failures do not leave incomplete ownership or database records;
- all Intern 4 storage and integration tests pass.