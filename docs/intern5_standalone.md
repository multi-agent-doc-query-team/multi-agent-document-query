# Intern 5 Standalone Reference Environment

This environment completes authorization, hybrid retrieval, citations, and a
two-user demonstration without waiting for other modules. All database contracts
are provisional and must be reviewed by Interns 2, 4, and 8 before integration.

## Start and initialize

```powershell
docker compose -f docker-compose.intern5.yml up -d
Get-Content migrations/900_intern5_reference_schema.sql |
  docker compose -f docker-compose.intern5.yml exec -T postgres psql -U postgres -d document_query
$env:INTERN5_DATABASE_URL="postgresql://postgres:postgres@localhost:55432/document_query"
python scripts/seed_intern5_demo.py --database-url $env:INTERN5_DATABASE_URL
```

## Prove isolation

User A owns the seeded file and should receive evidence:

```powershell
python scripts/demo_intern5.py --database-url $env:INTERN5_DATABASE_URL `
  --user-id aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa `
  --session-id aaaaaaaa-1111-1111-1111-aaaaaaaaaaaa
```

User B has no ownership and should receive missing evidence:

```powershell
python scripts/demo_intern5.py --database-url $env:INTERN5_DATABASE_URL `
  --user-id bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb `
  --session-id bbbbbbbb-1111-1111-1111-bbbbbbbbbbbb
```

Grant User B a separate private pointer to the same canonical content, then rerun:

```powershell
python scripts/seed_intern5_demo.py --database-url $env:INTERN5_DATABASE_URL --grant-user-b
```

The second user can now retrieve while the canonical chunk and embedding remain
single shared rows. Hash equality enables reuse; it never grants access.

## Assumptions

- PostgreSQL 16 with pgvector and 384-dimensional vectors.
- `user_file_id` is the private authority key.
- `ready` is the only searchable status.
- The deterministic hash embedder is for local verification, not production quality.
- Ranking weights are keyword 0.40 and vector 0.60.
- Query reformulation is limited to two attempts.
