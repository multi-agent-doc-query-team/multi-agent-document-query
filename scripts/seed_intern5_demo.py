"""Seed deterministic two-user data for the standalone Intern 5 demo."""

from __future__ import annotations
import selectors
import argparse
import asyncio
import hashlib
from uuid import UUID
import argparse
import asyncio
import hashlib
import selectors
import sys
from psycopg import AsyncConnection

from app.retrieval.adapters import DeterministicHashEmbedder

USER_A = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
USER_B = UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
SESSION_A = UUID("aaaaaaaa-1111-1111-1111-aaaaaaaaaaaa")
SESSION_B = UUID("bbbbbbbb-1111-1111-1111-bbbbbbbbbbbb")
DOCUMENT_ID = UUID("dddddddd-dddd-dddd-dddd-dddddddddddd")
USER_FILE_A = UUID("aaaaaaaa-2222-2222-2222-aaaaaaaaaaaa")
USER_FILE_B = UUID("bbbbbbbb-2222-2222-2222-bbbbbbbbbbbb")
DOCUMENT_UNIT = UUID("dddddddd-1111-1111-1111-dddddddddddd")
SOURCE_UNIT = UUID("dddddddd-2222-2222-2222-dddddddddddd")
CHUNK_ID = UUID("dddddddd-3333-3333-3333-dddddddddddd")

TEXT = "The approved reservoir pressure is 3000 psi for the Alpha field."


async def seed(database_url: str, grant_user_b: bool) -> None:
    embedder = DeterministicHashEmbedder()
    vector = await embedder.embed_query(TEXT)
    vector_literal = "[" + ",".join(str(value) for value in vector) + "]"
    text_hash = hashlib.sha256(TEXT.encode("utf-8")).hexdigest()

    async with await AsyncConnection.connect(database_url) as connection:
        async with connection.cursor() as cursor:
            await cursor.execute(
                "INSERT INTO users VALUES (%s, %s), (%s, %s) ON CONFLICT DO NOTHING",
                (USER_A, "User A", USER_B, "User B"),
            )
            await cursor.execute(
                "INSERT INTO sessions VALUES (%s, %s), (%s, %s) ON CONFLICT DO NOTHING",
                (SESSION_A, USER_A, SESSION_B, USER_B),
            )
            await cursor.execute(
                "INSERT INTO embedding_models VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                (embedder.model_id, "deterministic-hash-demo", 384),
            )
            await cursor.execute(
                "INSERT INTO canonical_documents VALUES (%s, %s) ON CONFLICT DO NOTHING",
                (DOCUMENT_ID, text_hash),
            )
            await cursor.execute(
                "INSERT INTO document_units VALUES (%s, %s, 1) ON CONFLICT DO NOTHING",
                (DOCUMENT_UNIT, DOCUMENT_ID),
            )
            await cursor.execute(
                "INSERT INTO source_units VALUES (%s, %s, %s::jsonb, %s) ON CONFLICT DO NOTHING",
                (SOURCE_UNIT, DOCUMENT_UNIT, '{"page": 1}', None),
            )
            await cursor.execute(
                "INSERT INTO canonical_chunks VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                (CHUNK_ID, text_hash, TEXT),
            )
            await cursor.execute(
                "INSERT INTO unit_chunks VALUES (%s, %s, 1) ON CONFLICT DO NOTHING",
                (SOURCE_UNIT, CHUNK_ID),
            )
            await cursor.execute(
                "INSERT INTO chunk_embeddings VALUES (%s, %s, %s::vector) ON CONFLICT DO NOTHING",
                (CHUNK_ID, embedder.model_id, vector_literal),
            )
            await cursor.execute(
                "INSERT INTO user_files VALUES (%s, %s, %s, %s, 'ready') ON CONFLICT DO NOTHING",
                (USER_FILE_A, USER_A, DOCUMENT_ID, "alpha-private.pdf"),
            )
            await cursor.execute(
                "INSERT INTO session_manifest_entries VALUES (%s, %s) ON CONFLICT DO NOTHING",
                (SESSION_A, USER_FILE_A),
            )
            if grant_user_b:
                await cursor.execute(
                    "INSERT INTO user_files VALUES (%s, %s, %s, %s, 'ready') ON CONFLICT DO NOTHING",
                    (USER_FILE_B, USER_B, DOCUMENT_ID, "user-b-copy.pdf"),
                )
                await cursor.execute(
                    "INSERT INTO session_manifest_entries VALUES (%s, %s) ON CONFLICT DO NOTHING",
                    (SESSION_B, USER_FILE_B),
                )
        await connection.commit()
    print("Seed complete. User B ownership:", "granted" if grant_user_b else "not granted")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--database-url",
        required=True,
    )

    parser.add_argument(
        "--grant-user-b",
        action="store_true",
    )

    args = parser.parse_args()

    if sys.platform == "win32":
        with asyncio.Runner(
            loop_factory=lambda: asyncio.SelectorEventLoop(
                selectors.SelectSelector()
            )
        ) as runner:
            runner.run(
                seed(
                    args.database_url,
                    args.grant_user_b,
                )
            )
    else:
        asyncio.run(
            seed(
                args.database_url,
                args.grant_user_b,
            )
        )


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
