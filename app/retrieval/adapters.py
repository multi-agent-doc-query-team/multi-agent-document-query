"""Self-contained adapters used until team embedding/agent services exist."""

from __future__ import annotations

import hashlib
import math
import re
from uuid import UUID


REFERENCE_EMBEDDING_MODEL_ID = UUID("11111111-1111-1111-1111-111111111111")


class DeterministicHashEmbedder:
    """Dependency-free 384D embedding for local integration tests and demos.

    This is deliberately not a production semantic model. It makes the complete
    authorization/retrieval path runnable until Intern 4 supplies the real model.
    """

    model_id = REFERENCE_EMBEDDING_MODEL_ID

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    async def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        return vector if norm == 0 else [value / norm for value in vector]


class DeterministicReformulator:
    """Bounded local substitute for Agent 2 reformulation."""

    async def reformulate(
        self, *, original: str, previous_query: str, attempt: int
    ) -> str:
        suffix = " exact terminology" if attempt == 1 else " related terms synonyms"
        return original + suffix
