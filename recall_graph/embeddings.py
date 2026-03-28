"""EmbeddingService — wraps OpenAI embeddings (or any inject-able embed function)."""
from __future__ import annotations

import os
from typing import Callable, Optional

EMBEDDING_DIM = 1536
EMBEDDING_MODEL = "text-embedding-3-small"


class EmbeddingService:
    """Generates text embeddings.

    In production, uses OpenAI ``text-embedding-3-small``.
    Pass ``embed_fn`` to inject a custom / mock implementation for testing.
    """

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        embed_fn: Optional[Callable[[str], list[float]]] = None,
    ) -> None:
        self._embed_fn = embed_fn
        if embed_fn is None:
            from openai import OpenAI

            key = openai_api_key or os.environ.get("OPENAI_API_KEY")
            if not key:
                raise ValueError(
                    "openai_api_key is required when embed_fn is not provided"
                )
            self._client = OpenAI(api_key=key)

    def embed(self, text: str) -> list[float]:
        """Return a 1536-dim embedding vector for *text*."""
        if self._embed_fn is not None:
            return self._embed_fn(text)
        response = self._client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=text,
        )
        return response.data[0].embedding
