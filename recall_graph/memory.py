"""RecallMemory — high-level episodic memory API."""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from .embeddings import EmbeddingService
from .store import EpisodeStore


class RecallMemory:
    """High-level memory API wrapping EpisodeStore and EmbeddingService.

    Can be used standalone or wired into LangGraph nodes as a tool::

        memory = RecallMemory(connection_string="...", openai_api_key="...")
        memory.remember("User prefers concise answers", thread_id="user-123")
        episodes = memory.recall("user preferences", thread_id="user-123")
    """

    def __init__(
        self,
        connection_string: Optional[str] = None,
        openai_api_key: Optional[str] = None,
        *,
        store: Optional[EpisodeStore] = None,
        embedding_service: Optional[EmbeddingService] = None,
        llm: Optional[Any] = None,
    ) -> None:
        if store is not None:
            self._store = store
        elif connection_string:
            self._store = EpisodeStore(connection_string=connection_string)
        else:
            url = os.environ.get("DATABASE_URL")
            if not url:
                raise ValueError(
                    "Provide connection_string, store=, or set DATABASE_URL env var"
                )
            self._store = EpisodeStore(connection_string=url)

        if embedding_service is not None:
            self._embedding_service = embedding_service
        else:
            key = openai_api_key or os.environ.get("OPENAI_API_KEY")
            self._embedding_service = EmbeddingService(openai_api_key=key)

        self._llm = llm  # injectable for testing; lazily initialised for prod

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def remember(
        self,
        content: str,
        thread_id: str,
        metadata: Optional[dict] = None,
    ) -> str:
        """Store a memory episode and return its id."""
        embedding = self._embedding_service.embed(content)
        return self._store.create_episode(
            thread_id=thread_id,
            content=content,
            embedding=embedding,
            metadata=metadata or {},
        )

    def recall(
        self,
        query: str,
        thread_id: str,
        k: int = 5,
    ) -> list[dict]:
        """Return up to *k* episodes most semantically relevant to *query*.

        Each result dict has keys: ``id``, ``content``, ``score``, ``created_at``.
        Returns empty list when no episodes are stored for the thread.
        """
        query_embedding = self._embedding_service.embed(query)
        results = self._store.search_similar(
            thread_id=thread_id,
            query_embedding=query_embedding,
            k=k,
        )
        return [
            {
                "id": r["id"],
                "content": r["content"],
                "score": r.get("score", 0.0),
                "created_at": r.get("created_at"),
            }
            for r in results
        ]

    def summarize_old(
        self,
        thread_id: str,
        days: int = 7,
    ) -> Optional[str]:
        """Compress episodes older than *days* into a single summary episode.

        Returns the id of the new summary episode, or None if nothing to summarize.
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        old_episodes = self._store.get_episodes_for_thread(
            thread_id=thread_id,
            include_archived=False,
            older_than=cutoff,
        )
        if not old_episodes:
            return None

        contents = [ep["content"] for ep in old_episodes]
        summary_text = self._summarize_with_llm(contents)

        # Embed the summary
        summary_embedding = self._embedding_service.embed(summary_text)
        old_ids = [ep["id"] for ep in old_episodes]

        # Create the summary episode
        summary_id = self._store.create_episode(
            thread_id=thread_id,
            content=summary_text,
            embedding=summary_embedding,
            summary_of=old_ids,
            metadata={"is_summary": True},
        )

        # Archive originals
        for ep_id in old_ids:
            self._store.archive_episode(ep_id)

        return summary_id

    def forget(self, episode_id: str) -> None:
        """Permanently delete an episode."""
        self._store.delete_episode(episode_id)

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _summarize_with_llm(self, contents: list[str]) -> str:
        """Call LLM to produce a concise summary of the given episode contents."""
        if self._llm is not None:
            # Injected LLM (callable or LangChain chain)
            if callable(self._llm):
                return self._llm(contents)

        # Default: lazy-import LangChain OpenAI
        try:
            from langchain_openai import ChatOpenAI
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_core.output_parsers import StrOutputParser

            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "You are a concise memory summarizer. "
                        "Summarize the following memory episodes into one short paragraph.",
                    ),
                    ("human", "{episodes}"),
                ]
            )
            chain = prompt | llm | StrOutputParser()
            return chain.invoke({"episodes": "\n".join(f"- {c}" for c in contents)})
        except Exception as exc:
            # Fallback: simple concatenation
            return "Summary of past episodes: " + "; ".join(contents)
