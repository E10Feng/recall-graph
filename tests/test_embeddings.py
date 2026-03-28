"""Tests for EmbeddingService + semantic search via EpisodeStore."""
from __future__ import annotations

import uuid

import pytest

from recall_graph.store import EpisodeStore
from tests.conftest import make_fake_embedding


def test_semantic_search(episode_store: EpisodeStore) -> None:
    """Store 5 varied episodes; recall('python programming', k=2) returns the Python episode first."""
    thread_id = f"thread-{uuid.uuid4()}"

    episodes = [
        "I enjoy python programming and writing code",
        "The best food is pizza from a wood-fired oven",
        "Football is the most popular sport worldwide",
        "The weather today is sunny and warm",
        "Cooking pasta is my favourite evening activity",
    ]

    for content in episodes:
        embedding = make_fake_embedding(content)
        episode_store.create_episode(
            thread_id=thread_id,
            content=content,
            embedding=embedding,
        )

    query_embedding = make_fake_embedding("python programming")
    results = episode_store.search_similar(
        thread_id=thread_id,
        query_embedding=query_embedding,
        k=2,
    )

    assert len(results) == 2
    # The Python episode should be the top result
    assert "python" in results[0]["content"].lower()
    # Top result must have highest score
    assert results[0]["score"] >= results[1]["score"]
