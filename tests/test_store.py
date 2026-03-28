"""Tests for EpisodeStore CRUD operations."""
from __future__ import annotations

import uuid

import pytest

from recall_graph.store import EpisodeStore


def test_create_and_get_episode(episode_store: EpisodeStore) -> None:
    """Insert episode with content + embedding, retrieve by id — content and embedding match."""
    thread_id = f"thread-{uuid.uuid4()}"
    content = "User loves Python programming"
    embedding = [0.1] * 1536

    episode_id = episode_store.create_episode(
        thread_id=thread_id,
        content=content,
        embedding=embedding,
    )
    assert episode_id is not None

    retrieved = episode_store.get_episode(episode_id)
    assert retrieved is not None
    assert retrieved["id"] == episode_id
    assert retrieved["content"] == content
    assert retrieved["embedding"] == embedding
    assert retrieved["thread_id"] == thread_id
    assert retrieved["archived"] is False
