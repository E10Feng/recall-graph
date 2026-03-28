"""Tests for the RecallMemory high-level API."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from recall_graph.memory import RecallMemory
from recall_graph.store import EpisodeStore
from tests.conftest import make_fake_embedding


def test_remember_and_recall(recall_memory: RecallMemory) -> None:
    """remember('User loves pizza') then recall('food preferences') returns pizza episode."""
    thread_id = f"thread-{uuid.uuid4()}"

    recall_memory.remember("User loves pizza", thread_id=thread_id)

    results = recall_memory.recall("food preferences", thread_id=thread_id)
    assert len(results) >= 1
    assert any("pizza" in r["content"].lower() for r in results)


def test_recall_thread_isolation(recall_memory: RecallMemory) -> None:
    """Memories stored in thread A must not appear when recalling from thread B."""
    thread_a = f"thread-A-{uuid.uuid4()}"
    thread_b = f"thread-B-{uuid.uuid4()}"

    recall_memory.remember("Secret info for thread A only", thread_id=thread_a)

    results = recall_memory.recall("secret info", thread_id=thread_b)
    assert results == []


def test_recall_empty(recall_memory: RecallMemory) -> None:
    """recall() on a fresh thread with no episodes returns empty list without error."""
    thread_id = f"fresh-{uuid.uuid4()}"
    results = recall_memory.recall("anything at all", thread_id=thread_id)
    assert results == []


def test_summarize_old(recall_memory_with_mock_llm: RecallMemory) -> None:
    """Episodes older than N days get archived; one summary episode is created."""
    memory = recall_memory_with_mock_llm
    thread_id = f"thread-{uuid.uuid4()}"
    store: EpisodeStore = memory._store

    old_ts = datetime.now(timezone.utc) - timedelta(days=10)

    for content in ["User likes coffee", "User dislikes loud music", "User works from home"]:
        embedding = make_fake_embedding(content)
        store.create_episode(
            thread_id=thread_id,
            content=content,
            embedding=embedding,
            created_at=old_ts,
        )

    # Confirm 3 active episodes before summarization
    before = store.get_episodes_for_thread(thread_id, include_archived=False)
    assert len(before) == 3

    summary_id = memory.summarize_old(thread_id=thread_id, days=7)
    assert summary_id is not None

    # Old episodes must be archived
    old_eps = store.get_episodes_for_thread(thread_id, include_archived=False, older_than=old_ts)
    assert old_eps == []

    # Summary episode must exist and not be archived
    summary_ep = store.get_episode(summary_id)
    assert summary_ep is not None
    assert summary_ep["archived"] is False
    assert summary_ep["summary_of"] is not None
    assert len(summary_ep["summary_of"]) == 3
