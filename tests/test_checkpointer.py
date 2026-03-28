"""Tests for RecallGraphCheckpointer persistence."""
from __future__ import annotations

import uuid

import pytest

from recall_graph.checkpointer import RecallGraphCheckpointer


def _make_checkpoint(checkpoint_id: str | None = None) -> dict:
    cid = checkpoint_id or str(uuid.uuid4())
    return {
        "v": 1,
        "id": cid,
        "ts": "2024-01-01T00:00:00+00:00",
        "channel_values": {"messages": ["hello"]},
        "channel_versions": {"messages": 1},
        "versions_seen": {},
        "pending_sends": [],
    }


def _make_config(thread_id: str, checkpoint_id: str | None = None) -> dict:
    cfg: dict = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
    if checkpoint_id:
        cfg["configurable"]["checkpoint_id"] = checkpoint_id
    return cfg


def _make_metadata() -> dict:
    return {"source": "input", "step": 0, "writes": {}}


def test_put_and_get(checkpointer: RecallGraphCheckpointer) -> None:
    """Store a checkpoint with put(), retrieve it with get() using same thread_id."""
    thread_id = f"thread-{uuid.uuid4()}"
    config = _make_config(thread_id)
    checkpoint = _make_checkpoint()

    checkpointer.put(config, checkpoint, _make_metadata(), {})

    retrieved = checkpointer.get(config)
    assert retrieved is not None
    assert retrieved["id"] == checkpoint["id"]
    assert retrieved["channel_values"] == checkpoint["channel_values"]


def test_list_checkpoints(checkpointer: RecallGraphCheckpointer) -> None:
    """Store 3 checkpoints for same thread_id, call list() — expect 3 results in reverse order."""
    thread_id = f"thread-{uuid.uuid4()}"
    config = _make_config(thread_id)
    metadata = _make_metadata()

    ids = []
    for i in range(3):
        cp = _make_checkpoint()
        ids.append(cp["id"])
        config = checkpointer.put(config, cp, metadata, {})

    all_tuples = list(checkpointer.list(_make_config(thread_id)))
    assert len(all_tuples) == 3

    returned_ids = [t.checkpoint["id"] for t in all_tuples]
    # Most recent first
    assert returned_ids[0] == ids[-1]


def test_thread_isolation(checkpointer: RecallGraphCheckpointer) -> None:
    """Checkpoints for thread A must not appear when querying thread B."""
    thread_a = f"thread-A-{uuid.uuid4()}"
    thread_b = f"thread-B-{uuid.uuid4()}"
    metadata = _make_metadata()

    cp_a = _make_checkpoint()
    cp_b = _make_checkpoint()

    checkpointer.put(_make_config(thread_a), cp_a, metadata, {})
    checkpointer.put(_make_config(thread_b), cp_b, metadata, {})

    result_a = checkpointer.get(_make_config(thread_a))
    result_b = checkpointer.get(_make_config(thread_b))

    assert result_a is not None
    assert result_b is not None
    assert result_a["id"] == cp_a["id"]
    assert result_b["id"] == cp_b["id"]
    assert result_a["id"] != result_b["id"]

    # Cross-contamination check: thread B should not return thread A's checkpoint
    assert result_b["channel_values"] == cp_b["channel_values"]


def test_get_missing_thread(checkpointer: RecallGraphCheckpointer) -> None:
    """get() on an unknown thread_id must return None without raising."""
    config = _make_config(f"nonexistent-{uuid.uuid4()}")
    result = checkpointer.get(config)
    assert result is None
