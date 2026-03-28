"""Shared pytest fixtures for RecallGraph tests.

All fixtures use SQLite in-memory so no PostgreSQL is needed to run tests.
Embeddings are replaced with a deterministic keyword-based mock.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine

from recall_graph.store import Base, EpisodeStore
from recall_graph.checkpointer import RecallGraphCheckpointer
from recall_graph.embeddings import EmbeddingService
from recall_graph.memory import RecallMemory

# ---------------------------------------------------------------------------
# Deterministic mock embeddings
# ---------------------------------------------------------------------------
# Each keyword maps to a specific dimension index.  Two texts that share
# keywords will have positive cosine similarity; unrelated texts will not.

_KEYWORD_DIMS: dict[str, int] = {
    "python": 0,
    "programming": 1,
    "coding": 1,
    "software": 2,
    "code": 2,
    "food": 100,
    "pizza": 101,
    "cooking": 102,
    "pasta": 101,
    "restaurant": 100,
    "user": 200,
    "prefer": 201,
    "preference": 201,
    "like": 201,
    "loves": 201,
    "memory": 300,
    "remember": 301,
    "forget": 302,
    "history": 303,
    "weather": 400,
    "climate": 401,
    "sports": 500,
    "football": 501,
    "basketball": 502,
}

DIM = 1536


def make_fake_embedding(text: str) -> list[float]:
    """Return a deterministic fake 1536-dim embedding."""
    embedding = [0.0] * DIM
    words = text.lower().split()
    for word in words:
        clean = word.strip(".,!?;:")
        if clean in _KEYWORD_DIMS:
            dim = _KEYWORD_DIMS[clean]
            embedding[dim] += 1.0
    # L2-normalise
    norm = math.sqrt(sum(x * x for x in embedding))
    if norm > 0:
        embedding = [x / norm for x in embedding]
    return embedding


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db_engine(tmp_path):
    # File-based SQLite so that multiple threads (LangGraph uses a thread pool)
    # can each open their own connection to the same database.
    db_file = tmp_path / "test.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        echo=False,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def episode_store(db_engine):
    return EpisodeStore(engine=db_engine)


@pytest.fixture
def checkpointer(db_engine):
    return RecallGraphCheckpointer(engine=db_engine)


@pytest.fixture
def mock_embedding_service():
    return EmbeddingService(embed_fn=make_fake_embedding)


@pytest.fixture
def recall_memory(db_engine, mock_embedding_service):
    store = EpisodeStore(engine=db_engine)
    return RecallMemory(store=store, embedding_service=mock_embedding_service)


@pytest.fixture
def recall_memory_with_mock_llm(db_engine, mock_embedding_service):
    """RecallMemory with a mock LLM that returns a fixed summary."""
    store = EpisodeStore(engine=db_engine)

    def mock_llm(contents: list[str]) -> str:
        return "Summary: " + "; ".join(contents)

    return RecallMemory(
        store=store,
        embedding_service=mock_embedding_service,
        llm=mock_llm,
    )
