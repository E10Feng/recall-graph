# RecallGraph

Drop-in LangGraph checkpointer backed by PostgreSQL/pgvector that gives agents real persistent memory across sessions.

## Problem

LangGraph's `MemorySaver` is ephemeral — agents lose all prior decisions, evolving facts, and context on every process restart. RecallGraph makes agent memory a first-class durable resource: episodic, semantically searchable, auto-summarizing, and trivially integrated.

## Quick Start

```bash
pip install -e .
cp .env.example .env
# Edit .env with your DATABASE_URL and OPENAI_API_KEY
psql $DATABASE_URL -f recall_graph/schema.sql
```

## Usage

### Drop-in checkpointer replacement

```python
from recall_graph import RecallGraphCheckpointer

checkpointer = RecallGraphCheckpointer(connection_string="postgresql+psycopg2://...")
graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "user-123"}}
result = graph.invoke({"messages": [...]}, config=config)
```

### High-level memory API

```python
from recall_graph import RecallMemory

memory = RecallMemory(connection_string="...", openai_api_key="...")

memory.remember("User prefers concise answers", thread_id="user-123")

episodes = memory.recall("What does the user prefer?", thread_id="user-123", k=3)
# [{"id": "...", "content": "...", "score": 0.92, "created_at": "..."}]

memory.summarize_old(thread_id="user-123", days=7)

memory.forget(episode_id="uuid-here")
```

## Running Tests

```bash
pytest tests/ -v
```

Tests use an in-memory SQLite database and mock embeddings — no PostgreSQL required.
