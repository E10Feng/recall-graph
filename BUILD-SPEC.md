# RecallGraph — Build Spec

## Overview

RecallGraph is a drop-in LangGraph checkpointer backed by PostgreSQL/pgvector that gives agents real persistent memory across sessions. It solves the fundamental problem that LangGraph's `MemorySaver` dies on every process restart — agents lose prior decisions, evolving facts, and context continuity every time the process restarts.

**Who it's for:** Python developers building LangGraph agents who need cross-session memory without standing up complex infra.

**Pain solved:** MemorySaver is ephemeral. mem0 is shallow. LangGraph's own BaseStore is in-memory. RecallGraph makes agent memory a first-class durable resource: episodic, semantically searchable, auto-summarizing, and trivially integrated.

---

## Architecture

```
User/Agent Code
      │
      ▼
RecallGraphCheckpointer  ←── drop-in replacement for MemorySaver
      │
      ├── checkpoint_put()    → stores full state snapshot in PostgreSQL
      ├── checkpoint_get()    → retrieves latest checkpoint by thread_id
      │
      ▼
EpisodeStore (SQLAlchemy + pgvector)
      │
      ├── episodes table      → episodic memory entries with embeddings
      ├── checkpoints table   → full LangGraph state snapshots (JSONB)
      │
      ▼
EmbeddingService
      │
      ├── embed(text)         → calls OpenAI/Anthropic or local model
      └── cosine search       → pgvector <=> operator

RecallMemory (high-level API)
      │
      ├── remember(content)   → manually store an episode
      ├── recall(query, k)    → semantic search over episodes
      ├── summarize_old()     → compress stale episodes (>N days)
      └── forget(episode_id)  → explicit deletion
```

---

## Tech Stack

- **Python 3.11+**
- **LangGraph 0.2+** — agent framework, checkpointer interface
- **LangChain 0.3+** — LLM abstraction layer
- **PostgreSQL 14+** with **pgvector** extension
- **SQLAlchemy 2.0+** — async ORM for DB access
- **asyncpg** — async PostgreSQL driver
- **OpenAI 1.x** — default embedding model (`text-embedding-3-small`)
- **pytest + pytest-asyncio** — test framework
- **python-dotenv** — env config
- **psycopg2-binary** — sync fallback driver

---

## File Structure

```
recall-graph/
├── BUILD-SPEC.md
├── .gitignore
├── README.md
├── pyproject.toml
├── .env.example
├── recall_graph/
│   ├── __init__.py            # exports: RecallGraphCheckpointer, RecallMemory
│   ├── checkpointer.py        # LangGraph BaseCheckpointSaver subclass
│   ├── store.py               # EpisodeStore — SQLAlchemy models + CRUD
│   ├── embeddings.py          # EmbeddingService — OpenAI embed + pgvector search
│   ├── memory.py              # RecallMemory — high-level API
│   └── schema.sql             # DB migration SQL (run once)
├── examples/
│   ├── basic_agent.py         # Minimal LangGraph agent using RecallGraphCheckpointer
│   └── memory_demo.py         # Demonstrates remember/recall/summarize cycle
└── tests/
    ├── conftest.py            # DB setup/teardown fixtures
    ├── test_checkpointer.py   # Checkpointer persistence tests
    ├── test_store.py          # EpisodeStore CRUD tests
    ├── test_embeddings.py     # Embedding + semantic search tests
    ├── test_memory.py         # RecallMemory API tests
    └── test_integration.py   # End-to-end LangGraph agent + recall tests
```

---

## Core Features (MVP scope only)

1. **PostgreSQL-backed LangGraph checkpointer** — implements `BaseCheckpointSaver`, persists full state snapshots (JSONB) keyed by `thread_id` + `checkpoint_id`. Survives process restarts. Supports `get`, `put`, `list` operations.

2. **Episodic memory store** — separate `episodes` table stores text memories with pgvector embeddings. Each episode has: `id`, `thread_id`, `content`, `embedding`, `created_at`, `summary_of` (nullable, for compressed episodes), `metadata` (JSONB).

3. **Semantic recall** — `RecallMemory.recall(query, k=5)` embeds the query and runs pgvector cosine similarity search to return the top-k most relevant past episodes.

4. **Auto-summarization** — `RecallMemory.summarize_old(days=7)` collects episodes older than N days, summarizes them via LLM into a single compressed episode, marks originals with `archived=True`. Prevents context bloat.

5. **High-level `RecallMemory` API** — wraps the store and embedding service with `remember(content, thread_id)`, `recall(query, thread_id, k)`, `summarize_old(thread_id, days)`, `forget(episode_id)`. Clean enough to call from any LangGraph node as a tool.

---

## Implementation Notes

- **Checkpointer interface:** LangGraph's `BaseCheckpointSaver` requires implementing `get(config)`, `put(config, checkpoint, metadata, new_versions)`, and `list(config, ...)`. Use sync versions (not async) for MVP simplicity — LangGraph supports both.
- **Schema migration:** provide `schema.sql` with `CREATE TABLE IF NOT EXISTS` statements. Include `CREATE EXTENSION IF NOT EXISTS vector;`. Users run this once against their DB.
- **pgvector embedding dimension:** use 1536 for `text-embedding-3-small`. Store as `vector(1536)` column.
- **Connection string:** read from `DATABASE_URL` env var (standard SQLAlchemy/asyncpg format: `postgresql+psycopg2://user:pass@host/db`).
- **Embedding API key:** read from `OPENAI_API_KEY` env var.
- **Checkpoint serialization:** use Python `json` + custom encoder for LangGraph state (may contain non-serializable types — use `langchain_core.load.dumps`/`loads` for safe serialization).
- **Thread isolation:** all queries filter by `thread_id` to ensure multi-tenant safety.
- **No async for MVP:** keep everything synchronous to minimize complexity. LangGraph works fine with sync checkpointers.

---

## API / Interface

### RecallGraphCheckpointer (LangGraph drop-in)

```python
from recall_graph import RecallGraphCheckpointer

checkpointer = RecallGraphCheckpointer(connection_string="postgresql+psycopg2://...")
graph = builder.compile(checkpointer=checkpointer)

# Use exactly like MemorySaver:
config = {"configurable": {"thread_id": "user-123"}}
result = graph.invoke({"messages": [...]}, config=config)
```

### RecallMemory (high-level memory API)

```python
from recall_graph import RecallMemory

memory = RecallMemory(connection_string="...", openai_api_key="...")

# Store a memory
memory.remember("User prefers concise answers", thread_id="user-123")

# Recall relevant memories
episodes = memory.recall("What does the user prefer?", thread_id="user-123", k=3)
# Returns: [{"id": "...", "content": "...", "score": 0.92, "created_at": "..."}]

# Summarize old memories
memory.summarize_old(thread_id="user-123", days=7)

# Delete a memory
memory.forget(episode_id="uuid-here")
```

---

## Setup & Run

```bash
# 1. Install dependencies
pip install -e .

# 2. Set up environment
cp .env.example .env
# Edit .env: set DATABASE_URL and OPENAI_API_KEY

# 3. Run DB migration (requires PostgreSQL with pgvector extension)
psql $DATABASE_URL -f recall_graph/schema.sql

# 4. Run tests
pytest tests/ -v

# 5. Run examples
python examples/basic_agent.py
python examples/memory_demo.py
```

---

## Test Cases

### Test 1: Checkpointer — persist and retrieve state
- **File:** `tests/test_checkpointer.py::test_put_and_get`
- **Run:** `pytest tests/test_checkpointer.py::test_put_and_get -v`
- **What:** Store a checkpoint with `put()`, retrieve it with `get()` using same `thread_id`
- **Expected:** Retrieved checkpoint dict matches stored checkpoint dict exactly

### Test 2: Checkpointer — list checkpoints for thread
- **File:** `tests/test_checkpointer.py::test_list_checkpoints`
- **Run:** `pytest tests/test_checkpointer.py::test_list_checkpoints -v`
- **What:** Store 3 checkpoints for same `thread_id`, call `list()`
- **Expected:** Returns 3 checkpoint tuples in reverse chronological order

### Test 3: Checkpointer — thread isolation
- **File:** `tests/test_checkpointer.py::test_thread_isolation`
- **Run:** `pytest tests/test_checkpointer.py::test_thread_isolation -v`
- **What:** Store checkpoints for `thread_id="A"` and `thread_id="B"`, retrieve each
- **Expected:** Each thread only returns its own checkpoint; no cross-contamination

### Test 4: EpisodeStore — create and retrieve episode
- **File:** `tests/test_store.py::test_create_and_get_episode`
- **Run:** `pytest tests/test_store.py::test_create_and_get_episode -v`
- **What:** Insert episode with content + embedding, retrieve by id
- **Expected:** Retrieved episode content matches input; embedding stored correctly

### Test 5: Semantic recall — top-k similarity search
- **File:** `tests/test_embeddings.py::test_semantic_search`
- **Run:** `pytest tests/test_embeddings.py::test_semantic_search -v`
- **What:** Store 5 episodes with varied content, run `recall("python programming")` with k=2
- **Expected:** Returns 2 results; most relevant episode (about Python) has highest score

### Test 6: RecallMemory — remember and recall round-trip
- **File:** `tests/test_memory.py::test_remember_and_recall`
- **Run:** `pytest tests/test_memory.py::test_remember_and_recall -v`
- **What:** Call `memory.remember("User loves pizza", thread_id="t1")`, then `memory.recall("food preferences", thread_id="t1")`
- **Expected:** Recall returns at least 1 result containing "pizza"

### Test 7: RecallMemory — thread isolation on recall
- **File:** `tests/test_memory.py::test_recall_thread_isolation`
- **Run:** `pytest tests/test_memory.py::test_recall_thread_isolation -v`
- **What:** Store memories in `thread_id="A"`, recall from `thread_id="B"`
- **Expected:** No results returned for thread B (empty list)

### Test 8: Auto-summarization — compresses old episodes
- **File:** `tests/test_memory.py::test_summarize_old`
- **Run:** `pytest tests/test_memory.py::test_summarize_old -v`
- **What:** Create 3 episodes with `created_at` set to 10 days ago, call `summarize_old(days=7)`
- **Expected:** Old episodes marked `archived=True`; 1 new summary episode created

### Test 9: Edge case — recall with no memories stored
- **File:** `tests/test_memory.py::test_recall_empty`
- **Run:** `pytest tests/test_memory.py::test_recall_empty -v`
- **What:** Call `recall()` on a fresh `thread_id` with no episodes stored
- **Expected:** Returns empty list without error

### Test 10: Edge case — checkpointer get on missing thread
- **File:** `tests/test_checkpointer.py::test_get_missing_thread`
- **Run:** `pytest tests/test_checkpointer.py::test_get_missing_thread -v`
- **What:** Call `get()` with a `thread_id` that has never had a checkpoint stored
- **Expected:** Returns `None` without raising an exception

### Test 11: Integration — LangGraph agent with RecallGraphCheckpointer survives restart
- **File:** `tests/test_integration.py::test_agent_survives_restart`
- **Run:** `pytest tests/test_integration.py::test_agent_survives_restart -v`
- **What:** Run a minimal LangGraph graph with checkpointer, store state, create a NEW checkpointer instance (simulating restart), retrieve state
- **Expected:** Second checkpointer instance returns the state stored by first instance
