-- RecallGraph PostgreSQL schema
-- Run once: psql $DATABASE_URL -f recall_graph/schema.sql

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS episodes (
    id          VARCHAR PRIMARY KEY,
    thread_id   VARCHAR NOT NULL,
    content     TEXT NOT NULL,
    embedding   vector(1536),
    created_at  TIMESTAMP NOT NULL DEFAULT NOW(),
    archived    BOOLEAN NOT NULL DEFAULT FALSE,
    summary_of  TEXT,       -- JSON list of episode IDs this summarizes
    metadata    JSONB NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_episodes_thread_id ON episodes (thread_id);
CREATE INDEX IF NOT EXISTS idx_episodes_created_at ON episodes (created_at);
CREATE INDEX IF NOT EXISTS idx_episodes_embedding ON episodes
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

CREATE TABLE IF NOT EXISTS checkpoints (
    id                   VARCHAR PRIMARY KEY,
    thread_id            VARCHAR NOT NULL,
    checkpoint_ns        VARCHAR NOT NULL DEFAULT '',
    checkpoint_id        VARCHAR NOT NULL,
    parent_checkpoint_id VARCHAR,
    data                 JSONB NOT NULL,
    metadata             JSONB NOT NULL DEFAULT '{}',
    created_at           TIMESTAMP NOT NULL DEFAULT NOW(),
    UNIQUE (thread_id, checkpoint_ns, checkpoint_id)
);

CREATE INDEX IF NOT EXISTS idx_checkpoints_thread ON checkpoints (thread_id, checkpoint_ns, created_at DESC);
