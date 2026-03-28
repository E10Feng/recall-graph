"""EpisodeStore — SQLAlchemy models and CRUD for episodic memory."""
from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import (
    Boolean, Column, DateTime, Integer, String, Text, UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, sessionmaker


class Base(DeclarativeBase):
    pass


class Episode(Base):
    __tablename__ = "episodes"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    thread_id = Column(String, nullable=False, index=True)
    content = Column(Text, nullable=False)
    # Stored as JSON-serialized list[float] for cross-DB compatibility.
    # Production PostgreSQL users get a proper vector(1536) column via schema.sql.
    embedding = Column(Text)
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    archived = Column(Boolean, nullable=False, default=False)
    summary_of = Column(Text)  # JSON list of episode IDs
    metadata_ = Column("metadata", Text, nullable=False, default="{}")


class CheckpointRecord(Base):
    __tablename__ = "checkpoints"

    # Integer primary key = alias for SQLite rowid: strict insertion order, free.
    seq = Column(Integer, primary_key=True, autoincrement=True)
    # UUID kept as a separate unique identifier for external references.
    id = Column(String, unique=True, nullable=False, default=lambda: str(uuid.uuid4()))
    thread_id = Column(String, nullable=False, index=True)
    checkpoint_ns = Column(String, nullable=False, default="")
    checkpoint_id = Column(String, nullable=False)
    parent_checkpoint_id = Column(String)
    data = Column(Text, nullable=False)
    metadata_ = Column("metadata", Text, nullable=False, default="{}")
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        UniqueConstraint("thread_id", "checkpoint_ns", "checkpoint_id"),
    )


class CheckpointWrite(Base):
    """Intermediate writes linked to a checkpoint (task outputs, branch decisions)."""

    __tablename__ = "checkpoint_writes"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    thread_id = Column(String, nullable=False, index=True)
    checkpoint_ns = Column(String, nullable=False, default="")
    checkpoint_id = Column(String, nullable=False)
    task_id = Column(String, nullable=False)
    task_path = Column(String, nullable=False, default="")
    idx = Column(Integer, nullable=False)
    channel = Column(String, nullable=False)
    blob = Column(Text)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class EpisodeStore:
    """CRUD interface for the episodes and checkpoints tables."""

    def __init__(
        self,
        connection_string: Optional[str] = None,
        engine=None,
    ) -> None:
        if engine is not None:
            self.engine = engine
        elif connection_string:
            self.engine = create_engine(connection_string)
        else:
            raise ValueError("Provide connection_string or engine")
        Base.metadata.create_all(self.engine)
        self._Session = sessionmaker(bind=self.engine)

    # ------------------------------------------------------------------ #
    # Episodes                                                             #
    # ------------------------------------------------------------------ #

    def create_episode(
        self,
        thread_id: str,
        content: str,
        embedding: Optional[list[float]] = None,
        metadata: Optional[dict] = None,
        summary_of: Optional[list[str]] = None,
        created_at: Optional[datetime] = None,
    ) -> str:
        episode_id = str(uuid.uuid4())
        with self._Session() as session:
            ep = Episode(
                id=episode_id,
                thread_id=thread_id,
                content=content,
                embedding=json.dumps(embedding) if embedding is not None else None,
                metadata_=json.dumps(metadata or {}),
                summary_of=json.dumps(summary_of) if summary_of is not None else None,
                created_at=created_at or datetime.now(timezone.utc),
            )
            session.add(ep)
            session.commit()
        return episode_id

    def get_episode(self, episode_id: str) -> Optional[dict]:
        with self._Session() as session:
            ep = session.get(Episode, episode_id)
            if ep is None:
                return None
            return self._episode_to_dict(ep)

    def get_episodes_for_thread(
        self,
        thread_id: str,
        include_archived: bool = False,
        older_than: Optional[datetime] = None,
    ) -> list[dict]:
        with self._Session() as session:
            q = session.query(Episode).filter(Episode.thread_id == thread_id)
            if not include_archived:
                q = q.filter(Episode.archived == False)  # noqa: E712
            if older_than is not None:
                q = q.filter(Episode.created_at < older_than)
            return [self._episode_to_dict(ep) for ep in q.all()]

    def search_similar(
        self,
        thread_id: str,
        query_embedding: list[float],
        k: int = 5,
    ) -> list[dict]:
        """Return top-k episodes by cosine similarity to query_embedding.

        Uses Python-side cosine similarity for SQLite/test compat.
        In production with PostgreSQL + pgvector you can swap in SQL for speed.
        """
        with self._Session() as session:
            eps = (
                session.query(Episode)
                .filter(Episode.thread_id == thread_id)
                .filter(Episode.archived == False)  # noqa: E712
                .filter(Episode.embedding.isnot(None))
                .all()
            )
            scored = []
            for ep in eps:
                ep_embedding = json.loads(ep.embedding)
                score = _cosine_similarity(query_embedding, ep_embedding)
                scored.append((score, self._episode_to_dict(ep)))
            scored.sort(key=lambda x: x[0], reverse=True)
            results = []
            for score, ep_dict in scored[:k]:
                ep_dict["score"] = score
                results.append(ep_dict)
            return results

    def archive_episode(self, episode_id: str) -> None:
        with self._Session() as session:
            ep = session.get(Episode, episode_id)
            if ep:
                ep.archived = True
                session.commit()

    def delete_episode(self, episode_id: str) -> None:
        with self._Session() as session:
            ep = session.get(Episode, episode_id)
            if ep:
                session.delete(ep)
                session.commit()

    # ------------------------------------------------------------------ #
    # Checkpoints                                                          #
    # ------------------------------------------------------------------ #

    def save_checkpoint(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
        parent_checkpoint_id: Optional[str],
        data: str,
        metadata: str,
    ) -> None:
        with self._Session() as session:
            existing = (
                session.query(CheckpointRecord)
                .filter_by(
                    thread_id=thread_id,
                    checkpoint_ns=checkpoint_ns,
                    checkpoint_id=checkpoint_id,
                )
                .first()
            )
            if existing:
                existing.data = data
                existing.metadata_ = metadata
            else:
                record = CheckpointRecord(
                    id=str(uuid.uuid4()),
                    thread_id=thread_id,
                    checkpoint_ns=checkpoint_ns,
                    checkpoint_id=checkpoint_id,
                    parent_checkpoint_id=parent_checkpoint_id,
                    data=data,
                    metadata_=metadata,
                )
                session.add(record)
            session.commit()

    def get_checkpoint(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: Optional[str] = None,
    ) -> Optional[CheckpointRecord]:
        with self._Session() as session:
            q = session.query(CheckpointRecord).filter_by(
                thread_id=thread_id, checkpoint_ns=checkpoint_ns
            )
            if checkpoint_id:
                q = q.filter_by(checkpoint_id=checkpoint_id)
            else:
                q = q.order_by(CheckpointRecord.seq.desc())
            record = q.first()
            if record is None:
                return None
            session.expunge(record)
            return record

    def list_checkpoints(
        self,
        thread_id: str,
        checkpoint_ns: str,
        before_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list[CheckpointRecord]:
        with self._Session() as session:
            q = (
                session.query(CheckpointRecord)
                .filter_by(thread_id=thread_id, checkpoint_ns=checkpoint_ns)
                .order_by(CheckpointRecord.seq.desc())
            )
            if before_id:
                ref = (
                    session.query(CheckpointRecord)
                    .filter_by(
                        thread_id=thread_id,
                        checkpoint_ns=checkpoint_ns,
                        checkpoint_id=before_id,
                    )
                    .first()
                )
                if ref:
                    q = q.filter(CheckpointRecord.seq < ref.seq)
            if limit:
                q = q.limit(limit)
            records = q.all()
            for r in records:
                session.expunge(r)
            return records

    # ------------------------------------------------------------------ #
    # Checkpoint writes (intermediate task outputs)                        #
    # ------------------------------------------------------------------ #

    def save_writes(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
        task_id: str,
        task_path: str,
        writes: list[tuple[str, Any]],
    ) -> None:
        with self._Session() as session:
            for idx, (channel, value) in enumerate(writes):
                existing = (
                    session.query(CheckpointWrite)
                    .filter_by(
                        thread_id=thread_id,
                        checkpoint_ns=checkpoint_ns,
                        checkpoint_id=checkpoint_id,
                        task_id=task_id,
                        idx=idx,
                    )
                    .first()
                )
                if existing:
                    existing.channel = channel
                    existing.blob = json.dumps(value, default=str)
                else:
                    session.add(
                        CheckpointWrite(
                            id=str(uuid.uuid4()),
                            thread_id=thread_id,
                            checkpoint_ns=checkpoint_ns,
                            checkpoint_id=checkpoint_id,
                            task_id=task_id,
                            task_path=task_path,
                            idx=idx,
                            channel=channel,
                            blob=json.dumps(value, default=str),
                        )
                    )
            session.commit()

    def get_writes(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
    ) -> list[tuple[str, str, Any]]:
        """Return (task_id, channel, value) tuples for the checkpoint."""
        with self._Session() as session:
            rows = (
                session.query(CheckpointWrite)
                .filter_by(
                    thread_id=thread_id,
                    checkpoint_ns=checkpoint_ns,
                    checkpoint_id=checkpoint_id,
                )
                .order_by(CheckpointWrite.task_id, CheckpointWrite.idx)
                .all()
            )
            return [
                (r.task_id, r.channel, json.loads(r.blob) if r.blob else None)
                for r in rows
            ]

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _episode_to_dict(ep: Episode) -> dict:
        return {
            "id": ep.id,
            "thread_id": ep.thread_id,
            "content": ep.content,
            "embedding": json.loads(ep.embedding) if ep.embedding else None,
            "created_at": ep.created_at.isoformat() if ep.created_at else None,
            "archived": ep.archived,
            "summary_of": json.loads(ep.summary_of) if ep.summary_of else None,
            "metadata": json.loads(ep.metadata_) if ep.metadata_ else {},
        }
