"""RecallGraphCheckpointer — LangGraph BaseCheckpointSaver backed by PostgreSQL."""
from __future__ import annotations

import json
import os
from typing import Any, Iterator, Optional, Sequence

from sqlalchemy import create_engine

from .store import EpisodeStore

try:
    from langgraph.checkpoint.base import (
        BaseCheckpointSaver,
        ChannelVersions,
        Checkpoint,
        CheckpointMetadata,
        CheckpointTuple,
    )
    from langchain_core.runnables import RunnableConfig
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "langgraph and langchain-core are required. "
        "Install with: pip install langgraph langchain-core"
    ) from exc

try:
    from langchain_core.load import dumps as lc_dumps, loads as lc_loads

    def _serialize(obj: Any) -> str:
        return lc_dumps(obj)

    def _deserialize(s: str) -> Any:
        return lc_loads(s)

except Exception:  # fallback
    def _serialize(obj: Any) -> str:
        return json.dumps(obj)

    def _deserialize(s: str) -> Any:
        return json.loads(s)


def _get_configurable(config: RunnableConfig) -> dict:
    return config.get("configurable", {})


class RecallGraphCheckpointer(BaseCheckpointSaver):
    """Synchronous LangGraph checkpointer persisted in PostgreSQL via SQLAlchemy.

    Drop-in replacement for ``MemorySaver``::

        checkpointer = RecallGraphCheckpointer(connection_string="postgresql+psycopg2://...")
        graph = builder.compile(checkpointer=checkpointer)
    """

    def __init__(
        self,
        connection_string: Optional[str] = None,
        engine=None,
    ) -> None:
        super().__init__()
        if engine is not None:
            _engine = engine
        elif connection_string:
            _engine = create_engine(connection_string)
        else:
            url = os.environ.get("DATABASE_URL")
            if not url:
                raise ValueError(
                    "Provide connection_string, engine, or set DATABASE_URL env var"
                )
            _engine = create_engine(url)
        self._store = EpisodeStore(engine=_engine)

    # ------------------------------------------------------------------ #
    # BaseCheckpointSaver interface                                        #
    # ------------------------------------------------------------------ #

    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        cfg = _get_configurable(config)
        thread_id: str = cfg.get("thread_id", "")
        checkpoint_ns: str = cfg.get("checkpoint_ns", "")
        checkpoint_id: Optional[str] = cfg.get("checkpoint_id")

        record = self._store.get_checkpoint(
            thread_id=thread_id,
            checkpoint_ns=checkpoint_ns,
            checkpoint_id=checkpoint_id,
        )
        if record is None:
            return None

        checkpoint: Checkpoint = _deserialize(record.data)
        metadata: CheckpointMetadata = json.loads(record.metadata_)

        config_for_checkpoint: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": record.checkpoint_id,
            }
        }
        parent_config: Optional[RunnableConfig] = None
        if record.parent_checkpoint_id:
            parent_config = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": record.parent_checkpoint_id,
                }
            }

        pending_writes = self._store.get_writes(
            thread_id=thread_id,
            checkpoint_ns=checkpoint_ns,
            checkpoint_id=record.checkpoint_id,
        )

        return CheckpointTuple(
            config=config_for_checkpoint,
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    def list(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[dict] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        if config is None:
            return
        cfg = _get_configurable(config)
        thread_id: str = cfg.get("thread_id", "")
        checkpoint_ns: str = cfg.get("checkpoint_ns", "")

        before_id: Optional[str] = None
        if before:
            before_id = _get_configurable(before).get("checkpoint_id")

        records = self._store.list_checkpoints(
            thread_id=thread_id,
            checkpoint_ns=checkpoint_ns,
            before_id=before_id,
            limit=limit,
        )
        for record in records:
            checkpoint: Checkpoint = _deserialize(record.data)
            metadata: CheckpointMetadata = json.loads(record.metadata_)

            config_for_checkpoint: RunnableConfig = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": record.checkpoint_id,
                }
            }
            parent_config: Optional[RunnableConfig] = None
            if record.parent_checkpoint_id:
                parent_config = {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": record.parent_checkpoint_id,
                    }
                }

            pending_writes = self._store.get_writes(
                thread_id=thread_id,
                checkpoint_ns=checkpoint_ns,
                checkpoint_id=record.checkpoint_id,
            )

            yield CheckpointTuple(
                config=config_for_checkpoint,
                checkpoint=checkpoint,
                metadata=metadata,
                parent_config=parent_config,
                pending_writes=pending_writes,
            )

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        cfg = _get_configurable(config)
        thread_id: str = cfg.get("thread_id", "")
        checkpoint_ns: str = cfg.get("checkpoint_ns", "")
        checkpoint_id: str = checkpoint["id"]
        parent_checkpoint_id: Optional[str] = cfg.get("checkpoint_id")

        self._store.save_checkpoint(
            thread_id=thread_id,
            checkpoint_ns=checkpoint_ns,
            checkpoint_id=checkpoint_id,
            parent_checkpoint_id=parent_checkpoint_id,
            data=_serialize(checkpoint),
            metadata=json.dumps(metadata),
        )

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        cfg = _get_configurable(config)
        thread_id: str = cfg.get("thread_id", "")
        checkpoint_ns: str = cfg.get("checkpoint_ns", "")
        checkpoint_id: str = cfg.get("checkpoint_id", "")

        if not checkpoint_id or not writes:
            return

        self._store.save_writes(
            thread_id=thread_id,
            checkpoint_ns=checkpoint_ns,
            checkpoint_id=checkpoint_id,
            task_id=task_id,
            task_path=task_path,
            writes=list(writes),
        )
