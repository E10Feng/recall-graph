"""End-to-end integration: LangGraph agent with RecallGraphCheckpointer survives restart."""
from __future__ import annotations

import uuid

import pytest
from typing import Annotated
from typing_extensions import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from recall_graph.checkpointer import RecallGraphCheckpointer


class SimpleState(TypedDict):
    messages: Annotated[list, add_messages]
    counter: int


def increment_node(state: SimpleState) -> SimpleState:
    return {"counter": state.get("counter", 0) + 1, "messages": []}


def build_simple_graph(checkpointer):
    builder = StateGraph(SimpleState)
    builder.add_node("inc", increment_node)
    builder.add_edge(START, "inc")
    builder.add_edge("inc", END)
    return builder.compile(checkpointer=checkpointer)


def test_agent_survives_restart(db_engine) -> None:
    """State stored by one checkpointer instance is visible to a fresh instance."""
    thread_id = f"restart-test-{uuid.uuid4()}"
    config = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}

    # --- First "process" ---
    checkpointer1 = RecallGraphCheckpointer(engine=db_engine)
    graph1 = build_simple_graph(checkpointer1)
    result1 = graph1.invoke({"messages": [], "counter": 0}, config=config)
    assert result1["counter"] == 1

    # --- Simulate restart: new checkpointer instance, same engine (same DB) ---
    checkpointer2 = RecallGraphCheckpointer(engine=db_engine)
    graph2 = build_simple_graph(checkpointer2)

    # Resume without overriding counter — checkpoint provides counter=1 as starting state
    result2 = graph2.invoke({"messages": []}, config=config)
    assert result2["counter"] == 2  # state carried over, counter incremented again
