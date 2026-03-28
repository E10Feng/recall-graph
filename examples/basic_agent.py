"""Minimal LangGraph agent using RecallGraphCheckpointer.

Requires:
    DATABASE_URL and OPENAI_API_KEY set in .env

Run:
    python examples/basic_agent.py
"""
from __future__ import annotations

import os
from dotenv import load_dotenv

load_dotenv()

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing import Annotated
from typing_extensions import TypedDict

from recall_graph import RecallGraphCheckpointer


class State(TypedDict):
    messages: Annotated[list, add_messages]


def chatbot(state: State) -> State:
    llm = ChatOpenAI(model="gpt-4o-mini")
    return {"messages": [llm.invoke(state["messages"])]}


def build_graph(checkpointer):
    builder = StateGraph(State)
    builder.add_node("chatbot", chatbot)
    builder.add_edge(START, "chatbot")
    builder.add_edge("chatbot", END)
    return builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    connection_string = os.environ["DATABASE_URL"]
    checkpointer = RecallGraphCheckpointer(connection_string=connection_string)
    graph = build_graph(checkpointer)

    config = {"configurable": {"thread_id": "demo-thread-1"}}

    print("Turn 1:")
    result = graph.invoke({"messages": [("user", "What is the capital of France?")]}, config=config)
    print(result["messages"][-1].content)

    print("\nTurn 2 (same thread — agent remembers context):")
    result = graph.invoke({"messages": [("user", "And what language do they speak there?")]}, config=config)
    print(result["messages"][-1].content)

    print("\nSimulating restart — creating new checkpointer instance...")
    checkpointer2 = RecallGraphCheckpointer(connection_string=connection_string)
    graph2 = build_graph(checkpointer2)

    print("Turn 3 (new process, same thread — state survives restart):")
    result = graph2.invoke({"messages": [("user", "Remind me, what were we just discussing?")]}, config=config)
    print(result["messages"][-1].content)
