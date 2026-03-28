"""Demonstrates the RecallMemory remember/recall/summarize cycle.

Requires:
    DATABASE_URL and OPENAI_API_KEY set in .env

Run:
    python examples/memory_demo.py
"""
from __future__ import annotations

import os
from dotenv import load_dotenv

load_dotenv()

from recall_graph import RecallMemory

if __name__ == "__main__":
    memory = RecallMemory(
        connection_string=os.environ["DATABASE_URL"],
        openai_api_key=os.environ.get("OPENAI_API_KEY"),
    )
    thread_id = "demo-user-42"

    print("=== Storing memories ===")
    memory.remember("User prefers concise, direct answers", thread_id=thread_id)
    memory.remember("User is building a customer support chatbot", thread_id=thread_id)
    memory.remember("User dislikes responses longer than 3 sentences", thread_id=thread_id)
    memory.remember("Previous session: user asked about rate limiting", thread_id=thread_id)
    print("Stored 4 memories.\n")

    print("=== Recalling relevant memories ===")
    results = memory.recall("response style preferences", thread_id=thread_id, k=3)
    for r in results:
        print(f"  [{r['score']:.3f}] {r['content']}")

    print("\n=== Summarizing old memories (days=0 to force all) ===")
    summary_id = memory.summarize_old(thread_id=thread_id, days=0)
    print(f"Summary episode id: {summary_id}")

    print("\n=== Recalling after summarization ===")
    results = memory.recall("user preferences", thread_id=thread_id, k=3)
    for r in results:
        print(f"  [{r['score']:.3f}] {r['content']}")
