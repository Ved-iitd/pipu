"""
Interactive & Single-Shot CLI for Pipu (Phases 2–3: Persistent SQLite + HITL Guardrails).

Usage:
    # Interactive daily chat (persists to pipu/pipu_memory.db):
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/pipu/cli.py

    # Single-shot command:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/pipu/cli.py --once "What are my open tasks?"
"""

from __future__ import annotations

import argparse
import json
import uuid
from typing import Any

try:
    from .config import configure_tracing
except ImportError:
    from config import configure_tracing

configure_tracing()

from langchain_core.messages import HumanMessage  # noqa: E402
from langchain_core.tracers.langchain import wait_for_all_tracers  # noqa: E402
from langgraph.types import Command  # noqa: E402

try:
    from .agent import compile_persistent
    from .rag import DEFAULT_NOTES_DIR, LocalHybridKnowledgeBase
    from .store import DEFAULT_DB_PATH, SqliteStore
except ImportError:
    from agent import compile_persistent
    from rag import DEFAULT_NOTES_DIR, LocalHybridKnowledgeBase
    from store import DEFAULT_DB_PATH, SqliteStore


HELP_TEXT = """
Commands:
  /tasks    Show saved To-Do items from SQLite
  /profile  Show saved User Profile from SQLite
  /rules    Show saved Custom Instructions from SQLite
  /notes    List indexed personal notes & chunk counts in pipu/notes/
  /note     Save a quick note: /note Title :: Your markdown note text
  /new      Start a fresh chat thread_id (long-term memory stays intact!)
  /stream   Toggle live node-by-node execution trace on/off
  /help     Show this menu
  /quit     Exit Pipu
""".strip()


def _print_store_section(store: SqliteStore, namespace: tuple[str, ...], title: str) -> None:
    items = store.search(namespace)
    print(f"\n--- {title} ---")
    if not items:
        print("  (empty)")
        return
    for item in items:
        print(f"  [{item.key}] {json.dumps(item.value, indent=2)}")


def _execute_stream_or_invoke(
    pipu_graph,
    payload: Any,
    config: dict[str, Any],
    show_steps: bool,
) -> str:
    if not show_steps:
        result = pipu_graph.invoke(payload, config=config)
        msgs = result.get("messages", [])
        return msgs[-1].content if msgs else ""

    final_reply = ""
    for update in pipu_graph.stream(payload, config=config, stream_mode="updates"):
        if "__interrupt__" in update:
            print("  ↳ [GUARDRAIL] Graph paused at interrupt() — awaiting human decision")
            continue
        for node_name, node_output in update.items():
            if not isinstance(node_output, dict):
                continue
            msgs = node_output.get("messages", [])
            last = msgs[-1] if msgs else None
            tool_calls = getattr(last, "tool_calls", None)
            if tool_calls:
                print(f"  ↳ [{node_name}] → tool call: {tool_calls[0]['name']}({tool_calls[0]['args']})")
            else:
                print(f"  ↳ [{node_name}] completed")
            if node_name == "pipu" and last and last.content and not tool_calls:
                final_reply = last.content
    return final_reply


def run_turn(
    pipu_graph,
    user_text: str,
    *,
    thread_id: str,
    user_id: str,
    category: str,
    show_steps: bool = False,
    auto_decision: str | None = None,
) -> str:
    config = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": user_id,
            "category": category,
        },
        "recursion_limit": 12,
    }
    reply = _execute_stream_or_invoke(
        pipu_graph,
        {"messages": [HumanMessage(content=user_text)]},
        config,
        show_steps,
    )

    # Check if LangGraph paused on a Human-in-the-Loop interrupt()
    while True:
        state_snap = pipu_graph.get_state(config)
        interrupts = getattr(state_snap, "interrupts", None) or ()
        if not interrupts:
            break

        info = interrupts[0].value
        print("\n⚠️  [GUARDRAIL — HUMAN APPROVAL REQUIRED]")
        if isinstance(info, dict):
            for t in info.get("tasks", []):
                print(f"   • [{t['id']}] {t['task']}")
            prompt_str = info.get("prompt", "Approve action? (yes/no)")
        else:
            prompt_str = str(info)

        if auto_decision is not None:
            answer = auto_decision
            print(f"   Auto-decision supplied: {answer}")
        else:
            try:
                answer = input(f"   {prompt_str}: ").strip() or "no"
            except (EOFError, KeyboardInterrupt):
                answer = "no"

        reply = _execute_stream_or_invoke(
            pipu_graph,
            Command(resume=answer),
            config,
            show_steps,
        )

    return reply


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipu — Persistent AI Task Maestro CLI")
    parser.add_argument("--user", default="vedant", help="User ID namespace (default: vedant)")
    parser.add_argument("--category", default="general", help="Memory category (default: general)")
    parser.add_argument("--thread", default=None, help="Conversation thread_id (default: new session ID)")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to SQLite database file")
    parser.add_argument("--once", default=None, help="Send one message, print reply, and exit")
    parser.add_argument("--decision", default=None, help="Auto-answer 'yes'/'no' if HITL interrupt triggers in --once mode")
    parser.add_argument("--steps", action="store_true", help="Show node-by-node graph execution steps")
    args = parser.parse_args()

    thread_id = args.thread or f"cli-{uuid.uuid4().hex[:6]}"
    pipu_graph, checkpointer, store = compile_persistent(args.db)

    try:
        if args.once:
            reply = run_turn(
                pipu_graph,
                args.once,
                thread_id=thread_id,
                user_id=args.user,
                category=args.category,
                show_steps=args.steps,
                auto_decision=args.decision,
            )
            print(f"[Thread: {thread_id}] Pipu:\n{reply}")
            return

        show_steps = args.steps
        print("=" * 60)
        print(f"🤖 Pipu CLI | User: {args.user} | Thread: {thread_id}")
        print(f"💾 SQLite DB: {args.db}")
        print("Type /help for commands, or /quit to exit.")
        print("=" * 60)

        while True:
            try:
                user_input = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if not user_input:
                continue

            cmd = user_input.lower()
            if cmd in ("/quit", "/exit", "quit", "exit", "q"):
                print("Goodbye!")
                break
            if cmd == "/help":
                print(HELP_TEXT)
                continue
            if cmd == "/tasks":
                _print_store_section(store, ("todos", args.category, args.user), "Saved To-Do List")
                continue
            if cmd == "/profile":
                _print_store_section(store, ("profile", args.category, args.user), "Saved User Profile")
                continue
            if cmd == "/rules":
                _print_store_section(store, ("instructions", args.category, args.user), "Custom Instructions")
                continue
            if cmd == "/notes":
                kb = LocalHybridKnowledgeBase(DEFAULT_NOTES_DIR)
                files = kb.list_note_files()
                print(f"\n--- Indexed Knowledge Base ({DEFAULT_NOTES_DIR}) ---")
                print(f"  Files: {len(files)} | Total Chunks: {len(kb.chunks)}")
                for f in files:
                    print(f"   • {f.relative_to(DEFAULT_NOTES_DIR).as_posix()}")
                continue
            if cmd.startswith("/note "):
                raw_note = user_input[6:].strip()
                if "::" not in raw_note:
                    print("Usage: /note Title :: Your note content here")
                    continue
                title, body = raw_note.split("::", 1)
                kb = LocalHybridKnowledgeBase(DEFAULT_NOTES_DIR)
                saved_path = kb.add_note(title, body)
                print(f"📝 Saved & indexed note: {saved_path.name} ({len(kb.chunks)} total chunks)")
                continue
            if cmd == "/new":
                thread_id = f"cli-{uuid.uuid4().hex[:6]}"
                print(f"✨ Started fresh thread: {thread_id} (long-term SQLite memory still active)")
                continue
            if cmd == "/stream":
                show_steps = not show_steps
                print(f"🔍 Step trace mode: {'ON' if show_steps else 'OFF'}")
                continue

            reply = run_turn(
                pipu_graph,
                user_input,
                thread_id=thread_id,
                user_id=args.user,
                category=args.category,
                show_steps=show_steps,
            )
            print(f"\nPipu: {reply}")
    finally:
        wait_for_all_tracers()
        store.close()
        checkpointer.conn.close()


if __name__ == "__main__":
    main()
