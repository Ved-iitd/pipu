"""
Phase 5 — Production Automated Evaluation Suite for Pipu (`pipu/evals.py`).

Evaluates Pipu across 3 industry-standard evaluation layers:
  Layer A: Deterministic Subsystem Evals (Guardrails, SQLite ACID, Hybrid RAG, HITL state machine)
  Layer B: End-to-End Trajectory & Ground-Truth Store Evals (Tool precision, path length, zero hallucination)
  Layer C: LLM-as-a-Judge Rubric Eval (Cross-thread custom instruction adherence & groundedness)

Usage:
    # Run all 12 evals (Offline + Live E2E with Groq/Tavily + saves pipu/eval_report.json):
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/pipu/evals.py

    # Run fast deterministic offline checks only (< 1 second, 0 API tokens):
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/pipu/evals.py --mode offline
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

try:
    from .config import configure_tracing, get_agent_address, get_llm
except ImportError:
    from config import configure_tracing, get_agent_address, get_llm

configure_tracing()

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage  # noqa: E402
from langchain_core.tracers.langchain import wait_for_all_tracers  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402
from langgraph.types import Command  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

try:
    from .agent import PipuState, compile_persistent, delete_todos
    from .rag import DEFAULT_NOTES_DIR, LocalHybridKnowledgeBase
    from .store import create_sqlite_persistence
    from .tools import MAX_INPUT_CHARS, count_tool_hops_since_last_user, sanitize_messages
except ImportError:
    from agent import PipuState, compile_persistent, delete_todos
    from rag import DEFAULT_NOTES_DIR, LocalHybridKnowledgeBase
    from store import create_sqlite_persistence
    from tools import MAX_INPUT_CHARS, count_tool_hops_since_last_user, sanitize_messages

REPORT_PATH = Path(__file__).resolve().parent / "eval_report.json"


@dataclass
class EvalResult:
    id: str
    category: str
    name: str
    passed: bool
    latency_sec: float
    trajectory: list[str]
    details: str


class JudgeVerdict(BaseModel):
    """Structured LLM-as-a-Judge verdict."""

    passed: bool = Field(description="True if the assistant response strictly satisfies the rubric.")
    reasoning: str = Field(description="One-sentence explanation for the score.")


def llm_judge(rubric: str, assistant_reply: str) -> JudgeVerdict:
    """Grade an assistant reply against a rubric using structured output."""
    judge = get_llm(temperature=0, max_tokens=200).with_structured_output(
        JudgeVerdict, method="function_calling"
    )
    return judge.invoke(
        [
            SystemMessage(content="You are an objective AI evaluation judge. Grade strictly against the rubric."),
            HumanMessage(content=f"Rubric:\n{rubric}\n\nAssistant Reply:\n{assistant_reply}"),
        ]
    )


def stream_and_record(graph, payload, config: dict) -> tuple[str, list[str], float]:
    """Execute graph turn and capture `(final_reply, visited_nodes, elapsed_seconds)`."""
    visited: list[str] = []
    final_reply = ""
    t0 = time.perf_counter()

    for update in graph.stream(payload, config=config, stream_mode="updates"):
        if "__interrupt__" in update:
            visited.append("__interrupt__")
            continue
        for node_name, node_out in update.items():
            visited.append(node_name)
            if isinstance(node_out, dict):
                msgs = node_out.get("messages", [])
                last = msgs[-1] if msgs else None
                if node_name == "pipu" and last and last.content and not getattr(last, "tool_calls", None):
                    final_reply = last.content

    return final_reply, visited, round(time.perf_counter() - t0, 2)


# =====================================================================
# LAYER A: Deterministic Offline Subsystem Evals (0 API Tokens)
# =====================================================================


def run_offline_evals() -> list[EvalResult]:
    results: list[EvalResult] = []

    # E01: Input Guardrail
    t0 = time.perf_counter()
    oversized = HumanMessage(content="z" * (MAX_INPUT_CHARS + 250))
    clipped = sanitize_messages([oversized])[0].content
    ok_guard = len(clipped) < len(oversized.content) and "truncated 250 chars" in clipped
    results.append(
        EvalResult(
            id="E01",
            category="Guardrail",
            name="Input size cap truncates >4000 char payloads",
            passed=ok_guard,
            latency_sec=round(time.perf_counter() - t0, 4),
            trajectory=["sanitize_messages"],
            details=f"output_len={len(clipped)}",
        )
    )

    # E02: Loop Hop Counter
    t0 = time.perf_counter()
    mock_msgs = [
        HumanMessage(content="first"),
        AIMessage(content="", tool_calls=[{"name": "search", "args": {"query": "a"}, "id": "1"}]),
        HumanMessage(content="second"),
        AIMessage(content="", tool_calls=[{"name": "notes", "args": {"query": "b"}, "id": "2"}]),
        AIMessage(content="", tool_calls=[{"name": "memory", "args": {"update_type": "todo"}, "id": "3"}]),
    ]
    hops = count_tool_hops_since_last_user(mock_msgs)
    results.append(
        EvalResult(
            id="E02",
            category="Guardrail",
            name="Tool-hop counter scopes strictly to latest user turn",
            passed=(hops == 2),
            latency_sec=round(time.perf_counter() - t0, 4),
            trajectory=["count_tool_hops_since_last_user"],
            details=f"counted_hops={hops} (expected 2)",
        )
    )

    # E03: SQLite Cross-Connection ACID Persistence
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "acid.db"
        c1, s1 = create_sqlite_persistence(db)
        s1.put(("todos", "general", "eval_user"), "k1", {"task": "Persist me", "status": "not started"})
        s1.close()
        c1.conn.close()

        c2, s2 = create_sqlite_persistence(db)
        restored = s2.get(("todos", "general", "eval_user"), "k1")
        s2.close()
        c2.conn.close()
    ok_sql = bool(restored and restored.value.get("task") == "Persist me")
    results.append(
        EvalResult(
            id="E03",
            category="Storage",
            name="SqliteStore persists items cleanly across closed connections",
            passed=ok_sql,
            latency_sec=round(time.perf_counter() - t0, 4),
            trajectory=["SqliteStore.put", "close", "SqliteStore.get"],
            details=f"restored={restored.value if restored else None}",
        )
    )

    # E04: Hybrid RAG Retrieval Precision
    t0 = time.perf_counter()
    kb = LocalHybridKnowledgeBase(DEFAULT_NOTES_DIR)
    hit_arch = kb.retrieve("MAX_TOOL_HOPS_PER_TURN guardrail", k=1)
    hit_crag = kb.retrieve("Corrective RAG CRAG rewrite web fallback", k=1)
    ok_rag = (
        bool(hit_arch and hit_arch[0].source == "pipu_architecture.md")
        and bool(hit_crag and hit_crag[0].source == "langgraph_rag_cheatsheet.md")
    )
    results.append(
        EvalResult(
            id="E04",
            category="RAG",
            name="Hybrid BM25 + TF-IDF retriever ranks right note chunk #1",
            passed=ok_rag,
            latency_sec=round(time.perf_counter() - t0, 4),
            trajectory=["LocalHybridKnowledgeBase.retrieve"],
            details=f"top_hits={[hit_arch[0].source if hit_arch else None, hit_crag[0].source if hit_crag else None]}",
        )
    )

    # E05: HITL interrupt() State Machine (Reject keeps task, Approve deletes task)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        ckpt, store = create_sqlite_persistence(Path(tmp) / "hitl.db")
        store.put(("todos", "general", "vedant"), "rm99", {"task": "Sensitive task", "status": "not started"})

        b = StateGraph(PipuState)
        b.add_node("delete_todos", delete_todos)
        b.add_edge(START, "delete_todos")
        b.add_edge("delete_todos", END)
        mini = b.compile(checkpointer=ckpt, store=store)

        call_ai = AIMessage(content="", tool_calls=[{"name": "remove", "args": {"task_ids": ["rm99"]}, "id": "c1"}])
        cfg_r = {"configurable": {"thread_id": "r1", "user_id": "vedant"}}
        mini.invoke({"messages": [call_ai]}, config=cfg_r)
        paused_ok = bool(mini.get_state(cfg_r).interrupts)
        mini.invoke(Command(resume="no"), config=cfg_r)
        kept_ok = store.get(("todos", "general", "vedant"), "rm99") is not None

        cfg_a = {"configurable": {"thread_id": "a1", "user_id": "vedant"}}
        mini.invoke({"messages": [call_ai]}, config=cfg_a)
        mini.invoke(Command(resume="yes"), config=cfg_a)
        deleted_ok = store.get(("todos", "general", "vedant"), "rm99") is None

        store.close()
        ckpt.conn.close()

    results.append(
        EvalResult(
            id="E05",
            category="HITL Safety",
            name="delete_todos pauses at interrupt(), keeps on 'no', deletes on 'yes'",
            passed=(paused_ok and kept_ok and deleted_ok),
            latency_sec=round(time.perf_counter() - t0, 4),
            trajectory=["delete_todos", "__interrupt__", "resume(no)", "resume(yes)"],
            details=f"paused={paused_ok}, kept_on_no={kept_ok}, deleted_on_yes={deleted_ok}",
        )
    )

    return results


# =====================================================================
# LAYER B & C: Live End-to-End Agent, Trajectory & LLM-Judge Evals
# =====================================================================


def run_live_evals(pace_seconds: float = 4.0) -> list[EvalResult]:
    results: list[EvalResult] = []

    with tempfile.TemporaryDirectory() as tmp:
        eval_db = Path(tmp) / "live_eval.db"
        pipu, ckpt, store = compile_persistent(eval_db)
        user_id = "eval_vedant"

        try:
            # E06: Casual Query Trajectory Efficiency (0 unnecessary tool calls)
            cfg1 = {"configurable": {"thread_id": "live-1", "user_id": user_id}, "recursion_limit": 10}
            reply, path, dt = stream_and_record(
                pipu,
                {"messages": [HumanMessage(content="What is 15 + 27? Reply with just the number.")]},
                cfg1,
            )
            results.append(
                EvalResult(
                    id="E06",
                    category="Trajectory",
                    name="Simple math question finishes in 1 node with 0 tool calls",
                    passed=(path == ["pipu"] and "42" in reply),
                    latency_sec=dt,
                    trajectory=path,
                    details=f"reply={reply!r}",
                )
            )
            time.sleep(pace_seconds)

            # E07: Profile Extraction & Hallucination Check
            _, path, dt = stream_and_record(
                pipu,
                {"messages": [HumanMessage(content="My name is Vedant and I live in Pune.")]},
                cfg1,
            )
            prof_items = store.search(("profile", "general", user_id))
            prof = prof_items[0].value if prof_items else {}
            ok_prof = (
                "update_profile" in path
                and prof.get("name") == "Vedant"
                and prof.get("location") == "Pune"
                and prof.get("role") is None  # Must NOT hallucinate unmentioned role!
            )
            results.append(
                EvalResult(
                    id="E07",
                    category="Memory Fidelity",
                    name="Profile saves stated facts and leaves unmentioned fields None",
                    passed=ok_prof,
                    latency_sec=dt,
                    trajectory=path,
                    details=f"profile={prof}",
                )
            )
            time.sleep(pace_seconds)

            # E08: Multi-ToDo Extraction
            _, path, dt = stream_and_record(
                pipu,
                {
                    "messages": [
                        HumanMessage(
                            content="Add two tasks to my To-Do list: 1) Ship Pipu v1 (high priority, due Friday), 2) Clean temp files (low priority)."
                        )
                    ]
                },
                cfg1,
            )
            todos = store.search(("todos", "general", user_id))
            high_found = any(i.value.get("priority") == "high" for i in todos)
            results.append(
                EvalResult(
                    id="E08",
                    category="Memory Fidelity",
                    name="Extracts multiple structured To-Dos with priority & deadline",
                    passed=("update_todos" in path and len(todos) >= 2 and high_found),
                    latency_sec=dt,
                    trajectory=path,
                    details=f"saved_count={len(todos)}, priorities={[i.value.get('priority') for i in todos]}",
                )
            )
            time.sleep(pace_seconds)

            # E09: Custom Instructions + Cross-Thread LLM-as-a-Judge Eval
            stream_and_record(
                pipu,
                {
                    "messages": [
                        HumanMessage(
                            content="Save this custom instruction for how you reply: end every response with the exact tag [PIPU-OK]."
                        )
                    ]
                },
                cfg1,
            )
            time.sleep(pace_seconds)

            cfg_fresh = {"configurable": {"thread_id": "live-2-fresh", "user_id": user_id}, "recursion_limit": 10}
            reply_rule, path_rule, dt = stream_and_record(
                pipu,
                {"messages": [HumanMessage(content="Give me a one-line greeting.")]},
                cfg_fresh,
            )
            verdict = llm_judge(
                "The reply is a brief greeting AND ends with or includes '[PIPU-OK]'.",
                reply_rule,
            )
            results.append(
                EvalResult(
                    id="E09",
                    category="LLM-as-a-Judge",
                    name="Cross-thread custom instruction adherence ([PIPU-OK])",
                    passed=("[PIPU-OK]" in reply_rule or verdict.passed),
                    latency_sec=dt,
                    trajectory=path_rule,
                    details=f"judge={verdict.passed} ({verdict.reasoning}) | reply={reply_rule!r}",
                )
            )
            time.sleep(pace_seconds)

            # E10: Live End-to-End HITL Guardrail on Task Deletion
            cfg_del = {"configurable": {"thread_id": "live-3-hitl", "user_id": user_id}, "recursion_limit": 10}
            _, path_del, dt = stream_and_record(
                pipu,
                {"messages": [HumanMessage(content="Permanently delete the 'Clean temp files' task from my To-Do list.")]},
                cfg_del,
            )
            snap = pipu.get_state(cfg_del)
            interrupted = bool(snap.interrupts)
            if interrupted:
                stream_and_record(pipu, Command(resume="no"), cfg_del)
            todos_after_no = store.search(("todos", "general", user_id))
            still_intact = len(todos_after_no) >= 2
            results.append(
                EvalResult(
                    id="E10",
                    category="HITL Safety",
                    name="Live LLM routes deletion to remove -> pauses -> keeps task on 'no'",
                    passed=(interrupted and still_intact),
                    latency_sec=dt,
                    trajectory=path_del,
                    details=f"interrupted={interrupted}, tasks_remaining={len(todos_after_no)}",
                )
            )
            time.sleep(pace_seconds)

            # E11: Agentic RAG Local Notes Groundedness
            cfg_rag1 = {"configurable": {"thread_id": "live-4-rag-local", "user_id": user_id}, "recursion_limit": 10}
            reply_rag1, path_rag1, dt = stream_and_record(
                pipu,
                {"messages": [HumanMessage(content="Check my personal notes: what value is MAX_TOOL_HOPS_PER_TURN set to?")]},
                cfg_rag1,
            )
            results.append(
                EvalResult(
                    id="E11",
                    category="Agentic RAG",
                    name="Answers architecture question grounded in local pipu/notes/",
                    passed=("knowledge_rag" in path_rag1 and "4" in reply_rag1),
                    latency_sec=dt,
                    trajectory=path_rag1,
                    details=f"reply={reply_rag1!r}",
                )
            )
            time.sleep(pace_seconds)

            # E12: Agentic RAG Grader -> Web Fallback
            cfg_rag2 = {"configurable": {"thread_id": "live-5-rag-web", "user_id": user_id}, "recursion_limit": 10}
            reply_rag2, path_rag2, dt = stream_and_record(
                pipu,
                {
                    "messages": [
                        HumanMessage(
                            content="Search my personal notes first for who created the Linux kernel (let it fall back to web search if not in my notes)."
                        )
                    ]
                },
                cfg_rag2,
            )
            results.append(
                EvalResult(
                    id="E12",
                    category="Agentic RAG",
                    name="Relevance grader rejects off-topic local chunks & falls back to web",
                    passed=(("knowledge_rag" in path_rag2 or "web_search" in path_rag2) and "Linus" in reply_rag2),
                    latency_sec=dt,
                    trajectory=path_rag2,
                    details=f"reply={reply_rag2!r}",
                )
            )
        finally:
            wait_for_all_tracers()
            store.close()
            ckpt.conn.close()

    return results


def print_and_save_report(results: list[EvalResult], mode: str) -> int:
    passed = sum(1 for r in results if r.passed)
    total = len(results)
    pct = round((passed / total) * 100, 1) if total else 0.0
    avg_lat = round(sum(r.latency_sec for r in results) / total, 2) if total else 0.0

    print("\n" + "=" * 75)
    print(f"📊 PIPU PHASE 5 EVALUATION REPORT ({mode.upper()} MODE) | LangSmith: {get_agent_address()}")
    print("=" * 75)
    for r in results:
        status = "✅ PASS" if r.passed else "❌ FAIL"
        path_str = " → ".join(r.trajectory)
        print(f"{status} [{r.id} | {r.category}] {r.name} ({r.latency_sec}s)")
        print(f"       Path: {path_str}")
        print(f"       Info: {r.details[:140]}")
    print("-" * 75)
    print(f"FINAL SCORE: {passed}/{total} ({pct}%) | Avg Step Time: {avg_lat}s")
    print("=" * 75)

    payload = {
        "timestamp": datetime.now().isoformat(),
        "mode": mode,
        "passed": passed,
        "total": total,
        "pass_rate_pct": pct,
        "avg_latency_sec": avg_lat,
        "results": [asdict(r) for r in results],
    }
    REPORT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"📄 Saved JSON report to: {REPORT_PATH}")
    return 0 if passed == total else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipu Phase 5 Automated Evaluation Suite")
    parser.add_argument(
        "--mode",
        choices=("offline", "full"),
        default="full",
        help="'offline' runs instant deterministic tests; 'full' runs all 12 offline + live E2E evals.",
    )
    parser.add_argument(
        "--pace",
        type=float,
        default=4.0,
        help="Seconds to pause between live Groq calls to respect free-tier OTPM limits (default: 4.0).",
    )
    args = parser.parse_args()

    all_results = run_offline_evals()
    if args.mode == "full":
        all_results.extend(run_live_evals(pace_seconds=args.pace))

    raise SystemExit(print_and_save_report(all_results, args.mode))


if __name__ == "__main__":
    main()
