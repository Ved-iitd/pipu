# Pipu — Production AI Task Maestro

**Pipu** is a production-engineered personal AI Task Maestro built with **LangGraph**, powered by **Qwen (`qwen/qwen3.8-27b` via Groq)**, persistent **SQLite** memory, **Agentic RAG**, **Human-in-the-Loop (`interrupt`)** safety, **LangSmith Agent Tracing**, and an **Automated Evals Suite**.

---

## 🏗️ Complete Graph Architecture

```text
User Input (CLI / LangGraph Studio)
   │
   ▼
[ pipu ] (Loads SQLite Profile + ToDos + Custom Rules + Enforces Input & Loop Guardrails)
   │
   ├──► Direct Reply ───────────────────────────────────────────────────► [ END ]
   ├──► `memory(profile | todo | instructions)` ──► [ update_* ] ───────┐
   ├──► `remove(task_ids, reason)` ───────────────► [ delete_todos ] ⏸️ ┤ (Human-in-the-Loop)
   ├──► `notes(query)` ───────────────────────────► [ knowledge_rag ] ──┤ (Hybrid RAG + Grader + Web Fallback)
   └──► `search(query)` ──────────────────────────► [ web_search ] ─────┘ (Tavily)
                                                            │
                                                            ▼
                                                  Loops back to [ pipu ]
```

---

## 🚀 Quick Commands (Run From Any Folder)

### 1. Daily Interactive CLI (Persistent SQLite)
```bash
/Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/pipu/cli.py
```
*Inside CLI:* `/tasks`, `/profile`, `/rules`, `/notes`, `/note Title :: Text`, `/stream`, `/new`, `/quit`.

### 2. Visual LangGraph / LangSmith Studio Server
```bash
/Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/langgraph dev --config /Users/vedantbardale1000/langchain-academy/pipu/langgraph.json --port 2024
```
*Open:* `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024` (synced two-way with `pipu_memory.db`!).

### 3. Automated Evaluation Suite (Phase 5)
```bash
# Instant deterministic subsystem evals (< 1s, 0 API tokens):
/Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/pipu/evals.py --mode offline

# Full 12-test suite (Offline + Live Trajectory, Memory, HITL, RAG & LLM-as-a-Judge):
/Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/pipu/evals.py --mode full
```

---

## 📁 Project Files

| File | Purpose |
| :--- | :--- |
| `config.py` | Loads `.env`, configures LangSmith Agent Addressing (`pipu` / `local`), and provides `get_llm()`. |
| `schemas.py` | Pydantic models for `Profile`, `ToDoItem`, `ToDoBatch`, and tools (`memory`, `remove`, `notes`, `search`). |
| `prompts.py` | System prompt and zero-hallucination structured extraction prompts. |
| `store.py` | Thread-safe WAL `SqliteStore(BaseStore)` + `SqliteSaver` + Studio two-way sync. |
| `tools.py` | Input size cap (`4,000` chars), loop hop cap (`4` hops/turn), HITL parser, and safe Tavily search. |
| `rag.py` | Corrective RAG: SQLite FTS5 BM25 + NumPy TF-IDF RRF retriever, Qwen chunk grader, and web fallback. |
| `agent.py` | Main `StateGraph` assembly exporting `graph` (Studio), `compile_local()`, and `compile_persistent()`. |
| `cli.py` | Interactive terminal chat + `--once` single-shot runner with HITL approval prompts. |
| `evals.py` | 12-case automated evaluation runner outputting console scorecard + `eval_report.json`. |
