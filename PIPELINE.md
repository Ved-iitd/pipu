# Pipu — Production Task Maestro Pipeline & Build Roadmap

**Pipu** is a personalized AI Task Maestro built with **LangGraph**, powered by **Qwen (`qwen/qwen3.8-27b` via Groq)**, persistent **SQLite memory**, **Agentic RAG** (personal notes/docs), **Human-in-the-Loop (HITL)** safety, and **automated Evals**.

---

## 1. End-to-End Request Pipeline

```text
User Input (CLI / LangGraph Studio / API)
   │
   ▼
[1. Input Guardrail & Context Loader]
   ├── Load short-term thread history (SqliteSaver via thread_id)
   ├── Load long-term memory (BaseStore / SQLite):
   │     • Profile (role, stack, location, preferences)
   │     • Active ToDos (task, priority, deadline, status)
   │     • Custom Instructions (how Pipu should behave/format)
   └── Basic input sanity / prompt-size check
   │
   ▼
[2. Pipu Core Reasoner Node] ──(Intent & Tool Routing)──┐
   │                                                    │
   ├──► Normal Reply ───────────────────────────────────┼──► [END]
   │                                                    │
   ├──► Memory Updates (Profile / ToDo / Instructions) ─┤
   │      • Add / update / complete tasks               │
   │      • HITL interrupt() before deleting tasks!     │
   │                                                    │
   ├──► Knowledge / Search Tools                        │
   │      • Local Notes RAG (ChromaDB / hybrid search)  │
   │      • Web Search fallback (Tavily)                │
   │                                                    │
   └────────────────── (Loop back to Reasoner) ─────────┘
```

---

## 2. Architecture & Folder Structure (`pipu/`)

```text
pipu/
├── PIPELINE.md            # This architecture & milestone plan
├── langgraph.json         # Connects Pipu to LangGraph / LangSmith Studio
├── config.py              # Env loading, Qwen/Groq model setup, model routing
├── schemas.py             # Pydantic models: Profile, ToDoItem, UpdateMemory, etc.
├── prompts.py             # Pipu's system, extraction, and reflection prompts
├── store.py               # Persistent SQLite Checkpointer + BaseStore setup
├── tools.py               # Search (Tavily), Local Notes RAG, safe utilities
├── evals.py               # Automated evaluation suite (golden test cases)
├── agent.py               # Main StateGraph assembly (exports `graph` for Studio)
└── cli.py                 # Interactive terminal runner for daily use
```

---

## 3. Data & Memory Design (3 Memory Layers)

1. **Short-Term Conversation Memory (`SqliteSaver` / `MemorySaver`)**
   - Stores turn-by-turn messages per `thread_id`.
   - Survives script restarts when backed by SQLite (`pipu_memory.db`).

2. **Long-Term Structured Memory (`BaseStore`)**
   - Namespaced by `user_id` so Pipu remembers across all sessions:
     - `("profile", user_id)` → `Profile` (name, role, projects, preferences)
     - `("todos", user_id)` → `ToDoItem` list (title, priority, due date, status: `not started | in progress | done`)
     - `("instructions", user_id)` → Custom user rules (e.g., *"Always keep replies concise"*)

3. **Unstructured Knowledge Memory (RAG — Phase 3)**
   - Local vector store for your PDFs, markdown notes, or study docs so Pipu can answer questions grounded in your files before falling back to Tavily web search.

---

## 4. Build Milestones (Step-by-Step)

### Phase 1 — Core Pipu Skeleton + Long-Term Memory (MVP)
- **Goal**: Working LangGraph agent with `Profile`, `ToDoItem`, and `Instructions` stored in `BaseStore`.
- **Deliverables**: `config.py`, `schemas.py`, `prompts.py`, `agent.py`, `langgraph.json`.
- **Verify**: Run in LangGraph Studio (`langgraph dev`) and verify memories persist across different `thread_id` runs.

### Phase 2 — Persistent SQLite Storage + CLI Runner
- **Goal**: Replace in-memory volatility with real SQLite persistence so nothing is lost when closing the terminal.
- **Deliverables**: `store.py`, `cli.py`.
- **Verify**: Add a task in Session 1, close Python, start Session 2, and confirm Pipu recalls the task.

### Phase 3 — Real Tools, Guardrails & Human-in-the-Loop (HITL)
- **Goal**: Give Pipu external capabilities with production safety.
- **Deliverables**: `tools.py` (Tavily search + safe task deletion).
- **Features**:
  - `interrupt()` confirmation before bulk-deleting or clearing tasks.
  - Tool error catching (returns clean feedback to Qwen instead of crashing).
  - Step/recursion limit guardrail (`recursion_limit`).

### Phase 4 — Agentic RAG Integration (Personal Knowledge Base)
- **Goal**: Let Pipu read your local documents/notes, grade retrieved chunks for relevance, and fall back to Tavily web search if local docs don't cover the answer.

### Phase 5 — Automated Evals & Observability
- **Goal**: Prove reliability with code, not guesswork.
- **Deliverables**: `evals.py`.
- **Tests**:
  1. Task extraction accuracy (does *"Submit report by Friday"* create a `ToDoItem`?)
  2. Profile update silently without breaking tone
  3. Custom instruction adherence
  4. Tool-calling accuracy & hallucination check
