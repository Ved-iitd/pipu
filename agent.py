"""Core LangGraph agent for Pipu (Phases 1–3: Memory, SQLite Sync, Tools, Guardrails & HITL)."""

import uuid
from datetime import datetime
from typing import Literal

try:
    from .config import PipuConfig, configure_tracing, get_llm
    from .prompts import (
        INSTRUCTIONS_EXTRACTION_PROMPT,
        PIPU_SYSTEM_PROMPT,
        PROFILE_EXTRACTION_PROMPT,
        TODO_EXTRACTION_PROMPT,
    )
    from .rag import run_agentic_rag
    from .schemas import PipuFallbackDecision, Profile, ToDoBatch, memory, notes, remove, search
    from .store import get_shared_sqlite_store, is_studio_store, sync_studio_and_sqlite
    from .tools import (
        MAX_TOOL_HOPS_PER_TURN,
        count_tool_hops_since_last_user,
        is_approved,
        run_safe_web_search,
        sanitize_messages,
    )
except ImportError:
    from config import PipuConfig, configure_tracing, get_llm
    from prompts import (
        INSTRUCTIONS_EXTRACTION_PROMPT,
        PIPU_SYSTEM_PROMPT,
        PROFILE_EXTRACTION_PROMPT,
        TODO_EXTRACTION_PROMPT,
    )
    from rag import run_agentic_rag
    from schemas import PipuFallbackDecision, Profile, ToDoBatch, memory, notes, remove, search
    from store import get_shared_sqlite_store, is_studio_store, sync_studio_and_sqlite
    from tools import (
        MAX_TOOL_HOPS_PER_TURN,
        count_tool_hops_since_last_user,
        is_approved,
        run_safe_web_search,
        sanitize_messages,
    )

configure_tracing()

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage  # noqa: E402
from langchain_core.runnables import RunnableConfig  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402
from langgraph.store.base import BaseStore  # noqa: E402
from langgraph.types import interrupt  # noqa: E402


def _require_store(store: BaseStore | None) -> BaseStore:
    if store is None:
        raise RuntimeError(
            "Pipu requires a LangGraph BaseStore. "
            "Run via `langgraph dev` (Studio) or compile with `store=InMemoryStore()`."
        )
    return store


def _format_history_for_extraction(messages: list) -> list:
    """Return clean Human/AI text turns (excluding pending tool calls) for structured extraction."""
    cleaned = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            cleaned.append(msg)
        elif isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
            cleaned.append(AIMessage(content=msg.content))
    return cleaned


class PipuState(MessagesState):
    """Graph state keeping chat messages plus a live memory_snapshot for Studio UI."""

    memory_snapshot: dict


def _put_memory(store: BaseStore, namespace: tuple[str, ...], key: str, value: dict) -> None:
    """Write memory to the active store, and mirror to pipu_memory.db when running in Studio."""
    store.put(namespace, key, value)
    if is_studio_store(store):
        get_shared_sqlite_store().put(namespace, key, value)


def _delete_memory(store: BaseStore, namespace: tuple[str, ...], key: str) -> None:
    """Delete memory from the active store, and mirror deletion to pipu_memory.db when in Studio."""
    store.delete(namespace, key)
    if is_studio_store(store):
        get_shared_sqlite_store().delete(namespace, key)


def pipu_node(state: PipuState, config: RunnableConfig, store: BaseStore):
    """Load user memories, enforce guardrails, and decide whether to reply or call a tool."""
    store = _require_store(store)
    cfg = PipuConfig.from_runnable_config(config)

    profile_ns = ("profile", cfg.category, cfg.user_id)
    todos_ns = ("todos", cfg.category, cfg.user_id)
    instr_ns = ("instructions", cfg.category, cfg.user_id)

    # Keep LangGraph Studio's local server store synced with pipu_memory.db
    if is_studio_store(store):
        sync_studio_and_sqlite(store, [profile_ns, todos_ns, instr_ns])

    # 1. Load Profile
    profile_items = store.search(profile_ns)
    user_profile = profile_items[0].value if profile_items else "No profile saved yet."

    # 2. Load ToDos
    todo_items = store.search(todos_ns)
    if todo_items:
        todo_list = "\n".join(
            f"- [id: {item.key}] {item.value}" for item in todo_items
        )
    else:
        todo_list = "No tasks saved yet."

    # 3. Load Custom Instructions
    instr_item = store.get(instr_ns, "user_instructions")
    instructions = instr_item.value.get("rules", "") if instr_item else "None specified yet."

    snapshot = {
        "user_id": cfg.user_id,
        "profile": profile_items[0].value if profile_items else None,
        "todos": [{"id": item.key, **item.value} for item in todo_items],
        "instructions": instructions if instr_item else None,
    }

    system_msg = PIPU_SYSTEM_PROMPT.format(
        pipu_role=cfg.pipu_role,
        current_time=datetime.now().strftime("%Y-%m-%d %H:%M"),
        user_profile=user_profile,
        todo_list=todo_list,
        instructions=instructions,
    )

    # Guardrail 1: Sanitize / cap user message size
    clean_history = sanitize_messages(state["messages"])
    messages = [SystemMessage(content=system_msg)] + clean_history

    # Guardrail 2: Cap tool hops per turn so Pipu can never enter an infinite tool loop
    if count_tool_hops_since_last_user(clean_history) >= MAX_TOOL_HOPS_PER_TURN:
        final_msg = get_llm(temperature=0).invoke(
            messages
            + [SystemMessage(content="Step budget reached for this turn: reply directly to the user now.")]
        )
        return {"messages": [final_msg], "memory_snapshot": snapshot}

    allowed_tools = [memory, remove, notes, search]
    response = None
    for attempt in range(3):
        temp = 0 if attempt == 0 else 0.2
        bound_llm = get_llm(temperature=temp).bind_tools(allowed_tools)
        try:
            response = bound_llm.invoke(messages)
            break
        except Exception as exc:
            if "tool call validation failed" not in str(exc):
                raise
            if attempt == 2:
                response = get_llm(temperature=0).invoke(messages)
                break
            messages = [
                SystemMessage(
                    content=system_msg
                    + "\n\nCRITICAL: Valid tools are ONLY `memory`, `remove`, `notes`, or `search`. Never invent other tool names."
                )
            ] + clean_history

    # Process one tool call per step so no tool_call_id is orphaned
    if getattr(response, "tool_calls", None) and len(response.tool_calls) > 1:
        response = AIMessage(
            content=response.content,
            tool_calls=response.tool_calls[:1],
            id=response.id,
        )

    return {"messages": [response], "memory_snapshot": snapshot}


def _invoke_structured(schema, messages: list):
    """Invoke LLM with function-calling structured output and retry on transient Groq validation errors."""
    for attempt in range(2):
        temp = 0 if attempt == 0 else 0.2
        structured = get_llm(temperature=temp).with_structured_output(
            schema, method="function_calling"
        )
        try:
            return structured.invoke(messages)
        except Exception as exc:
            if attempt == 1 or "400" not in str(exc):
                raise


def update_profile(state: PipuState, config: RunnableConfig, store: BaseStore):
    """Extract and merge user profile information into BaseStore."""
    store = _require_store(store)
    cfg = PipuConfig.from_runnable_config(config)
    namespace = ("profile", cfg.category, cfg.user_id)

    existing_items = store.search(namespace)
    existing_profile = existing_items[0].value if existing_items else {}
    doc_key = existing_items[0].key if existing_items else "user_profile"

    history = _format_history_for_extraction(state["messages"][:-1])
    prompt = PROFILE_EXTRACTION_PROMPT.format(existing_profile=existing_profile)
    tool_call_id = state["messages"][-1].tool_calls[0]["id"]

    try:
        updated_profile = _invoke_structured(Profile, [SystemMessage(content=prompt)] + history)
        payload = updated_profile.model_dump(mode="json")
        _put_memory(store, namespace, doc_key, payload)
        msg = f"Profile updated: {payload}"
    except Exception as exc:
        msg = f"Could not update profile due to extraction error: {exc}"

    return {"messages": [ToolMessage(content=msg, tool_call_id=tool_call_id)]}


def update_todos(state: PipuState, config: RunnableConfig, store: BaseStore):
    """Extract and apply To-Do additions or updates in BaseStore."""
    store = _require_store(store)
    cfg = PipuConfig.from_runnable_config(config)
    namespace = ("todos", cfg.category, cfg.user_id)

    existing_items = store.search(namespace)
    if existing_items:
        existing_todos = "\n".join(
            f"- task_id='{item.key}': {item.value}" for item in existing_items
        )
    else:
        existing_todos = "None"

    history = _format_history_for_extraction(state["messages"][:-1])
    prompt = TODO_EXTRACTION_PROMPT.format(
        current_time=datetime.now().strftime("%Y-%m-%d %H:%M"),
        existing_todos=existing_todos,
    )
    tool_call_id = state["messages"][-1].tool_calls[0]["id"]

    try:
        batch = _invoke_structured(ToDoBatch, [SystemMessage(content=prompt)] + history)
        applied = []
        for action in batch.actions:
            key = action.task_id if (action.action == "update" and action.task_id) else str(uuid.uuid4())[:8]
            payload = action.item.model_dump(mode="json")
            _put_memory(store, namespace, key, payload)
            applied.append(f"{action.action.upper()} [{key}]: {payload['task']} ({payload['status']})")
        msg = "\n".join(applied) if applied else "No To-Do changes needed."
    except Exception as exc:
        msg = f"Could not update To-Do list due to extraction error: {exc}"

    return {"messages": [ToolMessage(content=msg, tool_call_id=tool_call_id)]}


def update_instructions(state: PipuState, config: RunnableConfig, store: BaseStore):
    """Update custom behavioral rules for Pipu in BaseStore."""
    store = _require_store(store)
    cfg = PipuConfig.from_runnable_config(config)
    namespace = ("instructions", cfg.category, cfg.user_id)

    existing_item = store.get(namespace, "user_instructions")
    current_rules = existing_item.value.get("rules", "") if existing_item else "None"

    history = _format_history_for_extraction(state["messages"][:-1])
    prompt = INSTRUCTIONS_EXTRACTION_PROMPT.format(current_instructions=current_rules)

    llm = get_llm(temperature=0)
    result = llm.invoke(
        [SystemMessage(content=prompt)]
        + history
        + [HumanMessage(content="Update Pipu's custom instructions based on our conversation.")]
    )

    _put_memory(store, namespace, "user_instructions", {"rules": result.content})

    tool_call_id = state["messages"][-1].tool_calls[0]["id"]
    return {
        "messages": [
            ToolMessage(
                content=f"Instructions updated:\n{result.content}",
                tool_call_id=tool_call_id,
            )
        ]
    }


def delete_todos(state: PipuState, config: RunnableConfig, store: BaseStore):
    """Human-in-the-Loop guarded deletion: pauses via interrupt() for user confirmation."""
    store = _require_store(store)
    cfg = PipuConfig.from_runnable_config(config)
    namespace = ("todos", cfg.category, cfg.user_id)

    tool_call = state["messages"][-1].tool_calls[0]
    tool_call_id = tool_call["id"]
    requested_ids: list[str] = tool_call["args"].get("task_ids") or []
    reason: str = tool_call["args"].get("reason", "User requested deletion")

    targets = []
    for tid in requested_ids:
        item = store.get(namespace, tid)
        if item is not None:
            targets.append({"id": tid, "task": item.value.get("task", tid)})

    if not targets:
        return {
            "messages": [
                ToolMessage(
                    content=f"No matching tasks found for IDs {requested_ids}. Nothing deleted.",
                    tool_call_id=tool_call_id,
                )
            ]
        }

    # Pause graph execution and ask the human before permanently deleting!
    decision = interrupt(
        {
            "action": "delete_todos",
            "reason": reason,
            "tasks": targets,
            "prompt": f"Approve permanently deleting {len(targets)} task(s)? Reply 'yes' or 'no'.",
        }
    )

    if is_approved(decision):
        for t in targets:
            _delete_memory(store, namespace, t["id"])
        deleted_titles = ", ".join(f"[{t['id']}] {t['task']}" for t in targets)
        msg = f"Approved by user. Permanently deleted: {deleted_titles}"
    else:
        kept_titles = ", ".join(f"[{t['id']}] {t['task']}" for t in targets)
        msg = f"Deletion cancelled by user. Kept tasks intact: {kept_titles}"

    return {"messages": [ToolMessage(content=msg, tool_call_id=tool_call_id)]}


def web_search(state: PipuState):
    """Execute safe Tavily web search and return grounded snippets."""
    tool_call = state["messages"][-1].tool_calls[0]
    query = tool_call["args"].get("query", "")
    results = run_safe_web_search(query)
    return {
        "messages": [
            ToolMessage(
                content=f"Web search results for '{query}':\n{results}",
                tool_call_id=tool_call["id"],
            )
        ]
    }


def knowledge_rag(state: PipuState):
    """Execute Corrective RAG: Hybrid local notes search -> Relevance Grader -> Web fallback."""
    tool_call = state["messages"][-1].tool_calls[0]
    query = tool_call["args"].get("query", "")
    rag_context = run_agentic_rag(query)
    return {
        "messages": [
            ToolMessage(
                content=f"Agentic RAG results for '{query}':\n{rag_context}",
                tool_call_id=tool_call["id"],
            )
        ]
    }


def route_pipu_action(
    state: PipuState,
) -> Literal[
    END,
    "update_profile",
    "update_todos",
    "update_instructions",
    "delete_todos",
    "knowledge_rag",
    "web_search",
]:
    """Route from `pipu` to memory, HITL deletion, Agentic RAG, or web search."""
    last_message = state["messages"][-1]
    tool_calls = getattr(last_message, "tool_calls", None) or []

    if not tool_calls:
        return END

    call = tool_calls[0]
    name = call["name"]
    args = call.get("args") or {}

    if name == "remove":
        return "delete_todos"
    if name == "notes":
        return "knowledge_rag"
    if name == "search":
        return "web_search"
    if name == "memory":
        update_type = args.get("update_type")
        if update_type == "profile":
            return "update_profile"
        if update_type == "todo":
            return "update_todos"
        if update_type == "instructions":
            return "update_instructions"
        raise ValueError(f"Unknown memory update_type: {update_type}")

    raise ValueError(f"Unknown tool name: {name}")


def build_graph() -> StateGraph:
    """Construct Pipu's StateGraph."""
    builder = StateGraph(
        PipuState,
        context_schema=PipuConfig,
        input_schema=MessagesState,
    )

    builder.add_node("pipu", pipu_node)
    builder.add_node("update_profile", update_profile)
    builder.add_node("update_todos", update_todos)
    builder.add_node("update_instructions", update_instructions)
    builder.add_node("delete_todos", delete_todos)
    builder.add_node("knowledge_rag", knowledge_rag)
    builder.add_node("web_search", web_search)

    builder.add_edge(START, "pipu")
    builder.add_conditional_edges("pipu", route_pipu_action)
    builder.add_edge("update_profile", "pipu")
    builder.add_edge("update_todos", "pipu")
    builder.add_edge("update_instructions", "pipu")
    builder.add_edge("delete_todos", "pipu")
    builder.add_edge("knowledge_rag", "pipu")
    builder.add_edge("web_search", "pipu")

    return builder


# Exported for LangGraph / LangSmith Studio (Studio injects checkpointer & store automatically)
graph = build_graph().compile(name="pipu")


def compile_local(checkpointer=None, store=None):
    """Compile Pipu with explicit local checkpointer and store for Python scripts."""
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.store.memory import InMemoryStore

    return build_graph().compile(
        checkpointer=checkpointer or MemorySaver(),
        store=store or InMemoryStore(),
        name="pipu",
    )


def compile_persistent(db_path=None):
    """Compile Pipu backed by persistent SQLite storage (`pipu_memory.db`).

    Returns `(compiled_graph, checkpointer, store)`.
    """
    try:
        from .store import DEFAULT_DB_PATH, create_sqlite_persistence
    except ImportError:
        from store import DEFAULT_DB_PATH, create_sqlite_persistence

    checkpointer, store = create_sqlite_persistence(db_path or DEFAULT_DB_PATH)
    compiled = build_graph().compile(
        checkpointer=checkpointer,
        store=store,
        name="pipu",
    )
    return compiled, checkpointer, store
