"""External tools and production guardrails for Pipu (Phase 3)."""

from __future__ import annotations

import json
import os
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

MAX_INPUT_CHARS = 4000
MAX_SEARCH_CHARS = 2200
MAX_TOOL_HOPS_PER_TURN = 4


def sanitize_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Input guardrail: cap overly large user inputs so context/rate limits never blow up."""
    sanitized: list[BaseMessage] = []
    for msg in messages:
        if isinstance(msg, HumanMessage) and isinstance(msg.content, str):
            text = msg.content.strip()
            if len(text) > MAX_INPUT_CHARS:
                text = (
                    text[:MAX_INPUT_CHARS]
                    + f"\n...[truncated {len(msg.content) - MAX_INPUT_CHARS} chars by input guardrail]"
                )
                sanitized.append(HumanMessage(content=text, id=msg.id))
                continue
        sanitized.append(msg)
    return sanitized


def count_tool_hops_since_last_user(messages: list[BaseMessage]) -> int:
    """Count how many tool-calling AI steps occurred since the latest HumanMessage."""
    hops = 0
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            break
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            hops += 1
    return hops


def is_approved(decision: Any) -> bool:
    """Normalize Human-in-the-Loop resume payload from CLI or LangGraph Studio."""
    if isinstance(decision, bool):
        return decision
    if isinstance(decision, dict):
        val = decision.get("approved") or decision.get("action") or decision.get("decision")
        return is_approved(val)
    if isinstance(decision, str):
        return decision.strip().lower() in ("yes", "y", "true", "approve", "approved", "ok", "confirm")
    return False


def run_safe_web_search(query: str, max_results: int = 3) -> str:
    """Execute Tavily web search with self-healing error handling and output size cap."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return "Search error: query was empty. Please provide a specific search query."

    if not os.environ.get("TAVILY_API_KEY"):
        return "Search unavailable: TAVILY_API_KEY is not set in .env."

    try:
        from langchain_tavily import TavilySearch

        search_tool = TavilySearch(max_results=max_results, search_depth="basic")
        raw = search_tool.invoke({"query": cleaned_query})

        if isinstance(raw, dict) and "results" in raw:
            formatted = []
            for item in raw.get("results", [])[:max_results]:
                title = item.get("title", "Untitled")
                url = item.get("url", "")
                content = (item.get("content") or "")[:500]
                formatted.append(f"- {title} ({url}):\n  {content}")
            text = "\n".join(formatted) if formatted else "No web results found."
        elif isinstance(raw, str):
            text = raw
        else:
            text = json.dumps(raw, ensure_ascii=False)

        if len(text) > MAX_SEARCH_CHARS:
            text = text[:MAX_SEARCH_CHARS] + "\n...[truncated]"
        return text
    except Exception as exc:
        # Self-healing pattern: return readable error feedback instead of crashing the graph
        return f"Web search failed ({type(exc).__name__}: {exc}). Answer from existing knowledge or ask the user."
