"""Configuration, LangSmith tracing, and LLM setup for Pipu."""

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

# Load .env BEFORE importing LangChain / LangSmith (supports both pipu/.env and parent .env)
PIPU_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PIPU_DIR.parent
load_dotenv(PIPU_DIR / ".env")
load_dotenv(PROJECT_ROOT / ".env")


def configure_tracing() -> dict[str, str]:
    """Ensure LangSmith Agent Tracing variables are set without conflicting project vars."""
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    os.environ.setdefault("LANGSMITH_AGENT_ID", "pipu")
    os.environ.setdefault("LANGSMITH_AGENT_ENVIRONMENT", "local")

    # LangSmith Agent Addressing conflicts with legacy project/session env vars;
    # unset them when LANGSMITH_AGENT_ID is active so runs are never dropped untraced.
    if os.environ.get("LANGSMITH_AGENT_ID"):
        for legacy_var in ("LANGSMITH_PROJECT", "LANGCHAIN_PROJECT", "LANGCHAIN_SESSION"):
            os.environ.pop(legacy_var, None)

    return {
        "LANGSMITH_TRACING": os.environ["LANGSMITH_TRACING"],
        "LANGSMITH_ENDPOINT": os.environ["LANGSMITH_ENDPOINT"],
        "LANGSMITH_AGENT_ID": os.environ["LANGSMITH_AGENT_ID"],
        "LANGSMITH_AGENT_ENVIRONMENT": os.environ["LANGSMITH_AGENT_ENVIRONMENT"],
    }


configure_tracing()

import langsmith as ls  # noqa: E402
from langchain_core.runnables import RunnableConfig  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402


def get_agent_address() -> ls.AgentAddress:
    """Return the validated LangSmith AgentAddress for Pipu."""
    return ls.agent_address(
        id=os.environ.get("LANGSMITH_AGENT_ID", "pipu"),
        environment=os.environ.get("LANGSMITH_AGENT_ENVIRONMENT", "local"),
    )


@dataclass(kw_only=True)
class PipuConfig:
    """Configurable runtime fields for Pipu."""

    user_id: str = "vedant"
    category: str = "general"
    pipu_role: str = (
        "You are Pipu, a sharp, friendly personal AI Task Maestro. "
        "You help the user stay organized, track their To-Do list, remember their "
        "profile and preferences across sessions, and give clear, practical guidance."
    )

    @classmethod
    def from_runnable_config(
        cls, config: Optional[RunnableConfig] = None
    ) -> "PipuConfig":
        """Extract PipuConfig from LangGraph RunnableConfig or environment."""
        configurable = (
            config["configurable"] if config and "configurable" in config else {}
        )
        values: dict[str, Any] = {
            f.name: configurable.get(f.name) or os.environ.get(f"PIPU_{f.name.upper()}")
            for f in fields(cls)
            if f.init
        }
        return cls(**{k: v for k, v in values.items() if v})


def get_llm(
    model_name: Optional[str] = None,
    temperature: float = 0,
    max_tokens: int = 512,
) -> ChatOpenAI:
    """Return a ChatOpenAI instance wired to Qwen via Groq (or configured endpoint)."""
    api_key = (
        os.environ.get("OPENAI_API_KEY")
        or os.environ.get("GROQ_API_KEY")
        or os.environ.get("DASHSCOPE_API_KEY")
    )
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    model = model_name or os.environ.get("DEFAULT_MODEL", "qwen/qwen3.8-27b")

    if not api_key:
        raise ValueError(
            "API key not found. Set OPENAI_API_KEY or GROQ_API_KEY in .env."
        )

    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=4,
    )
