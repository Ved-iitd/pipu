"""Pydantic schemas for Pipu's structured long-term memories and routing."""

from typing import Literal, Optional
from pydantic import BaseModel, Field


class Profile(BaseModel):
    """Long-term user profile remembered across sessions."""

    name: Optional[str] = Field(default=None, description="The user's name")
    role: Optional[str] = Field(default=None, description="The user's job, study focus, or role")
    location: Optional[str] = Field(default=None, description="The user's city or location")
    projects: list[str] = Field(
        default_factory=list,
        description="Active projects, courses, or goals the user is working on",
    )
    interests: list[str] = Field(
        default_factory=list,
        description="Technical or personal interests",
    )
    preferences: list[str] = Field(
        default_factory=list,
        description="Personal preferences relevant to planning and assistance",
    )


class ToDoItem(BaseModel):
    """A single tracked task in the user's To-Do list."""

    task: str = Field(description="Clear, actionable description of the task")
    priority: Literal["low", "medium", "high"] = Field(
        default="medium",
        description="Task urgency/importance",
    )
    status: Literal["not started", "in progress", "done"] = Field(
        default="not started",
        description="Current completion status of the task",
    )
    deadline: Optional[str] = Field(
        default=None,
        description="Due date or time if mentioned (e.g. 'Friday', '2026-12-10 17:00')",
    )
    estimated_minutes: Optional[int] = Field(
        default=None,
        description="Estimated time to complete in minutes, if mentioned",
    )


class ToDoAction(BaseModel):
    """An operation to add a new task or update an existing task by ID."""

    action: Literal["add", "update"] = Field(
        description="Use 'add' for a new task, or 'update' to modify an existing task's status/details"
    )
    task_id: Optional[str] = Field(
        default=None,
        description="Required when action='update': the exact ID of the existing task being updated",
    )
    item: ToDoItem = Field(description="The task details")


class ToDoBatch(BaseModel):
    """Batch of To-Do additions or updates extracted from conversation."""

    actions: list[ToDoAction] = Field(
        default_factory=list,
        description="List of To-Do actions to apply",
    )


class memory(BaseModel):
    """Call this tool when long-term memory should be saved or updated (add/edit tasks, profile, or rules)."""

    update_type: Literal["profile", "todo", "instructions"] = Field(
        description=(
            "Which memory store to update: "
            "'profile' for user background/projects/interests, "
            "'todo' for adding new tasks or updating task status/deadlines, "
            "'instructions' for user preferences on how Pipu should behave or format tasks."
        )
    )


class remove(BaseModel):
    """Call this tool ONLY when the user explicitly asks to permanently delete/remove task(s) from the To-Do list."""

    task_ids: list[str] = Field(
        description="Exact task IDs (from `[id: ...]` in <todo_list>) to permanently delete."
    )
    reason: str = Field(
        default="User requested deletion",
        description="Short reason why these tasks are being deleted.",
    )


class search(BaseModel):
    """Search the live web directly for breaking news, real-time events, or external websites."""

    query: str = Field(description="Concise, specific web search query.")


class notes(BaseModel):
    """Search the user's personal notes & study documents first (with automatic web fallback if notes lack the answer)."""

    query: str = Field(
        description="Question or topic to look up in the user's local notes/knowledge base."
    )


class PipuFallbackDecision(BaseModel):
    """JSON fallback decision if native tool-calling hits a provider validation error."""

    update_type: Optional[Literal["profile", "todo", "instructions"]] = Field(
        default=None,
        description="Memory type to update, or null if ready to reply directly.",
    )
    reply: Optional[str] = Field(
        default=None,
        description="Direct reply to the user when update_type is null.",
    )
