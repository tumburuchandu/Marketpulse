"""LangGraph state definition for a single isolated research request."""

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    """Shared state passed between LangGraph nodes for one research run."""

    # Core research input and generated plan
    user_goal: str
    plan: list[dict[str, Any]]
    current_step_index: int

    # Evidence and execution history
    observations: list[dict[str, Any]]
    execution_log: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]

    # Error tracking and bounded recovery
    errors: list[str]
    retry_count: int
    max_retries: int
    recovery_status: str
    active_error: str
    recovery_note: str

    # Budget and loop control
    tool_call_limit: int
    next_action: str
    pending_step: dict[str, Any]
    research_complete: bool
    final_report: dict[str, Any]

    # Controlled failure demo and live UI event callbacks
    simulate_failure: bool
    failure_injected: bool
    callbacks: list[Any]
