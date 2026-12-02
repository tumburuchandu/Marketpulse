"""LangGraph workflow wiring Planner, Executor, Evaluator, Recovery, and Reporter."""

from typing import Any, Awaitable, Callable

from langgraph.graph import END, StateGraph

from app.agent.evaluator import evaluate
from app.agent.executor import choose_action, run_selected_tool
from app.agent.planner import make_plan
from app.agent.recovery import decide_recovery
from app.agent.report import create_report
from app.agent.state import AgentState
from app.tools.web_search import TavilySearch

EventCallback = Callable[[dict[str, Any]], Awaitable[None]]


async def _emit(state: AgentState, event: str, data: dict[str, Any]) -> None:
    """Send a live progress event to any registered callbacks."""
    for callback in state.get("callbacks", []):
        try:
            await callback({"event": event, "data": data})
        except Exception:
            # Never let UI streaming issues break agent execution.
            pass


def _count_tool_attempts(execution_log: list[dict[str, Any]]) -> int:
    """Count total completed and failed tool executions against the task budget."""
    return sum(
        1 for entry in execution_log if entry.get("type") in {"tool_completed", "tool_failed"}
    )


def build_graph(
    llm,
    tavily: TavilySearch,
    max_tool_calls: int = 10,
    max_retries: int = 3,
):
    """Build and compile the MarketPulse LangGraph state machine."""

    async def planner_node(state: AgentState) -> dict[str, Any]:
        await _emit(state, "planning_started", {"goal": state["user_goal"]})
        plan = await make_plan(
            llm,
            state["user_goal"],
            state.get("observations", []),
            state.get("errors", []),
        )
        steps = [step.model_dump() for step in plan.steps]
        await _emit(state, "plan_generated", {"plan": steps})
        return {
            "plan": steps,
            "current_step_index": 0,
            "research_complete": False,
            "execution_log": state.get("execution_log", []),
            "observations": state.get("observations", []),
            "tool_results": state.get("tool_results", []),
            "errors": state.get("errors", []),
            "retry_count": state.get("retry_count", 0),
            "max_retries": max_retries,
            "tool_call_limit": max_tool_calls,
            "recovery_status": state.get("recovery_status", "not_needed"),
            "active_error": "",
            "recovery_note": "",
        }

    async def executor_node(state: AgentState) -> dict[str, Any]:
        plan = state["plan"]
        idx = min(state.get("current_step_index", 0), len(plan) - 1)
        step = plan[idx]
        step_number = idx + 1

        await _emit(
            state,
            "step_started",
            {"step": step_number, "objective": step.get("objective", "")},
        )

        # Combine prior error and recovery guidance so retries can adapt tool arguments.
        error_context = state.get("active_error", "")
        if state.get("recovery_note"):
            error_context = f"{error_context} | Recovery note: {state['recovery_note']}".strip(" |")

        tool = "unknown"
        failure_injected = state.get("failure_injected", False)

        try:
            action = await choose_action(
                llm,
                state["user_goal"],
                step,
                state.get("observations", []),
                error_context,
            )
            tool = action.tool.lower().strip()
            args = {
                "query": action.query,
                "url": action.url,
                "expression": action.expression,
            }

            await _emit(
                state,
                "tool_selected",
                {
                    "tool": tool,
                    "arguments": args,
                    "explanation": action.explanation,
                    "step": step_number,
                },
            )
            await _emit(state, "tool_started", {"tool": tool, "step": step_number})

            should_simulate_timeout = (
                tool == "search"
                and bool(state.get("simulate_failure"))
                and not failure_injected
            )
            if should_simulate_timeout:
                failure_injected = True

            result = await run_selected_tool(
                tool=tool,
                action=action,
                tavily=tavily,
                tool_results=state.get("tool_results", []),
                simulate_timeout=should_simulate_timeout,
            )

            tool_record = {
                "tool": tool,
                "arguments": args,
                "result": result,
                "step": step_number,
            }
            updated_log = state.get("execution_log", []) + [
                {"type": "tool_completed", "tool": tool, "step": step_number}
            ]
            updated_results = state.get("tool_results", []) + [tool_record]
            updated_observations = state.get("observations", []) + [
                {"step": step_number, "tool": tool, "data": result}
            ]
            new_recovery_status = (
                "recovered"
                if state.get("recovery_status") == "recovering"
                else state.get("recovery_status", "not_needed")
            )

            await _emit(state, "tool_completed", tool_record)
            return {
                "tool_results": updated_results,
                "observations": updated_observations,
                "execution_log": updated_log,
                "next_action": "evaluate",
                "active_error": "",
                "recovery_note": "",
                "pending_step": step,
                "recovery_status": new_recovery_status,
                "failure_injected": failure_injected,
            }

        except Exception as exc:
            error_message = f"{type(exc).__name__}: {exc}"
            error_entry = {
                "type": "tool_failed",
                "tool": tool,
                "step": step_number,
                "error": error_message,
            }
            await _emit(state, "tool_failed", error_entry)
            return {
                "errors": state.get("errors", []) + [error_message],
                "execution_log": state.get("execution_log", []) + [error_entry],
                "active_error": error_message,
                "pending_step": step,
                "next_action": "recover",
                "failure_injected": failure_injected,
            }

    async def evaluator_node(state: AgentState) -> dict[str, Any]:
        decision = await evaluate(
            llm,
            state["user_goal"],
            state.get("observations", []),
            state.get("pending_step", {}),
        )
        updated_log = state.get("execution_log", []) + [
            {
                "type": "evaluation",
                "sufficient": decision.sufficient,
                "reason": decision.reason,
            }
        ]
        await _emit(
            state,
            "evaluation",
            {"sufficient": decision.sufficient, "reason": decision.reason},
        )

        plan = list(state["plan"])
        next_index = state.get("current_step_index", 0) + 1
        should_continue = decision.continue_research and not decision.sufficient

        if should_continue:
            # Revise the upcoming step (or append a new one) based on observations.
            next_objective = decision.next_objective.strip()
            if next_objective:
                if next_index < len(plan):
                    plan[next_index] = {
                        **plan[next_index],
                        "objective": next_objective,
                        "reason": "Adapted after evaluating observed evidence",
                    }
                else:
                    plan.append({
                        "step": next_index + 1,
                        "objective": next_objective,
                        "tool_recommendation": "search or fetch",
                        "reason": "Evaluator requested additional evidence",
                        "expected_result": "Additional relevant sources",
                    })
                await _emit(
                    state,
                    "plan_revised",
                    {"step": next_index + 1, "objective": next_objective},
                )
            elif next_index >= len(plan):
                fallback_objective = (
                    "Gather additional supporting evidence for the research goal"
                )
                plan.append({
                    "step": next_index + 1,
                    "objective": fallback_objective,
                    "tool_recommendation": "search or fetch",
                    "reason": "Evaluator found current evidence insufficient",
                    "expected_result": "Supporting evidence",
                })
                await _emit(
                    state,
                    "plan_revised",
                    {"step": next_index + 1, "objective": fallback_objective},
                )

            return {
                "plan": plan,
                "current_step_index": next_index,
                "execution_log": updated_log,
                "next_action": "execute",
            }

        return {
            "plan": plan,
            "research_complete": True,
            "execution_log": updated_log,
            "next_action": "report",
        }

    async def recovery_node(state: AgentState) -> dict[str, Any]:
        retries_used = state.get("retry_count", 0)
        retry_limit = state.get("max_retries", max_retries)
        active_error = state.get("active_error", "")

        await _emit(
            state,
            "recovery_started",
            {"error": active_error, "retry": retries_used + 1},
        )

        decision = await decide_recovery(
            llm,
            state["user_goal"],
            state.get("pending_step", {}),
            active_error,
            retries_used,
            retry_limit,
        )

        total_attempts = _count_tool_attempts(state.get("execution_log", []))
        budget_limit = state.get("tool_call_limit", max_tool_calls)
        can_retry = (
            decision.retry
            and retries_used < retry_limit
            and total_attempts < budget_limit
        )

        updated_log = state.get("execution_log", []) + [
            {"type": "recovery", "retry": can_retry, "reason": decision.reason}
        ]
        await _emit(
            state,
            "recovery_completed",
            {"retry": can_retry, "reason": decision.reason},
        )

        if can_retry:
            return {
                "retry_count": retries_used + 1,
                "recovery_status": "recovering",
                "recovery_note": decision.reason,
                "execution_log": updated_log,
                "next_action": "execute",
            }

        return {
            "recovery_status": "failed",
            "research_complete": True,
            "execution_log": updated_log,
            "next_action": "report",
        }

    async def report_node(state: AgentState) -> dict[str, Any]:
        report = await create_report(llm, state)
        report_dict = report.model_dump(mode="json")
        await _emit(state, "report_generated", {"report": report_dict})
        await _emit(state, "research_completed", {"report": report_dict})
        return {"final_report": report_dict, "research_complete": True}

    def route_after_executor(state: AgentState) -> str:
        if state.get("next_action") == "recover":
            return "recovery"
        return "evaluator"

    def route_after_recovery(state: AgentState) -> str:
        if state.get("next_action") == "report":
            return "reporter"
        if _count_tool_attempts(state.get("execution_log", [])) >= state.get(
            "tool_call_limit", max_tool_calls
        ):
            return "reporter"
        return "executor"

    def route_after_evaluator(state: AgentState) -> str:
        attempts = _count_tool_attempts(state.get("execution_log", []))
        if state.get("research_complete") or attempts >= state.get(
            "tool_call_limit", max_tool_calls
        ):
            return "reporter"
        return "executor"

    workflow = StateGraph(AgentState)
    workflow.add_node("planner", planner_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("evaluator", evaluator_node)
    workflow.add_node("recovery", recovery_node)
    workflow.add_node("reporter", report_node)

    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "executor")
    workflow.add_conditional_edges(
        "executor",
        route_after_executor,
        {"recovery": "recovery", "evaluator": "evaluator"},
    )
    workflow.add_conditional_edges(
        "recovery",
        route_after_recovery,
        {"executor": "executor", "reporter": "reporter"},
    )
    workflow.add_conditional_edges(
        "evaluator",
        route_after_evaluator,
        {"executor": "executor", "reporter": "reporter"},
    )
    workflow.add_edge("reporter", END)

    return workflow.compile()


async def run_research(
    goal: str,
    llm,
    tavily: TavilySearch,
    simulate_failure: bool = False,
    max_tool_calls: int = 10,
    max_retries: int = 3,
    callbacks: list[EventCallback] | None = None,
) -> dict[str, Any]:
    """Run an isolated research workflow for a single user goal."""
    graph = build_graph(
        llm=llm,
        tavily=tavily,
        max_tool_calls=max_tool_calls,
        max_retries=max_retries,
    )
    initial_state: AgentState = {
        "user_goal": goal,
        "simulate_failure": simulate_failure,
        "failure_injected": False,
        "callbacks": callbacks or [],
        "current_step_index": 0,
        "retry_count": 0,
    }
    recursion_limit = 2 * max_tool_calls + 2 * max_retries + 10
    return await graph.ainvoke(initial_state, {"recursion_limit": recursion_limit})
