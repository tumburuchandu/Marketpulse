"""Tests for tool failure recording, simulated failure recovery, and retry limits."""

import pytest

from app.agent.evaluator import Evaluation
from app.agent.executor import ToolAction
from app.agent.graph import run_research
from app.agent.planner import PlanStep, ResearchPlan
from app.agent.recovery import RecoveryDecision
from app.schemas.reports import ExecutionSummary, ResearchReport


class RecoveryTestModel:
    def __init__(self, schema, tool_calls_seen=None):
        self.schema = schema
        self.tool_calls_seen = tool_calls_seen if tool_calls_seen is not None else [0]

    async def ainvoke(self, messages):
        if self.schema is ResearchPlan:
            return ResearchPlan(
                steps=[
                    PlanStep(
                        step=1,
                        objective="Search for recent developments",
                        tool_recommendation="search",
                        reason="Collect primary sources",
                        expected_result="Search snippets",
                    )
                ]
            )
        if self.schema is ToolAction:
            self.tool_calls_seen[0] += 1
            return ToolAction(
                tool="search",
                query="recent python developments",
                explanation="Search public sources",
            )
        if self.schema is Evaluation:
            return Evaluation(
                sufficient=True,
                continue_research=False,
                reason="Sufficient evidence retrieved after recovery",
            )
        if self.schema is RecoveryDecision:
            return RecoveryDecision(
                retry=True,
                reason="Retry transient timeout once",
            )
        if self.schema is ResearchReport:
            return ResearchReport(
                topic="Python",
                original_goal="Research Python",
                executive_summary="Recovered after simulated timeout.",
                key_findings=[],
                limitations=[],
                execution_summary=ExecutionSummary(),
            )
        raise AssertionError(f"Unexpected schema: {self.schema}")


class RecoveryTestLLM:
    def with_structured_output(self, schema):
        return RecoveryTestModel(schema)


class WorkingSearch:
    async def search(self, query):
        return [
            {
                "title": "Python Release",
                "url": "https://example.org/python",
                "content": "Details",
            }
        ]


class BrokenSearch:
    async def search(self, query):
        raise TimeoutError("persistent search timeout")


@pytest.mark.asyncio
async def test_simulated_failure_records_error_and_recovers():
    result = await run_research(
        "Research recent developments in Python",
        RecoveryTestLLM(),
        WorkingSearch(),
        simulate_failure=True,
    )

    assert any("Simulated timeout" in err for err in result["errors"])
    assert result["retry_count"] == 1
    assert result["recovery_status"] == "recovered"
    assert result["final_report"]["execution_summary"]["tool_calls"] == 2
    assert result["final_report"]["execution_summary"]["retries"] == 1
    assert result["final_report"]["execution_summary"]["recovery_successful"] is True


@pytest.mark.asyncio
async def test_recovery_attempts_are_strictly_bounded():
    result = await run_research(
        "Research recent developments in Python",
        RecoveryTestLLM(),
        BrokenSearch(),
        max_retries=2,
    )

    assert result["retry_count"] == 2
    assert result["recovery_status"] == "failed"
    failed_events = [
        entry for entry in result["execution_log"] if entry.get("type") == "tool_failed"
    ]
    assert len(failed_events) == 3
    assert result["final_report"]["execution_summary"]["recovery_successful"] is False


@pytest.mark.asyncio
async def test_unsupported_tool_triggers_recovery_and_recovers():
    calls = [0]

    class BadFirstToolModel(RecoveryTestModel):
        async def ainvoke(self, messages):
            if self.schema is ToolAction:
                calls[0] += 1
                if calls[0] == 1:
                    return ToolAction(
                        tool="shell_exec",
                        explanation="Attempt invalid tool",
                    )
                return ToolAction(
                    tool="search",
                    query="valid query after recovery",
                    explanation="Fallback to valid search tool",
                )
            return await super().ainvoke(messages)

    class BadFirstToolLLM:
        def with_structured_output(self, schema):
            return BadFirstToolModel(schema, calls)

    result = await run_research(
        "Research Python updates",
        BadFirstToolLLM(),
        WorkingSearch(),
    )

    assert any("Unsupported tool selected" in err for err in result["errors"])
    assert result["recovery_status"] == "recovered"
    assert result["retry_count"] == 1

