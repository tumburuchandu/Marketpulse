"""Tests for LangGraph execution flow, multi-step adaptation, state isolation, and reports."""

import pytest

from app.agent.evaluator import Evaluation
from app.agent.executor import ToolAction
from app.agent.graph import run_research
from app.agent.planner import PlanStep, ResearchPlan
from app.agent.recovery import RecoveryDecision
from app.schemas.reports import ExecutionSummary, Finding, ResearchReport, Source


class FakeModel:
    def __init__(self, schema, eval_counter=None):
        self.schema = schema
        self.eval_counter = eval_counter if eval_counter is not None else [0]

    async def ainvoke(self, messages):
        text = str(messages).lower()
        if self.schema is ResearchPlan:
            objective = (
                "Compare framework releases"
                if "compare" in text
                else "Find recent topic developments"
            )
            return ResearchPlan(
                steps=[
                    PlanStep(
                        step=1,
                        objective=objective,
                        tool_recommendation="search",
                        reason="Find current evidence",
                        expected_result="Relevant web sources",
                    )
                ]
            )
        if self.schema is ToolAction:
            return ToolAction(
                tool="search",
                query="current research",
                explanation="Search for relevant public evidence",
            )
        if self.schema is Evaluation:
            self.eval_counter[0] += 1
            return Evaluation(
                sufficient=True,
                continue_research=False,
                reason="Enough evidence for a concise report",
            )
        if self.schema is RecoveryDecision:
            return RecoveryDecision(
                retry=True,
                reason="Retry a transient timeout once",
            )
        if self.schema is ResearchReport:
            return ResearchReport(
                topic="Research",
                original_goal="Research",
                executive_summary="A report based on retrieved results.",
                key_findings=[
                    Finding(
                        title="Retrieved finding",
                        summary="Evidence retrieved from example.org.",
                        why_it_matters="Demonstrates grounded citation.",
                        sources=[
                            Source(title="Example", url="https://example.org/news"),
                            Source(title="Hallucinated", url="https://invented.invalid/fake"),
                        ],
                    )
                ],
                limitations=["Limited scope"],
                execution_summary=ExecutionSummary(),
            )
        raise AssertionError(f"Unexpected schema: {self.schema}")


class FakeLLM:
    def with_structured_output(self, schema):
        return FakeModel(schema)


class FakeSearch:
    async def search(self, query):
        return [
            {
                "title": "Example result",
                "url": "https://example.org/news",
                "content": "Retrieved evidence",
            }
        ]


@pytest.mark.asyncio
async def test_graph_executes_multiple_steps_and_revises_plan():
    eval_calls = [0]

    class MultiStepModel(FakeModel):
        async def ainvoke(self, messages):
            if self.schema is ResearchPlan:
                return ResearchPlan(
                    steps=[
                        PlanStep(
                            step=1,
                            objective="Find initial announcements",
                            tool_recommendation="search",
                            reason="Start research",
                            expected_result="News",
                        ),
                        PlanStep(
                            step=2,
                            objective="Verify independent sources",
                            tool_recommendation="search",
                            reason="Check coverage",
                            expected_result="Corroboration",
                        ),
                    ]
                )
            if self.schema is Evaluation:
                self.eval_counter[0] += 1
                if self.eval_counter[0] == 1:
                    return Evaluation(
                        sufficient=False,
                        continue_research=True,
                        reason="Need independent corroboration",
                        next_objective="Search for independent third-party benchmarks",
                    )
                return Evaluation(
                    sufficient=True,
                    continue_research=False,
                    reason="Evidence is now sufficient",
                )
            return await super().ainvoke(messages)

    class MultiStepLLM:
        def with_structured_output(self, schema):
            return MultiStepModel(schema, eval_calls)

    events = []

    async def collect(event):
        events.append(event["event"])

    result = await run_research(
        "Research a developing AI technology",
        MultiStepLLM(),
        FakeSearch(),
        callbacks=[collect],
    )

    assert len(result["tool_results"]) == 2
    assert result["current_step_index"] == 1
    assert result["plan"][1]["objective"] == "Search for independent third-party benchmarks"
    assert "plan_revised" in events
    assert "step_started" in events
    assert "report_generated" in events


@pytest.mark.asyncio
async def test_research_requests_do_not_share_state():
    llm = FakeLLM()
    first = await run_research("Research Python async frameworks", llm, FakeSearch())
    second = await run_research("Research Rust web servers", llm, FakeSearch())

    assert first["user_goal"] != second["user_goal"]
    assert first["observations"] is not second["observations"]
    assert len(first["execution_log"]) == len(second["execution_log"])


@pytest.mark.asyncio
async def test_final_report_filters_unretrieved_citations_and_validates_schema():
    result = await run_research("Research recent Agentic AI updates", FakeLLM(), FakeSearch())
    report = ResearchReport.model_validate(result["final_report"])

    cited_urls = [str(src.url) for src in report.key_findings[0].sources]
    assert "https://example.org/news" in cited_urls
    assert "https://invented.invalid/fake" not in cited_urls
    assert report.execution_summary.tool_calls == 1
