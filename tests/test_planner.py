"""Tests for LLM-driven dynamic research planning."""

import pytest

from app.agent.planner import PlanStep, ResearchPlan, make_plan


class FakePlannerModel:
    async def ainvoke(self, messages):
        prompt_text = str(messages).lower()
        if "compare" in prompt_text:
            return ResearchPlan(
                steps=[
                    PlanStep(
                        step=1,
                        objective="Compare core architecture of both frameworks",
                        tool_recommendation="search",
                        reason="Identify key differences",
                        expected_result="Feature comparison articles",
                    ),
                    PlanStep(
                        step=2,
                        objective="Fetch official documentation for verification",
                        tool_recommendation="fetch",
                        reason="Verify capabilities from primary sources",
                        expected_result="Verified feature details",
                    ),
                ]
            )
        return ResearchPlan(
            steps=[
                PlanStep(
                    step=1,
                    objective="Search for recent announcements and releases",
                    tool_recommendation="search",
                    reason="Gather up-to-date primary developments",
                    expected_result="Recent articles and release notes",
                )
            ]
        )


class FakePlannerLLM:
    def with_structured_output(self, schema):
        assert schema is ResearchPlan
        return FakePlannerModel()


@pytest.mark.asyncio
async def test_planner_produces_valid_plan():
    plan = await make_plan(
        FakePlannerLLM(),
        "Research recent developments in Python",
        history=[],
        failures=[],
    )
    assert isinstance(plan, ResearchPlan)
    assert len(plan.steps) >= 1
    assert plan.steps[0].step == 1
    assert plan.steps[0].objective


@pytest.mark.asyncio
async def test_different_goals_produce_different_plans():
    llm = FakePlannerLLM()
    python_plan = await make_plan(llm, "Research recent developments in Python", [], [])
    compare_plan = await make_plan(llm, "Compare LangGraph and CrewAI", [], [])
    assert python_plan.steps[0].objective != compare_plan.steps[0].objective
    assert len(compare_plan.steps) == 2

