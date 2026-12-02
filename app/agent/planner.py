"""Node A: LLM-driven dynamic research planner."""

from pydantic import BaseModel, Field


class PlanStep(BaseModel):
    """Single step in the agent's research plan."""

    step: int = Field(ge=1)
    objective: str
    tool_recommendation: str
    reason: str
    expected_result: str


class ResearchPlan(BaseModel):
    """Validated multi-step plan generated for a specific user goal."""

    steps: list[PlanStep] = Field(min_length=1, max_length=8)


async def make_plan(
    llm,
    goal: str,
    history: list[dict],
    failures: list[str],
) -> ResearchPlan:
    """Ask Gemini to generate a goal-specific research plan."""
    structured_llm = llm.with_structured_output(ResearchPlan)
    system_prompt = (
        "You are a research planner. Create a concise, goal-specific web research plan. "
        "Recommend tools from: search, fetch, calculator. "
        "Do not use a fixed generic template; tailor steps to the exact goal. "
        "Use any prior observations or failures to adapt the plan."
    )
    user_prompt = (
        f"Goal: {goal}\n"
        f"Prior observations: {history[-6:]}\n"
        f"Previous failures: {failures[-4:]}"
    )
    return await structured_llm.ainvoke([
        ("system", system_prompt),
        ("human", user_prompt),
    ])
