"""Node C: LLM evaluator that checks evidence sufficiency and steers next steps."""

from pydantic import BaseModel


class Evaluation(BaseModel):
    """Structured decision returned after inspecting tool observations."""

    sufficient: bool
    continue_research: bool
    reason: str
    next_objective: str = ""


async def evaluate(
    llm,
    goal: str,
    observations: list[dict],
    step: dict,
) -> Evaluation:
    """Evaluate whether retrieved observations satisfy the goal or need more steps."""
    structured_llm = llm.with_structured_output(Evaluation)
    system_prompt = (
        "Evaluate actual tool observations against the user's research goal. "
        "Set sufficient=True and continue_research=False when enough reliable evidence has been gathered. "
        "Only request continued research when important gaps remain and another step is likely to help."
    )
    user_prompt = (
        f"Goal: {goal}\n"
        f"Completed step: {step}\n"
        f"Observations so far: {observations[-8:]}"
    )
    return await structured_llm.ainvoke([
        ("system", system_prompt),
        ("human", user_prompt),
    ])
