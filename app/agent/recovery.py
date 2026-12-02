"""Node D: LLM-guided recovery policy for handling tool errors within retry limits."""

from pydantic import BaseModel


class RecoveryDecision(BaseModel):
    """Structured decision on whether to retry a failed tool step."""

    retry: bool
    reason: str


async def decide_recovery(
    llm,
    goal: str,
    step: dict,
    error: str,
    retry_count: int,
    max_retries: int,
) -> RecoveryDecision:
    """Ask Gemini whether retrying the failed step is sensible within the retry cap."""
    if retry_count >= max_retries:
        return RecoveryDecision(
            retry=False,
            reason=f"Retry limit reached ({retry_count}/{max_retries}). Stopping safely.",
        )

    structured_llm = llm.with_structured_output(RecoveryDecision)
    system_prompt = (
        "Decide whether a failed research tool call should be retried with adjusted arguments. "
        "Transient timeouts (including simulated timeouts) should generally be retried once. "
        "Be conservative for invalid or blocked inputs. Never exceed the retry limit."
    )
    user_prompt = (
        f"Goal: {goal}\n"
        f"Failing step: {step}\n"
        f"Error: {error}\n"
        f"Retries used so far: {retry_count}/{max_retries}"
    )
    decision = await structured_llm.ainvoke([
        ("system", system_prompt),
        ("human", user_prompt),
    ])
    if retry_count >= max_retries:
        decision.retry = False
    return decision
