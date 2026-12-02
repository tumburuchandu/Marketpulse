"""Request schemas for the MarketPulse API."""

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    """Input payload for starting a research task."""

    goal: str = Field(
        min_length=10,
        max_length=2000,
        description="High-level natural-language research goal.",
    )
    simulate_failure: bool = Field(
        default=False,
        description="When true, inject a simulated timeout on the first search call.",
    )
