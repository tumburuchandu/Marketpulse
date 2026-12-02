"""Pydantic response schemas for structured research reports."""

from pydantic import BaseModel, Field, HttpUrl


class Source(BaseModel):
    """A retrieved web source cited in the report."""

    title: str
    url: HttpUrl
    excerpt: str = ""


class Finding(BaseModel):
    """One key research finding with explanation and retrieved sources."""

    title: str
    summary: str
    why_it_matters: str
    sources: list[Source] = Field(default_factory=list)


class ExecutionSummary(BaseModel):
    """Execution statistics included at the end of a report."""

    tool_calls: int = 0
    retries: int = 0
    recovery_successful: bool = False


class ResearchReport(BaseModel):
    """Final structured output returned by the agent and API."""

    topic: str
    original_goal: str
    executive_summary: str
    key_findings: list[Finding] = Field(default_factory=list)
    supporting_sources: list[Source] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    execution_summary: ExecutionSummary
