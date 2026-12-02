"""Generate labeled simulated transcripts by running the LangGraph workflow with test fixtures."""

import asyncio
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent.evaluator import Evaluation
from app.agent.executor import ToolAction
from app.agent.graph import run_research
from app.agent.planner import PlanStep, ResearchPlan
from app.agent.recovery import RecoveryDecision
from app.schemas.reports import ExecutionSummary, Finding, ResearchReport, Source

ROOT = Path(__file__).resolve().parents[1]


class FixtureModel:
    def __init__(self, schema, eval_counter):
        self.schema = schema
        self.eval_counter = eval_counter

    async def ainvoke(self, messages):
        prompt = str(messages).lower()
        if self.schema is ResearchPlan:
            if "compare" in prompt:
                return ResearchPlan(
                    steps=[
                        PlanStep(
                            step=1,
                            objective="Search for LangGraph and CrewAI architectural differences",
                            tool_recommendation="search",
                            reason="Identify core abstractions and workflow models",
                            expected_result="Comparison articles and documentation",
                        ),
                        PlanStep(
                            step=2,
                            objective="Check recent framework adoption and trade-offs",
                            tool_recommendation="search",
                            reason="Verify strengths and limitations",
                            expected_result="Developer comparisons",
                        ),
                    ]
                )
            if "python" in prompt:
                return ResearchPlan(
                    steps=[
                        PlanStep(
                            step=1,
                            objective="Search for recent Python release and ecosystem updates",
                            tool_recommendation="search",
                            reason="Find official announcements and release highlights",
                            expected_result="Recent Python release sources",
                        )
                    ]
                )
            return ResearchPlan(
                steps=[
                    PlanStep(
                        step=1,
                        objective="Search for major Agentic AI developments in the last seven days",
                        tool_recommendation="search",
                        reason="Identify recent releases, standards, or industry announcements",
                        expected_result="Recent Agentic AI articles",
                    ),
                    PlanStep(
                        step=2,
                        objective="Verify impact across primary developer sources",
                        tool_recommendation="search",
                        reason="Confirm why the developments matter",
                        expected_result="Supporting coverage",
                    ),
                ]
            )

        if self.schema is ToolAction:
            if "compare" in prompt:
                return ToolAction(
                    tool="search",
                    query="LangGraph vs CrewAI architecture comparison",
                    explanation="Search for side-by-side framework comparisons",
                )
            if "python" in prompt:
                return ToolAction(
                    tool="search",
                    query="recent Python developments release updates",
                    explanation="Search for recent Python announcements",
                )
            return ToolAction(
                tool="search",
                query="Agentic AI developments last 7 days",
                explanation="Search for recent Agentic AI updates",
            )

        if self.schema is Evaluation:
            self.eval_counter[0] += 1
            if "python" in prompt or self.eval_counter[0] >= 2:
                return Evaluation(
                    sufficient=True,
                    continue_research=False,
                    reason="Simulated fixture evidence is sufficient for demonstration.",
                )
            return Evaluation(
                sufficient=False,
                continue_research=True,
                reason="Run a second search step to corroborate initial fixture findings.",
                next_objective="Corroborate initial findings with additional coverage",
            )

        if self.schema is RecoveryDecision:
            return RecoveryDecision(
                retry=True,
                reason="Simulated search timeout is transient; retry once.",
            )

        if self.schema is ResearchReport:
            return ResearchReport(
                topic="Simulated Fixture Report",
                original_goal="",
                executive_summary=(
                    "Simulated transcript generated from mocked workflow fixtures. "
                    "No live web search or live Gemini reasoning was used."
                ),
                key_findings=[
                    Finding(
                        title="Simulated Finding Placeholder",
                        summary="Demonstrates structured finding format from mocked search fixture.",
                        why_it_matters="Shows how findings, explanations, and verified URLs are formatted.",
                        sources=[
                            Source(
                                title="Mocked Fixture Source",
                                url="https://example.org/simulated-fixture",
                            )
                        ],
                    )
                ],
                limitations=[
                    "Generated from offline test fixtures because live API keys were not provided.",
                    "Run scripts/capture_run.py with valid keys for live research results.",
                ],
                execution_summary=ExecutionSummary(),
            )
        raise AssertionError(self.schema)


class FixtureLLM:
    def __init__(self):
        self.eval_counter = [0]

    def with_structured_output(self, schema):
        return FixtureModel(schema, self.eval_counter)


class FixtureSearch:
    async def search(self, query):
        return [
            {
                "title": "Mocked Fixture Source",
                "url": "https://example.org/simulated-fixture",
                "content": f"Simulated search snippet for query: {query}",
                "published_date": None,
                "source_metadata": {"domain": "example.org"},
            }
        ]


SCENARIOS = [
    (
        "run_1.md",
        "Run 1 — Successful Multi-Step Research (Simulated Fixture)",
        "Research recent developments in Agentic AI.",
        False,
    ),
    (
        "run_2.md",
        "Run 2 — Tool Failure and Recovery (Simulated Fixture)",
        "Research recent developments in Python.",
        True,
    ),
    (
        "run_3.md",
        "Run 3 — Comparison Goal (Simulated Fixture)",
        "Compare LangGraph and CrewAI for building autonomous AI agents.",
        False,
    ),
]


async def generate_all() -> None:
    for filename, heading, goal, simulate_failure in SCENARIOS:
        events: list[dict] = []

        async def collect(event: dict) -> None:
            events.append(event)

        result = await run_research(
            goal=goal,
            llm=FixtureLLM(),
            tavily=FixtureSearch(),
            simulate_failure=simulate_failure,
            callbacks=[collect],
        )

        event_names = [item["event"] for item in events]
        body = (
            f"# {heading}\n\n"
            "> **Simulated Test-Fixture Run:** This transcript was generated by executing the "
            "LangGraph workflow against mocked LLM and Tavily fixtures (`scripts/generate_simulated_examples.py`). "
            "It demonstrates genuine graph control flow, failure injection, recovery, and schema validation without live API credentials. "
            "Run `scripts/capture_run.py` with valid `.env` keys to capture a live run.\n\n"
            f"**Goal:** `{goal}`  \n"
            f"**Failure Simulation Enabled:** `{simulate_failure}`\n\n"
            f"## Event Sequence\n`{' -> '.join(event_names)}`\n\n"
            "## Generated Plan\n```json\n"
            + json.dumps(result.get("plan", []), indent=2)
            + "\n```\n\n## Final Structured Report\n```json\n"
            + json.dumps(result.get("final_report", {}), indent=2)
            + "\n```\n"
        )
        out_path = ROOT / "examples" / filename
        out_path.write_text(body, encoding="utf-8")
        print(f"Generated {out_path}")


if __name__ == "__main__":
    asyncio.run(generate_all())
