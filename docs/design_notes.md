# MarketPulse Design Notes

## Why This Domain
Open-ended market and technology research naturally tests genuine agentic behavior. The right next step cannot be hardcoded because useful sources, gaps, and follow-up questions depend on what each search actually returns. It also makes planning, tool selection, and failure recovery easy to observe in a trace.

## Why LangGraph
LangGraph models the workflow as an explicit state machine with five focused nodes (`planner`, `executor`, `evaluator`, `recovery`, and `reporter`) and deterministic conditional edges. Compared to hidden multi-agent loops, every transition, tool call, and retry budget check is easy to trace, test, and explain.

## Planning and Execution Flow
1. **Planner** generates a goal-specific, Pydantic-validated `ResearchPlan` using Gemini.
2. **Executor** inspects the current step and prior observations, chooses one tool (`search`, `fetch`, or `calculator`), validates arguments, and runs it.
3. **Evaluator** reviews actual tool observations and decides whether evidence is sufficient or if the upcoming plan step should be revised for additional research.
4. **Report Generator** compiles a Pydantic-validated `ResearchReport` and strips any citation URL not present in retrieved tool outputs.

## Failure Handling and Loop Prevention
All tool execution (and invalid tool selection) is caught inside the executor and routed to the **Recovery** node. Gemini decides whether a retry with adjusted inputs makes sense (for example, after a transient or simulated search timeout). Infinite loops are prevented by three bounds:
- Per-task `max_retries` (default `3`),
- Per-task `max_tool_calls` budget (default `10`),
- LangGraph `recursion_limit` (`2 * max_tool_calls + 2 * max_retries + 10`).

## Current Limitations
- Local-only application with no authentication, database persistence, or multi-user rate limiting.
- Live quality depends on Gemini and Tavily availability and snippet completeness.
- URL validation blocks localhost, private IPs, and redirects, though production deployments would require DNS-pinning egress controls.

## Future Improvements
- Add source credibility scoring and deduplication before synthesis.
- Support streaming cancellation tokens and optional SQLite run history.
- Add automated live integration smoke tests gated behind CI secrets.
