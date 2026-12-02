"""Node E: Final structured report generator with strict citation filtering."""

from typing import Any

from app.schemas.reports import ResearchReport, Source


def _collect_allowed_sources(tool_results: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Build a lookup map of valid HTTP(S) URLs actually retrieved by tools."""
    sources: dict[str, dict[str, str]] = {}
    for item in tool_results:
        raw = item.get("result")
        rows = raw if isinstance(raw, list) else [raw]
        for row in rows:
            if not isinstance(row, dict):
                continue
            url = str(row.get("url", ""))
            if url.startswith(("http://", "https://")):
                excerpt = str(row.get("content") or row.get("text") or "")[:1000]
                sources[url] = {
                    "title": str(row.get("title") or url),
                    "url": url,
                    "excerpt": excerpt,
                }
    return sources


async def create_report(llm, state: dict[str, Any]) -> ResearchReport:
    """Generate and validate the final ResearchReport from actual observations."""
    allowed_sources = _collect_allowed_sources(state.get("tool_results", []))
    execution_log = state.get("execution_log", [])
    tool_calls_count = sum(
        1 for entry in execution_log if entry.get("type") in {"tool_completed", "tool_failed"}
    )

    structured_llm = llm.with_structured_output(ResearchReport)
    system_prompt = (
        "Write a concise, evidence-based research report. "
        "Cite ONLY exact URLs from the supplied retrieved source list. "
        "If evidence is sparse or missing, state that clearly in limitations. "
        "Never fabricate facts or citations."
    )
    user_prompt = (
        f"Original goal: {state['user_goal']}\n"
        f"Observations: {state.get('observations', [])[-12:]}\n"
        f"Retrieved sources: {list(allowed_sources.values())}\n"
        f"Errors encountered: {state.get('errors', [])}\n"
        f"Execution summary counts: tool_calls={tool_calls_count}, "
        f"retries={state.get('retry_count', 0)}, "
        f"recovery_status={state.get('recovery_status', 'not_needed')}"
    )

    report = await structured_llm.ainvoke([
        ("system", system_prompt),
        ("human", user_prompt),
    ])

    # Enforce citation integrity: drop any URL not actually retrieved by tools.
    allowed_urls = set(allowed_sources.keys())
    for finding in report.key_findings:
        finding.sources = [src for src in finding.sources if str(src.url) in allowed_urls]

    report.supporting_sources = [
        Source.model_validate(item) for item in allowed_sources.values()
    ]
    report.original_goal = state["user_goal"]
    report.execution_summary.tool_calls = tool_calls_count
    report.execution_summary.retries = state.get("retry_count", 0)
    report.execution_summary.recovery_successful = (
        state.get("recovery_status") == "recovered"
    )
    return report
