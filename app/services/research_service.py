"""Service layer that validates configuration and runs the research workflow."""

from langchain_google_genai import ChatGoogleGenerativeAI

from app.agent.graph import EventCallback, run_research
from app.config import get_settings
from app.tools.web_search import TavilySearch


async def conduct_research(
    goal: str,
    simulate_failure: bool = False,
    callbacks: list[EventCallback] | None = None,
) -> dict:
    """Create fresh LLM/tool clients and execute an isolated research workflow."""
    settings = get_settings()

    missing_keys = []
    if not settings.gemini_api_key:
        missing_keys.append("GEMINI_API_KEY")
    if not settings.tavily_api_key:
        missing_keys.append("TAVILY_API_KEY")
    if missing_keys:
        raise RuntimeError(
            "Missing required configuration: "
            + ", ".join(missing_keys)
            + ". Copy .env.example to .env and add your API keys."
        )

    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        temperature=0.2,
        request_timeout=30,
        retries=1,
    )
    tavily = TavilySearch(api_key=settings.tavily_api_key)

    return await run_research(
        goal=goal,
        llm=llm,
        tavily=tavily,
        simulate_failure=simulate_failure,
        max_tool_calls=settings.max_tool_calls,
        max_retries=settings.max_retries,
        callbacks=callbacks,
    )
