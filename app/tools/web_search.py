"""Tavily web search tool and controlled timeout simulation helper."""

from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field


class SearchResult(BaseModel):
    """Structured output for a single Tavily search hit."""

    title: str
    url: str
    content: str = ""
    published_date: str | None = None
    source_metadata: dict[str, object] = Field(default_factory=dict)


class SimulatedSearchTimeoutError(TimeoutError):
    """Raised in the tool layer when failure simulation is enabled."""


class TavilySearch:
    """Async client wrapper around the Tavily Search REST API."""

    API_URL = "https://api.tavily.com/search"

    def __init__(self, api_key: str, timeout: float = 15.0):
        self.api_key = api_key
        self.timeout = timeout

    async def search(self, query: str, max_results: int = 5) -> list[dict]:
        """Validate inputs, query Tavily, and return structured results."""
        cleaned_query = query.strip()
        if not cleaned_query or len(cleaned_query) > 500:
            raise ValueError("Search query must contain between 1 and 500 characters.")
        if not 1 <= max_results <= 10:
            raise ValueError("max_results must be between 1 and 10.")
        if not self.api_key:
            raise RuntimeError("TAVILY_API_KEY is not configured.")

        payload = {
            "api_key": self.api_key,
            "query": cleaned_query,
            "max_results": max_results,
            "search_depth": "advanced",
            "include_answer": False,
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(self.API_URL, json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.TimeoutException as exc:
            raise TimeoutError(f"Tavily search timed out after {self.timeout}s.") from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            raise RuntimeError(f"Tavily search failed with HTTP {status}.") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Tavily search network error: {exc}") from exc

        results: list[dict] = []
        for item in data.get("results", []):
            url = item.get("url")
            if not url:
                continue
            domain = urlparse(url).hostname or ""
            metadata = {"domain": domain}
            if item.get("score") is not None:
                metadata["score"] = item["score"]

            structured = SearchResult(
                title=item.get("title") or "Untitled",
                url=url,
                content=item.get("content", ""),
                published_date=item.get("published_date"),
                source_metadata=metadata,
            )
            results.append(structured.model_dump())

        return results


async def execute_search(
    tavily: TavilySearch,
    query: str,
    simulate_timeout: bool = False,
) -> list[dict]:
    """Execute search in the tool layer, with optional failure simulation.

    Keeping failure injection here keeps normal TavilySearch.search() behavior
    clean while ensuring the simulated timeout originates in the tool layer.
    """
    if simulate_timeout:
        raise SimulatedSearchTimeoutError(
            "Simulated timeout: first Tavily search call failed for recovery demo."
        )
    return await tavily.search(query)
