"""Tests for Tavily search, webpage fetcher, and safe AST calculator."""

import httpx
import pytest

from app.tools.calculator import calculate
from app.tools.web_search import SimulatedSearchTimeoutError, TavilySearch, execute_search
from app.tools.webpage_fetcher import fetch_page


def test_calculator_handles_valid_expressions():
    assert calculate("(2 + 3.5) * 4 / 2") == 11.0
    assert calculate("-5 + 12.5") == 7.5


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('whoami')",
        "2 ** 1000",
        "open('secret.txt')",
        "1 / 0",
        "",
        "True + 1",
    ],
)
def test_calculator_rejects_unsafe_or_invalid_expressions(expression):
    with pytest.raises((ValueError, TypeError)):
        calculate(expression)


@pytest.mark.asyncio
async def test_search_validates_inputs_before_network():
    search = TavilySearch("test-key")
    with pytest.raises(ValueError):
        await search.search("   ")
    with pytest.raises(ValueError):
        await search.search("valid query", max_results=11)


@pytest.mark.asyncio
async def test_search_tool_layer_simulated_timeout():
    search = TavilySearch("test-key")
    with pytest.raises(SimulatedSearchTimeoutError):
        await execute_search(search, "agentic ai", simulate_timeout=True)


@pytest.mark.asyncio
async def test_search_handles_tavily_response_and_timeout(monkeypatch):
    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "results": [
                    {
                        "title": "Python 3.13 Released",
                        "url": "https://example.org/python",
                        "content": "Release highlights",
                        "published_date": "2026-11-28",
                        "score": 0.95,
                    }
                ]
            }

    class FakeClient:
        def __init__(self, timeout=15.0):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json):
            return FakeResponse()

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    results = await TavilySearch("test-key").search("python release")
    assert len(results) == 1
    assert results[0]["source_metadata"]["domain"] == "example.org"
    assert results[0]["source_metadata"]["score"] == 0.95


@pytest.mark.asyncio
async def test_fetcher_rejects_localhost_and_private_ips():
    with pytest.raises(ValueError, match="blocked"):
        await fetch_page("http://127.0.0.1/admin")
    with pytest.raises(ValueError, match="blocked"):
        await fetch_page("http://localhost:8000/health")


@pytest.mark.asyncio
async def test_fetcher_rejects_unsupported_schemes():
    with pytest.raises(ValueError, match="Only public HTTP"):
        await fetch_page("file:///etc/passwd")
    with pytest.raises(ValueError, match="Only public HTTP"):
        await fetch_page("ftp://example.org/file")


@pytest.mark.asyncio
async def test_fetcher_extracts_html_and_rejects_non_html(monkeypatch):
    class FakeHTMLResponse:
        status_code = 200
        headers = {"content-type": "text/html; charset=utf-8"}
        text = "<html><head><title>Test Article</title><script>alert(1)</script></head><body><p>Hello MarketPulse</p></body></html>"

        def raise_for_status(self):
            return None

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url):
            return FakeHTMLResponse()

    monkeypatch.setattr("app.tools.webpage_fetcher.validate_public_url", lambda u: u)
    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)

    page = await fetch_page("https://example.org/article")
    assert page["title"] == "Test Article"
    assert "Hello MarketPulse" in page["text"]
    assert "alert(1)" not in page["text"]

    FakeHTMLResponse.headers = {"content-type": "application/pdf"}
    with pytest.raises(ValueError, match="HTML"):
        await fetch_page("https://example.org/report.pdf")
