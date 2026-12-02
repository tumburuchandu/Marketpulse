"""Tests for FastAPI endpoints, request validation, error handling, and SSE streaming."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "marketpulse"}


def test_home_serves_html():
    response = client.get("/")
    assert response.status_code == 200
    assert "MarketPulse" in response.text


def test_research_rejects_short_goal():
    response = client.post("/api/research", json={"goal": "tiny"})
    assert response.status_code == 422


def test_research_returns_structured_report(monkeypatch):
    async def fake_conduct_research(goal, simulate_failure=False, callbacks=None):
        return {
            "final_report": {
                "topic": "Agentic AI",
                "original_goal": goal,
                "executive_summary": "Summary from mocked research run.",
                "key_findings": [],
                "supporting_sources": [],
                "limitations": ["Mocked test response"],
                "execution_summary": {
                    "tool_calls": 1,
                    "retries": 0,
                    "recovery_successful": False,
                },
            }
        }

    monkeypatch.setattr("app.main.conduct_research", fake_conduct_research)
    response = client.post(
        "/api/research",
        json={"goal": "Research recent developments in Agentic AI", "simulate_failure": False},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["topic"] == "Agentic AI"
    assert data["execution_summary"]["tool_calls"] == 1


def test_research_missing_keys_returns_503_without_leaking_secrets(monkeypatch):
    async def fake_missing_keys(goal, simulate_failure=False, callbacks=None):
        raise RuntimeError("Missing required configuration: GEMINI_API_KEY, TAVILY_API_KEY.")

    monkeypatch.setattr("app.main.conduct_research", fake_missing_keys)
    response = client.post(
        "/api/research",
        json={"goal": "Research recent developments in Agentic AI"},
    )
    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.json()["detail"]


def test_research_stream_emits_sse_events(monkeypatch):
    async def fake_stream_research(goal, simulate_failure=False, callbacks=None):
        for cb in callbacks or []:
            await cb({"event": "plan_generated", "data": {"plan": [{"step": 1, "objective": "Search"}]}})
            await cb({"event": "report_generated", "data": {"report": {"topic": "Test"}}})
        return {"final_report": {"topic": "Test"}}

    monkeypatch.setattr("app.main.conduct_research", fake_stream_research)
    response = client.post(
        "/api/research/stream",
        json={"goal": "Research recent developments in Agentic AI"},
    )
    assert response.status_code == 200
    assert "event: plan_generated" in response.text
    assert "event: final" in response.text


def test_research_stream_reports_provider_error_without_exposing_key(monkeypatch):
    from app.config import get_settings

    settings = get_settings()
    secret = settings.gemini_api_key or "test-secret-key"

    async def fake_provider_failure(goal, simulate_failure=False, callbacks=None):
        raise ValueError(f"Provider rejected credential {secret}")

    monkeypatch.setattr("app.main.conduct_research", fake_provider_failure)
    response = client.post(
        "/api/research/stream",
        json={"goal": "Research recent developments in Agentic AI"},
    )
    assert response.status_code == 200
    assert "ValueError" in response.text
    assert "Provider rejected credential" in response.text
    assert secret not in response.text
