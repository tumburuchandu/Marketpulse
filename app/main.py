"""FastAPI backend serving the MarketPulse UI, JSON API, and SSE stream."""

import asyncio
import json
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.schemas.reports import ResearchReport
from app.schemas.requests import ResearchRequest
from app.services.research_service import conduct_research
from app.config import get_settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("marketpulse")

app = FastAPI(title="MarketPulse", version="1.0.0")
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _safe_error(exc: Exception) -> str:
    """Expose useful diagnostics while keeping configured API keys private."""
    message = str(exc)[:500] or "No additional details supplied by provider."
    settings = get_settings()
    for secret in (settings.gemini_api_key, settings.tavily_api_key):
        if secret:
            message = message.replace(secret, "[REDACTED]")
    return f"{type(exc).__name__}: {message}"


@app.get("/")
async def home():
    """Serve the single-page research frontend."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok", "service": "marketpulse"}


@app.post("/api/research", response_model=ResearchReport)
async def research(payload: ResearchRequest):
    """Run a full research request and return the validated final report."""
    try:
        result = await conduct_research(payload.goal, payload.simulate_failure)
        return ResearchReport.model_validate(result.get("final_report", {}))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=_safe_error(exc)) from exc
    except Exception as exc:
        logger.exception("Research task failed: %s", _safe_error(exc))
        raise HTTPException(
            status_code=502,
            detail=_safe_error(exc),
        ) from exc


@app.post("/api/research/stream")
async def research_stream(payload: ResearchRequest, request: Request):
    """Stream live agent progress events as Server-Sent Events (SSE)."""
    queue: asyncio.Queue[dict] = asyncio.Queue()
    finished = asyncio.Event()

    async def publish(event_item: dict) -> None:
        await queue.put(event_item)

    async def run_agent_task() -> None:
        try:
            result = await conduct_research(
                payload.goal,
                payload.simulate_failure,
                callbacks=[publish],
            )
            await queue.put({"event": "final", "data": result.get("final_report", {})})
        except RuntimeError as exc:
            await queue.put({"event": "error", "data": {"message": _safe_error(exc)}})
        except Exception as exc:
            logger.exception("Streaming research task failed: %s", _safe_error(exc))
            await queue.put(
                {"event": "error", "data": {"message": _safe_error(exc)}}
            )
        finally:
            finished.set()

    async def event_generator():
        task = asyncio.create_task(run_agent_task())
        try:
            while not finished.is_set() or not queue.empty():
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=0.5)
                    serialized = json.dumps(item["data"], ensure_ascii=False, default=str)
                    yield f"event: {item['event']}\ndata: {serialized}\n\n"
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        task.cancel()
                        break
                    yield ": keep-alive\n\n"
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
