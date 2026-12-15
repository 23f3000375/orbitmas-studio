"""FastAPI REST & Server-Sent Events (SSE) server for OrbitMAS Studio."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from orbitmas.engine import OrbitMASEngine
from orbitmas.models import CreateRunRequest, ReplayRunRequest
from orbitmas.store import TraceStore

load_dotenv()

STATIC_DIR = Path(__file__).resolve().parent / "static"
DB_PATH = Path(os.getenv("ORBITMAS_DB_PATH", "data/orbitmas_traces.db"))

store = TraceStore(DB_PATH)
engine = OrbitMASEngine(store=store)

app = FastAPI(
    title="OrbitMAS Studio — Stateful Multi-Agent Orchestration & Trace Replay",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def serve_studio() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health_check() -> dict:
    has_live_key = bool(os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY"))
    return {
        "status": "ok",
        "service": "orbitmas-studio",
        "live_llm_configured": has_live_key,
        "db_path": str(DB_PATH),
    }


@app.post("/api/runs")
def create_run(req: CreateRunRequest) -> dict:
    record = engine.execute_workflow(
        task=req.task,
        scenario_mode=req.scenario_mode,
        budget=req.budget,
        use_live_llm=req.use_live_llm,
    )
    return record.model_dump(mode="json")


@app.post("/api/runs/stream")
def stream_run(req: CreateRunRequest) -> StreamingResponse:
    """Execute workflow and stream typed Server-Sent Events (SSE) for real-time UI visualization."""
    events: list[tuple[str, dict]] = []

    def capture(event_type: str, payload: dict) -> None:
        events.append((event_type, payload))

    record = engine.execute_workflow(
        task=req.task,
        scenario_mode=req.scenario_mode,
        budget=req.budget,
        use_live_llm=req.use_live_llm,
        on_event=capture,
    )

    def event_generator() -> Iterator[str]:
        for ev_type, data in events:
            yield f"event: {ev_type}\ndata: {json.dumps(data)}\n\n"
        yield f"event: final_record\ndata: {record.model_dump_json()}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/runs")
def list_runs(limit: int = 20) -> dict:
    return {"runs": store.list_runs(limit=limit)}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict:
    record = store.get_run(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    return record.model_dump(mode="json")


@app.post("/api/runs/{run_id}/replay")
def replay_run(run_id: str, req: ReplayRunRequest) -> dict:
    try:
        replayed = engine.replay_from_checkpoint(
            source_run_id=run_id,
            from_node=req.from_node,
            override_scenario_mode=req.override_scenario_mode,
            budget_override=req.budget_override,
        )
        return replayed.model_dump(mode="json")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
