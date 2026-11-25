"""FastAPI application exposing the recommender.

Endpoints:
* ``POST /recommend`` — top-N recommendations for a session (typed request/response).
* ``GET  /health``    — liveness.
* ``GET  /ready``     — readiness (models loaded).
* ``GET  /metrics``   — Prometheus exposition.

The model is loaded once at startup. If artefacts are missing the app still starts (so health
checks pass) but ``/recommend`` returns 503 until models are available.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response

from recommender import __version__
from recommender.config import load_config
from recommender.logging import get_logger
from recommender.monitoring import metrics as M
from recommender.serving.schemas import (
    HealthResponse,
    ReadyResponse,
    RecommendRequest,
    RecommendResponse,
)
from recommender.serving.service import RecommenderService

log = get_logger(__name__)

_STATE: dict = {"service": None, "error": None}


def _load_service() -> None:
    cfg_path = os.environ.get("OTTO_CONFIG", "config/fixture.yaml")
    try:
        cfg = load_config(cfg_path)
        artifacts_dir = os.environ.get("OTTO_ARTIFACTS_DIR", cfg["serving"]["artifacts_dir"])
        if not Path(artifacts_dir, "candidates").exists():
            _STATE["error"] = f"artefacts not found in {artifacts_dir}; run training first"
            return
        _STATE["service"] = RecommenderService.load(artifacts_dir, cfg)
        _STATE["error"] = None
    except Exception as exc:  # noqa: BLE001 — surface as readiness detail, don't crash startup
        _STATE["error"] = f"{type(exc).__name__}: {exc}"
        log.warning("service_load_failed", error=_STATE["error"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_service()
    yield


app = FastAPI(title="OTTO Two-Stage Recommender", version=__version__, lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


@app.get("/ready", response_model=ReadyResponse)
def ready() -> ReadyResponse:
    if _STATE["service"] is not None:
        return ReadyResponse(ready=True, detail="models loaded")
    return ReadyResponse(ready=False, detail=_STATE["error"] or "not loaded")


@app.get("/metrics")
def metrics() -> Response:
    payload, content_type = M.render_latest()
    return Response(content=payload, media_type=content_type)


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest) -> RecommendResponse:
    service: RecommenderService | None = _STATE["service"]
    if service is None:
        raise HTTPException(status_code=503, detail=_STATE["error"] or "service not ready")
    events = [e.model_dump() for e in req.session_events]
    result = service.recommend(events, top_n=req.top_n)
    return RecommendResponse(**result)
