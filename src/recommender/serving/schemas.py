"""Typed request/response models for the serving API (Pydantic v2)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from recommender.data.schemas import Event


class RecommendRequest(BaseModel):
    session_events: list[Event] = Field(
        ..., min_length=1, description="Ordered events observed in the session."
    )
    top_n: int = Field(20, ge=1, le=100, description="Number of items to return.")


class ItemMeta(BaseModel):
    n_events: int | None = None
    popularity: float | None = None


class Recommendation(BaseModel):
    aid: int
    score: float
    sources: list[str]
    meta: ItemMeta | None = None


class RecommendResponse(BaseModel):
    recommendations: list[Recommendation]
    model_version: str
    n_candidates: int
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    version: str


class ReadyResponse(BaseModel):
    ready: bool
    detail: str
