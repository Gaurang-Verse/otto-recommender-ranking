"""Typed schemas for OTTO events and sessions (Pydantic v2).

OTTO raw line format (one JSON object per line)::

    {"session": 42, "events": [{"aid": 3, "ts": 1661200050000, "type": "clicks"}, ...]}

Event ``type`` is one of ``clicks``, ``carts``, ``orders``. ``ts`` is epoch milliseconds.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

EventType = Literal["clicks", "carts", "orders"]
EVENT_TYPES: tuple[EventType, ...] = ("clicks", "carts", "orders")
# Multi-objective weights used by OTTO for the competition score (documented, not invented).
EVENT_WEIGHTS: dict[str, float] = {"clicks": 0.10, "carts": 0.30, "orders": 0.60}


class Event(BaseModel):
    """A single interaction event within a session."""

    aid: int = Field(..., ge=0, description="Article (item) id.")
    ts: int = Field(..., ge=0, description="Event timestamp, epoch milliseconds.")
    type: EventType = Field(..., description="Interaction type.")


class Session(BaseModel):
    """A session: an ordered list of events sharing a session id."""

    session: int = Field(..., ge=0)
    events: list[Event] = Field(..., min_length=1)

    @field_validator("events")
    @classmethod
    def _non_empty(cls, v: list[Event]) -> list[Event]:
        if not v:
            raise ValueError("session must contain at least one event")
        return v
