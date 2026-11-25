"""Prometheus metrics for recommendation serving.

Exposed series (see dashboards/ and docs/MONITORING.md for meanings):

* ``otto_recommend_requests_total`` — request count.
* ``otto_recommend_errors_total`` — failed requests.
* ``otto_recommend_empty_total`` — requests that returned zero items.
* ``otto_invalid_events_total`` — rejected/invalid input events (data-quality signal).
* ``otto_recommend_latency_seconds`` — end-to-end latency histogram (gives p50/p95 in Grafana).
* ``otto_stage_latency_seconds{stage=...}`` — per-stage latency (candidates vs ranking).
* ``otto_recommended_items_total`` — how often an item is recommended (popularity-drift signal,
  coarse: tracks the top served items).
"""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

_LAT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)

REQUESTS = Counter("otto_recommend_requests_total", "Total /recommend requests.")
ERRORS = Counter("otto_recommend_errors_total", "Failed /recommend requests.")
EMPTY = Counter("otto_recommend_empty_total", "Requests returning zero recommendations.")
INVALID_EVENTS = Counter("otto_invalid_events_total", "Invalid/rejected input events.")
LATENCY = Histogram(
    "otto_recommend_latency_seconds", "End-to-end recommend latency.", buckets=_LAT_BUCKETS
)
STAGE_LATENCY = Histogram(
    "otto_stage_latency_seconds", "Per-stage latency.", ["stage"], buckets=_LAT_BUCKETS
)
RECOMMENDED_ITEMS = Counter(
    "otto_recommended_items_total", "Count of times an item is recommended.", ["aid"]
)


def render_latest() -> tuple[bytes, str]:
    """Return (payload, content_type) for the /metrics endpoint."""
    return generate_latest(), CONTENT_TYPE_LATEST
