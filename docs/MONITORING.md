# Monitoring

The API exposes Prometheus metrics at `GET /metrics`. `docker compose up` also starts Prometheus
(scrapes the API every 15 s) and Grafana (auto-provisioned with the dashboard in
`dashboards/otto_dashboard.json`).

## Metrics and their meaning
| Metric | Type | Meaning |
|--------|------|---------|
| `otto_recommend_requests_total` | counter | total `/recommend` requests |
| `otto_recommend_errors_total` | counter | failed requests (exception in handler) |
| `otto_recommend_empty_total` | counter | requests returning **zero** items (empty-rec rate) |
| `otto_invalid_events_total` | counter | rejected/invalid input events (data-quality signal) |
| `otto_recommend_latency_seconds` | histogram | end-to-end latency (gives **p50/p95** in Grafana) |
| `otto_stage_latency_seconds{stage}` | histogram | per-stage latency: `candidates` vs `ranking` |
| `otto_recommended_items_total{aid}` | counter | how often each item is served (popularity-drift signal) |

## Derived signals the spec asks for
- **Recommendation latency, p50 & p95:** `histogram_quantile(0.5|0.95, …_latency_seconds_bucket)`.
- **Error rate:** `rate(otto_recommend_errors_total[5m])`.
- **Empty-recommendation rate:** `rate(otto_recommend_empty_total[5m])`.
- **Popularity drift / recommendation distribution:** `topk(…, rate(otto_recommended_items_total[5m]))`.
- **Input data quality:** `otto_invalid_events_total` and Pydantic 422s at the edge.

## Accessing the dashboards
- Grafana: http://localhost:3000 (anonymous viewer enabled; admin/admin).
- Prometheus: http://localhost:9090 (try the queries above).

## Testing monitoring (controlled conditions)
Drive traffic and watch the panels move:
```bash
for i in $(seq 1 200); do
  curl -s -X POST localhost:8000/recommend -H 'content-type: application/json' \
    -d '{"session_events":[{"aid":'$((RANDOM%500))',"ts":1661200050000,"type":"clicks"}]}' >/dev/null
done
```
Send an empty-candidate session (unseen item) to exercise `otto_recommend_empty_total`, and an
invalid event to exercise the 422 / data-quality path. Document whether each panel reacted.

## Drift check (offline)
`otto_recommended_items_total` top-k is a coarse live popularity-drift signal. For an offline
train-vs-serve item-distribution drift check, compare served item frequencies against the training
popularity distribution recorded in the SQLite item store.
