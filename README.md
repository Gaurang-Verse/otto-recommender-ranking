# OTTO Two-Stage E-commerce Recommender & Ranking System

A two-stage session-based recommender built on the [OTTO](https://github.com/otto-de/recsys-dataset)
e-commerce dataset: **candidate generation** (popularity, item co-visitation, item2vec + FAISS ANN)
followed by a **LightGBM learning-to-rank** stage, served behind a typed FastAPI `/recommend`
endpoint with Prometheus monitoring.

> **Status: prototype / engineering study.** This is not a production system and not a Kaggle
> leaderboard claim. Strong public OTTO solutions exist; the goal here is a reproducible,
> evaluated, documented ML-engineering pipeline. See [Honest limits](#limitations).

---

## Results

> ⏳ **Headline results against the real OTTO sample are PENDING** — they will be filled in from
> `results/` only after the pipeline is run on the real dataset (see
> [MAC_LOCAL_SETUP_AND_RUN.md](MAC_LOCAL_SETUP_AND_RUN.md)). Every number in this table must trace
> to a file in `results/`. No numbers are invented.
>
> The repository currently ships with a **synthetic-fixture smoke evaluation** (tiny generated data)
> to prove the pipeline runs end-to-end. Those numbers are in `results/metrics.json` and are clearly
> labelled `"dataset": "synthetic-fixture"`. They are **not** OTTO results and must never be quoted
> as such.

| Stage (ablation rung)              | Recall@20 | MRR@20 | Source file |
|------------------------------------|-----------|--------|-------------|
| Popularity baseline                | _pending_ | _pending_ | `results/metrics.json` |
| + Co-visitation                    | _pending_ | _pending_ | `results/metrics.json` |
| + Embeddings (item2vec+FAISS)      | _pending_ | _pending_ | `results/metrics.json` |
| + LightGBM ranker                  | _pending_ | _pending_ | `results/metrics.json` |
| + Extra features                   | _pending_ | _pending_ | `results/ablation_results.csv` |

---

## Problem statement

Given the events so far in a shopping session (`clicks`, `carts`, `orders` on article ids),
recommend the **top-20 items** the shopper is most likely to interact with next. This is the OTTO
multi-objective session-based recommendation task.

## Architecture

```
session events ──► Stage 1: Candidate Generation ──► Stage 2: Ranking ──► top-20
                   • global popularity               • LightGBM LambdaRank
                   • item co-visitation              • leakage-safe features
                   • item2vec + FAISS ANN            • per-candidate scores
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the architecture, data-flow and model-pipeline
diagrams.

## Technology stack

Python 3.11 · uv · pandas/numpy · gensim (item2vec) · FAISS · LightGBM · scikit-learn ·
FastAPI/Pydantic · MLflow · Prometheus/Grafana · Docker/Compose · GitHub Actions · Ruff · pytest.

## Dataset & licence

- **OTTO Recommender Dataset** — ~12.9M train sessions, ~216M events, 1.86M items; `.jsonl`.
- **Dataset licence:** CC BY 4.0. **Code licence of the OTTO repo:** MIT. See [DECISIONS.md](DECISIONS.md).
- The dataset is **not redistributed** here. Fetch it yourself with `scripts/fetch_data.py`
  (Kaggle account required). A small **synthetic fixture** (`data/fixtures/`) ships for tests/CI.

## Quickstart (synthetic fixture — no download needed)

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
make fixture        # generate synthetic sessions
make split          # temporal split + splits.lock
make train          # baselines + embeddings + ranker (on fixture)
make eval           # writes results/ (labelled synthetic-fixture)
make api            # serve FastAPI on :8000  → open /docs
```

Full OTTO run, Docker, monitoring and troubleshooting: see
[MAC_LOCAL_SETUP_AND_RUN.md](MAC_LOCAL_SETUP_AND_RUN.md).

## API example

```bash
curl -X POST localhost:8000/recommend -H 'content-type: application/json' -d '{
  "session_events": [
    {"aid": 3, "ts": 1661200050000, "type": "clicks"},
    {"aid": 3, "ts": 1661200060000, "type": "carts"}
  ],
  "top_n": 20
}'
```

Returns top-20 items with ranking scores, candidate source and metadata. Health: `GET /health`,
readiness: `GET /ready`, metrics: `GET /metrics`.

## Repository layout

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Core code lives in `src/recommender/`
(`data/`, `features/`, `candidates/`, `ranking/`, `evaluation/`, `serving/`, `monitoring/`).

## Evaluation

Recall@20 and MRR@20 per event type, cold-start and long-session slices, a one-component-at-a-time
ablation ladder, and bootstrap confidence intervals. Methodology: [EVAL.md](EVAL.md).

## Docker

```bash
docker compose up --build        # API + Prometheus + Grafana
```

## Limitations

One retailer, no live traffic. Strong public Kaggle solutions exist, so this is framed as an
engineering study, **not** a leaderboard result. The experiment-replay A/B is a **labelled offline
simulation**, not a real online experiment. See [FAILURES.md](FAILURES.md) and [EVAL.md](EVAL.md).

## Demo

⏳ Deployment is documented in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md); a hosted demo link will be
added here only once the endpoint is live and tested. No deployment is claimed until verified.

## Documentation

[EVAL.md](EVAL.md) · [FAILURES.md](FAILURES.md) · [DECISIONS.md](DECISIONS.md) ·
[COST.md](COST.md) · [PROJECT_PLAN.md](PROJECT_PLAN.md) · [PROGRESS.md](PROGRESS.md) ·
[MAC_LOCAL_SETUP_AND_RUN.md](MAC_LOCAL_SETUP_AND_RUN.md) · [ENGINEERING_STANDARDS.md](ENGINEERING_STANDARDS.md)

## Licence

Code: MIT. The OTTO dataset retains its own CC BY 4.0 licence and is not included in this repo.
