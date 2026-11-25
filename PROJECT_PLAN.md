# PROJECT_PLAN.md — P1 Two-Stage Recommender

## Problem, users, success metric (set before modelling)
- **Problem:** given a shopping session's events (clicks/carts/orders on article ids), recommend
  the top-20 items the shopper will interact with next.
- **Users:** e-commerce / marketplace recommendation & ranking teams (engineering study).
- **Success metric (chosen before modelling):** Recall@20 and MRR@20 per event type, with an
  OTTO-weighted combined Recall@20 (0.10·clicks + 0.30·carts + 0.60·orders). Reported with
  bootstrap CIs on a frozen temporal test split.

## Scope
Two-stage recommender: Stage 1 candidate generation (popularity, co-visitation, item2vec+FAISS),
Stage 2 LightGBM LambdaRank, served via FastAPI `/recommend`, with offline experiment replay,
Prometheus/Grafana monitoring, Docker, CI, and a documented deployment path.

## Phases & acceptance criteria
| Phase | Deliverable | Acceptance |
|------|-------------|-----------|
| 0 | Spec/dataset/GitHub recon | Licence + file layout documented; blockers listed |
| 1 | Repo foundation | Tree, `pyproject`, `uv.lock`, Make/Docker/CI, doc skeletons |
| 2 | Data + temporal split | Loader, Pydantic schema, validation, `splits.lock` (hashed) |
| 3 | Baselines | Popularity + co-visitation candidate generators |
| 4 | Embeddings | item2vec + FAISS ANN retrieval |
| 5 | Ranker | Leakage-safe features + LightGBM LambdaRank + MLflow |
| 6 | Evaluation | Recall/MRR per type, ablation ladder, bootstrap CIs, slices → `results/` |
| 7 | Serving | FastAPI `/recommend` + `/health` + `/ready` + `/metrics` (typed) |
| 8 | Experiment replay | IPS-style replay + simulated A/B (labelled simulation) |
| 9 | Tests & monitoring | unit/data/model/API/regression tests; Prometheus + Grafana |
| 10 | Deployment | Dockerised; documented free-tier host; **no paid deploy without approval** |
| 11 | Audit | ruff clean, `pip-audit`, reproducibility recorded |
| 12 | Release | ZIP bundle, `MAC_LOCAL_SETUP_AND_RUN.md`, Colab notebook |

## Minimum viable publish point
Sample + split, both baselines, co-visit + ranker, `/recommend` in Docker, README results table
(filled from real-OTTO `results/`).

## Definition of done
The 12-item end-to-end checklist in `ENGINEERING_STANDARDS.md` §2 plus the P1 acceptance criteria.
Headline (real-OTTO) numbers remain **pending** until the pipeline is run on the real sample.
