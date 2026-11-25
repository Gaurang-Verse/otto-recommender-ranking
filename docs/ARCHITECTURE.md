# Architecture

## System architecture
```mermaid
flowchart LR
    subgraph Offline[Offline training]
        D[OTTO sessions jsonl] --> V[Validate + temporal split]
        V --> L[(splits.lock)]
        V --> T[Train split]
        T --> P[Popularity]
        T --> C[Co-visitation]
        T --> E[item2vec + FAISS]
        P & C & E --> F[Feature builder]
        F --> R[LightGBM LambdaRank]
        R --> A[(artifacts/)]
        P & C & E --> A
    end
    subgraph Online[Online serving]
        Q[POST /recommend] --> G[Candidate pipeline]
        G --> FB[Feature builder]
        FB --> RR[Ranker]
        RR --> O[Top-20 + scores + meta]
        A -. loaded once .-> G
        A -. loaded once .-> RR
        IS[(SQLite item store)] -. metadata .-> O
    end
    O --> M[[Prometheus /metrics]]
```

## Data flow
```mermaid
flowchart TD
    raw[data/raw/*.jsonl] --> loader[read_sessions_jsonl + sampler]
    loader --> validate[schema + invariants]
    validate --> split[temporal_split by session start]
    split --> lock[freeze splits.lock sha256]
    split --> pairs[prefix / held-out label pairs]
    pairs --> feats[leakage-safe features]
    feats --> train[train rankers]
    pairs --> eval[score frozen test split]
    eval --> results[results/*.json, *.csv]
```

## Model pipeline (two stages)
```mermaid
flowchart LR
    S[Session prefix] --> S1
    subgraph S1[Stage 1 — Candidate generation]
        direction TB
        pop[Global popularity]
        cov[Item co-visitation]
        emb[item2vec → FAISS ANN]
    end
    S1 --> U[Union of candidates\n+ per-source scores]
    U --> S2[Stage 2 — LightGBM LambdaRank\n16 leakage-safe features]
    S2 --> topN[Top-20 items with scores]
```

## Repository layout
```
src/recommender/
  data/        schemas, io (jsonl), synthetic fixture, validate, temporal split
  candidates/  popularity, covisitation, embedding (item2vec), faiss_index, pipeline
  features/    build (16 leakage-safe ranking features)
  ranking/     dataset (feature/label assembly), lightgbm_ranker
  evaluation/  metrics, predictors (ablation rungs), evaluate, replay (IPS + simulated A/B)
  serving/     schemas, item_store (SQLite), service, app (FastAPI)
  monitoring/  metrics (Prometheus)
  train.py     fit + persist artefacts        cli.py  `otto` entry point
config/        default, fixture, full, deploy (hosts/prices)
scripts/       fetch_data.py, validate_data.py
tests/         unit / data / model / metrics / API / regression
dashboards/    prometheus.yml, grafana provisioning + dashboard json
results/        the ONLY source of reported numbers
```

## Key design choices
See `DECISIONS.md` (item2vec vs two-tower, FAISS exact vs IVF, SQLite vs Redis, temporal split,
two-ranker ablation, labelled replay).
