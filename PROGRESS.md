# PROGRESS.md

Dated status. "Verified" = implemented **and** tests/commands run successfully.

## 2026-11-25 — Phases 0–9 implemented & verified on the synthetic fixture; 10–12 documented
**Environment of record for these runs:** Linux authoring sandbox, Python 3.11.15, package built
and tested end-to-end. The MacBook Air M4 run is the user's; see `MAC_LOCAL_SETUP_AND_RUN.md`.

### Verified (ran successfully)
- **Phase 1 — Foundation:** repo tree, `pyproject.toml`, `uv.lock` (140 pkgs), `Makefile`,
  `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`, configs, doc set. Package
  installs editable; `faiss 1.16`, `gensim 4.4`, `lightgbm 4.7` import. ✅
- **Phase 2 — Data:** Pydantic schemas, jsonl loader/sampler, validation, synthetic fixture,
  temporal split, hashed `splits.lock`. Data tests pass. ✅
- **Phase 3 — Baselines:** popularity + co-visitation candidate generators. ✅
- **Phase 4 — Embeddings:** item2vec (gensim) + FAISS ANN retrieval. ✅
- **Phase 5 — Ranking:** leakage-safe features, LightGBM LambdaRank (core + full), MLflow hook. ✅
- **Phase 6 — Evaluation:** Recall@20/MRR@20 per type, ablation ladder, bootstrap CIs, cold-start
  & long-session slices → `results/metrics.json`, `experiment_summary.csv`, `ablation_results.csv`
  (labelled `synthetic-fixture`). ✅
- **Phase 7 — Serving:** FastAPI `/recommend` (typed) + `/health` + `/ready` + `/metrics`.
  Live `uvicorn` curl: `/recommend` returned ranked top-N (~4 ms, 80 candidates). ✅
- **Phase 8 — Experiment replay:** IPS replay + simulated A/B (labelled simulation). ✅
- **Phase 9 — Tests & monitoring:** **24 tests pass** (unit/data/model/metrics/API/regression);
  `ruff check` clean; Prometheus metrics + Grafana dashboard + provisioning. ✅

### Fixture smoke results (NOT OTTO — see EVAL.md)
Ablation weighted Recall@20: popularity 0.163 → co-visit 0.347 → +emb 0.378 → +ranker 0.487 →
+extra 0.476. Produced by `make all`.

### Documented but not executed here (need the user / external accounts)
- **Phase 10 — Deployment:** Dockerfile/compose written & linted; **not built** (no Docker daemon
  in the authoring sandbox). Free-tier hosts researched in `docs/DEPLOYMENT.md`. No deploy claimed.
- **Phase 11 — Audit:** `ruff` clean; `pip-audit` wired in CI (non-blocking).
- **Phase 12 — Release:** `MAC_LOCAL_SETUP_AND_RUN.md`, Colab notebook, ZIP bundle produced.

## Blockers / needs owner action
1. **Create the empty GitHub repo** `otto-recommender-ranking` (private) so the branch can be
   pushed. Name is available.
2. **Download the OTTO dataset** (Kaggle) and run `make all CONFIG=config/full.yaml` to replace the
   pending real-OTTO numbers in README/EVAL.
3. **Verify `docker compose up`** on the Mac.
4. **Approve a free-tier deployment** before any hosted demo is created.

## Next milestone
Push to GitHub (once repo exists) → run on real OTTO sample → fill README results table from
real `results/` → deploy demo to a free tier after approval.
