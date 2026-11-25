# DECISIONS.md

Short ADR-style entries: choice · alternatives · reason.

## ADR-001 — Dataset licence & redistribution
- **Choice:** Treat the OTTO dataset as **CC BY 4.0** (data) with the OTTO repo code under **MIT**;
  do **not** redistribute the data. Provide `scripts/fetch_data.py` (Kaggle API) instead.
- **Alternatives:** vendor a sample into the repo (rejected — redistribution/licence risk).
- **Reason:** CC BY 4.0 is confirmed by Papers with Code and the P1 brief; redistribution is
  avoided per ENGINEERING_STANDARDS §1.4. Provenance checksums recorded on fetch.

## ADR-002 — Documented sample size
- **Choice:** Default `sample_sessions: 1_000_000` (configurable in `config/`), taken in file
  order (OTTO files are time-ordered → deterministic, time-consistent sample).
- **Alternatives:** full 12.9M sessions (memory/runtime heavy on a 16 GB Mac); random sample
  (breaks temporal ordering).
- **Reason:** 1M sessions fits the brief; adjust only after measuring memory/runtime. File-order
  sampling preserves the temporal split's validity.

## ADR-003 — Temporal split, not random
- **Choice:** Assign whole sessions to train/val/test by session **start time**; freeze the test
  membership hash in `data/splits/splits.lock` before tuning.
- **Alternatives:** random split (rejected — leakage of future behaviour); official OTTO test-week
  labels (not verified, so we build our own split per the brief).
- **Reason:** Session recommendation is inherently temporal; random splitting leaks the future.

## ADR-004 — item2vec over two-tower
- **Choice:** Use **item2vec** (gensim skip-gram over session item sequences) for embedding
  candidates; keep two-tower out of scope.
- **Alternatives:** two-tower (user/item encoders).
- **Reason:** On a single retailer's session logs with no rich user/item side features and a
  16 GB Mac (GPU only via Colab), item2vec gives strong item-item retrieval at a fraction of the
  engineering/compute cost. A two-tower model is justified only when side features + GPU training
  are available — the brief explicitly says not to add complexity for its own sake. The field is
  configurable (`candidates.embedding.model`) so two-tower can be added later behind the same
  interface.

## ADR-005 — FAISS exact vs IVF
- **Choice:** `IndexFlatIP` (exact inner product on L2-normalised vectors ≈ cosine) by default;
  switch to `IndexIVFFlat` when `faiss.nlist > 0` and the catalogue is large.
- **Alternatives:** always-IVF (needless approximation error on small catalogues).
- **Reason:** OTTO's ~1.86M items benefit from IVF at full scale, but exact search is faster and
  loss-free on samples. One config flag selects the regime.

## ADR-006 — SQLite item store, not Redis
- **Choice:** SQLite item feature store for serving metadata (per spec: Redis only if measured
  performance justifies it).
- **Alternatives:** Redis (extra moving part, not yet justified).
- **Reason:** Single-node prototype; SQLite reads are ample for a demo. Documented in COST.md.

## ADR-007 — Two rankers for a clean ablation rung
- **Choice:** Train `ranker_core` (candidate-source features only) and `ranker_full` (all
  features) so the ablation ladder has a clean one-component `+ranker` → `+extra_features` step.
- **Alternatives:** single ranker (no clean "extra features" delta).
- **Reason:** Each ablation rung must add exactly one component (ENGINEERING_STANDARDS §5).

## ADR-008 — Experiment replay is a labelled simulation
- **Choice:** Provide IPS-style replay (assumed popularity logging policy) + a simulated A/B, both
  explicitly labelled as offline simulation.
- **Alternatives:** present as a real A/B (rejected — dishonest; no live traffic/propensities).
- **Reason:** The OTTO dataset has no logged propensities and no online traffic. Honesty rule
  (ENGINEERING_STANDARDS §1.6). Directional only.

## ADR-009 — Python 3.11 (not 3.13)
- **Choice:** Target and pin Python 3.11.
- **Reason:** Best wheel coverage for `faiss-cpu`, `gensim`, `lightgbm` and matches the shared
  stack. `uv` manages the 3.11 toolchain on the Mac.
