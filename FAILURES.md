# FAILURES.md — What failed, what's limited, what to watch

Honest record of bugs hit, failure modes and known limitations.

## Bugs hit during development (and fixes)
- **Ranker feature-name mismatch.** The core-feature ranker was trained on 8 columns but handed
  all 16 feature names → LightGBM `ValueError: Length of feature_name(16) and num_feature(8)`.
  Fixed by giving each ranker its own `feature_names` (core subset vs full).
- **Editable install failed on missing README.** `hatchling` requires `README.md` to exist before
  the package builds; writing the README first resolved it.
- **Temporal split starved training on a dense fixture.** With short inter-session gaps the
  day-sized test/val tails captured most sessions, leaving too few to train. Fixed for the fixture
  by enlarging it; on real OTTO (4 weeks) the tails are a small fraction and this does not occur.

## macOS (Apple Silicon): LightGBM segfault with mixed OpenMP runtimes
- **Symptom (as reported):** a macOS crash report shows `SIGSEGV` at address `0x580` inside
  `libomp.dylib` while LightGBM builds a Dataset (`LGBM_DatasetCreateFromMat`). An earlier session
  recorded `make test` and `otto all` crashing (exit 2 and 139) and a minimal faiss-then-LightGBM
  repro crashing 5/5. **Not reproduced in the later session**: the single-thread workaround was
  already active when it started, so no crash was observed there.
- **Cause: hypothesis, partly measured.** *Measured:* `vmmap` on a process that imported faiss,
  lightgbm and scikit-learn shows three different `libomp.dylib` files (the `faiss` and `sklearn`
  copies inside `.venv` and Homebrew's, which `lib_lightgbm.dylib` links via `@rpath`), with three
  different SHA-256 values. *Hypothesis:* that this multiplicity is what crashes LightGBM (a worker
  thread of one runtime entering another's uninitialised state). The crash report is supplied by the
  owner; it was not reproduced on demand.
- **Fix (ADR-011):** `make fix-openmp` makes the venv use Homebrew's single libomp (backups kept as
  `.orig`; `--undo` restores). Thread caps remain as an opt-in (`runtime.omp_threads` or
  `OTTO_OMP_THREADS`). `KMP_DUPLICATE_LIB_OK` is deliberately not used.
- **Measured after the fix:** one libomp path; `tests/test_ranker.py` and
  `tests/test_openmp_subprocess.py` 5/5 passes each with default threading; the committed code
  (LightGBM `n_jobs=4`, no cap) also passed 5/5 on the ranker tests and 5/5 on the faiss-then-LightGBM
  sequence with the fix in place.
- **Still unverified:** that the single runtime *prevents* the crash (no control crash was
  reproduced); behaviour on other Macs or after a Homebrew libomp upgrade; the new subprocess test on
  Linux. **Re-run `make fix-openmp` after any venv reinstall**, which restores the bundled copies.

## MLflow file store in maintenance mode
- **Symptom (measured):** `make all` trained both rankers and then failed in `mlflow.set_experiment`
  with `MlflowException: The filesystem tracking backend (e.g., './mlruns') is in maintenance mode`,
  on MLflow 3.18.0. Evaluation never ran.
- **Cause (measured):** `mlflow.tracking_uri` was `file:./mlruns`, which this MLflow refuses.
- **Fix (ADR-012):** a SQLite backend (`sqlite:///mlruns/mlflow.db`) with a shared helper that
  creates the directory; `pyproject.toml` floor raised to `mlflow>=3.9`.
- **A second finding while testing it (measured):** the SQLite URI fails on MLflow 2.x and on 3.0.0,
  3.6.0 and 3.8.0 when SQLAlchemy is 2.1.x (`ImportError: FallbackAsyncAdaptedQueuePool`), and 2.14
  needs `setuptools<81`. So the old floor (`mlflow>=2.14`) would have broken a fresh install.
- **Why CI did not catch it (measured from the workflow):** CI installs without `uv.lock` and the
  tests used `mlflow_log=False`. `tests/test_tracking.py` now exercises MLflow in CI.
- **Still unverified:** MLflow versions other than the ones listed in ADR-012.

## Fixture results were not reproducible, and the docs quoted stale numbers
- **Symptom (measured):** the same seed gave different training-row counts and different scores on
  the embedding-dependent rungs on every run; the ordering of `+ ranker` and `+ extra features`
  flipped between runs. See the table in [EVAL.md](EVAL.md#reproducibility) (source:
  `results/repro_experiment.jsonl`).
- **Cause (measured):** gensim `Word2Vec` with `workers>1`. With `workers=1` the runs are identical;
  `PYTHONHASHSEED` and LightGBM `n_jobs` made no difference. The earlier text calling this
  "minor nondeterminism" was wrong.
- **Fix (ADR-013, ADR-014):** `workers: 1` by default; `metrics.json` no longer carries a timestamp,
  so repeated runs give byte-identical `results/` files (checked by SHA-256 over two runs).
- **Stale numbers:** EVAL.md and PROGRESS.md quoted numbers from the earlier Linux runs, and
  statements about which rung is better were based on them. They are now generated from `results/`
  and checked (`scripts/check_docs_numbers.py`).
- **Trade-off:** `workers=1` is slower (about 2.7x on a synthetic benchmark). The cost on real
  OTTO data is **unverified** until the 100k dry run records it in `artifacts/real_dryrun/timings.json`.
- **Still unverified:** reproducibility on another platform or Python build.

## Known limitations
- **One retailer, no live traffic.** This is an engineering study, not a leaderboard result and
  not a production system. Strong public Kaggle OTTO solutions exist and are more accurate.
- **Experiment replay is a simulation.** No logged propensities exist in OTTO, so the IPS replay
  rests on an *assumed* popularity logging policy; the A/B is a random offline split. Both are
  directional, clearly labelled, and must not be read as online results.
- **Fixture `+ ranker` versus `+ extra features` is not a finding.** On the synthetic fixture the
  two are close relative to their confidence intervals and their order flipped between
  non-reproducible runs, so nothing is claimed about which is better. Whether the extra features
  help can only be judged on real data. See [EVAL.md](EVAL.md).
- **Slices are small and synthetic.** The cold-start and long-session slices contain few sessions
  from a generated dataset; no conclusion about either on real data is drawn. See
  [EVAL.md](EVAL.md) for how they compare with the full test set on the fixture.
- **Docker build not verified in the authoring sandbox.** The Dockerfile/compose are written and
  linted but were not built here (no Docker daemon); verify on the Mac via `docker compose up`.
- **No real-OTTO numbers yet.** Headline metrics are pending the Kaggle download + a full run.

## Failure modes to monitor in serving
- **Empty recommendations** when a session contains only unseen items → tracked by
  `otto_recommend_empty_total`; the service backfills with popularity in the ablation predictors,
  and the ranked path can still return ranked candidates if any source fires.
- **Latency spikes** on very long sessions (co-visitation aggregates over recent items) → tracked
  by `otto_stage_latency_seconds{stage="candidates"}`.
- **Popularity drift** → coarse signal via `otto_recommended_items_total` top-k.
