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
- **ASSUMPTION (not a fact; UNVERIFIED):** that the OTTO jsonl is time-ordered, so that "the first
  N sessions in file order" is a time-consistent sample. It has not been checked against the real
  file. `scripts/validate_data.py` is meant to be run on the real file, but **today it does not
  test time ordering** (it checks schema, nulls, duplicates, ranges and event types only), so
  running it would not verify this. If the file is not time-ordered the sample is not
  time-consistent and the temporal split's boundaries would be computed on a biased subset.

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
- **Caveat:** the "strong retrieval" and cost statements above are design rationale, not measured
  results. On the synthetic fixture the embeddings rung shows no gain distinguishable from
  co-visitation (see EVAL.md); real data decides.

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

## ADR-010 — Single-threaded OpenMP on macOS — SUPERSEDED by ADR-011
- **Status:** superseded before it was published. Kept as the record of the first workaround; the
  unconditional macOS thread cap described below no longer exists (it is opt-in, see ADR-011).
- **Context:** on Apple Silicon, LightGBM, faiss-cpu and scikit-learn load three separate
  `libomp.dylib` copies, and multi-threaded LightGBM then segfaults (see FAILURES.md).
- **Decision:** on `sys.platform == "darwin"` only, set `OMP_NUM_THREADS=1` (if unset) in
  `recommender/__init__.py` before numpy/lightgbm/faiss import, cap faiss with
  `omp_set_num_threads(runtime.omp_threads)`, and default LightGBM `n_jobs` to that value. Config
  keys: `runtime.omp_threads` (default 1) and `ranking.lightgbm.n_jobs` (`null` = platform default;
  an explicit value wins). Linux/CI/Docker keep `n_jobs=4` and library defaults.
- **Rejected:** `KMP_DUPLICATE_LIB_OK=TRUE` (documented as unsafe; the output of this project is
  metrics, so a silent wrong-result risk is unacceptable).
- **Consequence:** slower training on macOS than multi-threaded. A regression test
  (`tests/test_openmp_subprocess.py`) runs the faiss-then-LightGBM sequence in a subprocess.

## ADR-011 — One OpenMP runtime on macOS; thread caps are opt-in
- **Context:** on Apple Silicon, `faiss-cpu`, `scikit-learn` and LightGBM load three different
  `libomp.dylib` copies (measured with `vmmap`: three distinct paths and SHA-256 values), and a
  segfault (address `0x580`, in `libomp.dylib`, during LightGBM `Dataset` construction) was
  reported. The diagnosis "multiple OpenMP runtimes in one process" is the working hypothesis.
- **Choice:** make the venv use a single runtime. `scripts/fix_macos_openmp.sh` (`make fix-openmp`)
  backs up each `.venv` `libomp*.dylib` as `.orig` and symlinks it to Homebrew's libomp; it is
  idempotent, supports `--dry-run` and `--undo`, and refuses outside macOS arm64.
  `scripts/check_openmp.py` (`make check-openmp`) lists the distinct runtimes in one process.
  A thread cap (faiss threads, LightGBM `n_jobs`, `OMP_NUM_THREADS`) is **opt-in**:
  `runtime.omp_threads` in the config or the `OTTO_OMP_THREADS` env var. By default nothing is
  capped and LightGBM keeps `n_jobs=4` on every platform.
- **Measured:** one libomp path after the fix, three before; `tests/test_ranker.py` and
  `tests/test_openmp_subprocess.py` 5/5 passes each with default threading (committed-code copy with
  `n_jobs=4`, no cap).
- **UNVERIFIED:** that the single runtime *prevents* the crash. The crash was never reproduced on
  demand here (the earlier workaround was already active when first tested), so there is no control.
- **Rejected:** `KMP_DUPLICATE_LIB_OK=TRUE` (hides the problem, can give silently wrong results;
  this project's output is metrics). An unconditional single-thread cap (ADR-010): needlessly slow
  now that one runtime is loaded.
- **Consequence:** the symlinks live in `.venv`; any reinstall removes them, so
  `make fix-openmp` must be re-run after one. Linux, CI and Docker are unaffected.

## ADR-012 — MLflow SQLite tracking backend
- **Context:** MLflow 3.18.0 raises an exception for the file store (`file:./mlruns`) ("maintenance
  mode"); `make all` failed after training because of it.
- **Choice:** `mlflow.tracking_uri: sqlite:///mlruns/mlflow.db`. `recommender/tracking.py`
  (`ensure_tracking_backend`) creates the database's parent directory for `sqlite:///` URIs and does
  nothing otherwise; train and eval both call it. `pyproject.toml` floor raised to `mlflow>=3.9`.
- **Measured (scratch venvs, same script, SQLAlchemy as resolved on 2026-11-25):** the SQLite URI
  works on MLflow 3.9.0, 3.10.0, 3.14.0 and 3.18.0. It **fails** on 3.0.0, 3.6.0, 3.8.0 and on 2.x
  with the newest SQLAlchemy (2.1.9; `ImportError: FallbackAsyncAdaptedQueuePool`). It works on 2.14.3
  and 2.22.5 only with `sqlalchemy<2.1` (2.14 also needs `setuptools<81`). Hence the 3.9 floor. 3.0.0
  still accepts the file store, so the maintenance-mode exception is newer than that.
- **Not changed:** the CI workflow installs with `uv pip install -e ".[dev]"` and so ignores
  `uv.lock` (it resolves the newest allowed versions). With `tests/test_tracking.py` CI now
  exercises MLflow. Installing from the lock is a possible later change (see PROGRESS.md).
- **Consequence:** old `./mlruns` file-store runs are not read. The UI command is
  `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.

## ADR-013 — Deterministic item2vec training; speed trade-off
- **Context:** the same seed gave different training-row counts and different embedding-dependent
  metrics on every run (`train_rows` 309,361 / 309,286 / 308,890 in one set of runs).
- **Measured cause:** gensim `Word2Vec` `workers>1`. With `workers=1`, three runs and three
  `PYTHONHASHSEED` values gave identical `train_rows` and identical metrics, and LightGBM
  `n_jobs=1` versus the default 4 made no difference. Evidence: `results/repro_experiment.jsonl`.
- **Rejected:** a custom `hashfxn` (e.g. CRC32). In gensim 4.4.0 `Word2Vec` initialises weights
  from a seeded generator (`resize_vectors(seed=...)`); `hashfxn` only feeds a deprecated function,
  and runs with and without it were identical. The temporary code was removed.
- **Choice:** `candidates.embedding.workers: 1` in `config/default.yaml`, so fixture **and**
  real-data runs inherit it. A config may set `workers>1` for speed; results are then **not
  reproducible** run to run.
- **Measured cost:** Word2Vec fit 48.8 s at `workers=1` versus 18.0 s at `workers=4` on a
  1,600,810-event synthetic benchmark (about 2.7x). On the 5,000-session fixture the difference is
  not measurable.
- **UNVERIFIED:** the cost on real OTTO data (extrapolation is not evidence). Each run now writes
  `artifacts/<run>/timings.json` (fit seconds, workers, train sessions and events), so the 100k dry
  run measures it. The real-data `workers` choice stays the owner's decision.

## ADR-014 — `results/` files are byte-identical across identical runs
- **Choice:** `metrics.json` no longer has a `generated_at` timestamp (it was the only difference
  between two otherwise identical runs). Git history records when results were produced. Wall-clock
  timings are written to `artifacts/<run>/timings.json`, never to `results/`.
- **Check:** `make fixture && make all` twice; the SHA-256 of every file in `results/` matched.
  Measured on one machine (macOS arm64, Python 3.11.9); other platforms are UNVERIFIED.
- **Docs:** the tables in `EVAL.md`/`PROGRESS.md` are generated by `scripts/render_eval_tables.py`
  and verified by `scripts/check_docs_numbers.py` (also a pytest).

## ADR-015 — Separate real and synthetic outputs
- **Choice:** `config/full.yaml` writes to `data/splits/real/`, `artifacts/real/`, `results/real/`;
  `config/dryrun.yaml` (100k sessions) to the matching `*_real_dryrun` paths; the fixture keeps
  `data/splits/`, `artifacts/`, `results/`. `evaluation.results_dir` is read by `otto eval`, and
  `metrics.json` records `sample_sessions`.
- **Tracked:** `data/splits/real/splits.lock` and `results/real/` (small evidence). **Ignored:** the
  dry-run directories and `artifacts/`.
- **Guard:** `tests/test_config_isolation.py` fails if a real output dir equals or contains a
  synthetic one, or is nested inside one without a `real*` name. (The real dirs are nested
  subdirectories, e.g. `results/real/`, so "not inside" is read as "not a synthetic file location".)
- **`make clean`** removes fixture and dry-run outputs only; `make clean-real` deletes real-data
  outputs and `mlruns/` after a typed confirmation (`DELETE-REAL`). `make real-dryrun` and
  `make real-full` check that `data/raw/train.jsonl` exists and are not part of `make all` or CI.

