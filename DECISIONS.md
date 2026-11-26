# DECISIONS.md

Short ADR-style entries: choice · alternatives · reason.

## ADR-001 — Dataset licence & redistribution
- **Choice:** Treat the OTTO dataset as **CC BY 4.0** (data) with the OTTO repo code under **MIT**;
  do **not** redistribute the data. Provide `scripts/fetch_data.py` (Kaggle API) instead.
- **Alternatives:** vendor a sample into the repo (rejected — redistribution/licence risk).
- **Reason:** CC BY 4.0 is confirmed by Papers with Code and the P1 brief; redistribution is
  avoided per ENGINEERING_STANDARDS §1.4. Provenance checksums recorded on fetch.

## ADR-002 — Documented sample size and file order
- **Choice (amended by ADR-016):** the sample is configurable in `config/`. The original default,
  the first `sample_sessions: 1_000_000` sessions in file order, is **only valid for the synthetic
  fixture**; on OTTO it is wrong (see below), so the real-data configs use stride sampling.
- **Alternatives:** full 12.9M sessions (memory/runtime heavy on a 16 GB Mac); random sample
  (breaks temporal ordering); a prefix (a short time window, rejected on OTTO).
- **Verified, with limits:** the OTTO file is ordered by **session start time**. Evidence
  (`results/real/data_profile.json`, produced by `scripts/profile_otto_order.py`): 10 byte-offset
  spot checks plus the first 100,000 sessions. This is **NOT a full scan** of the file.

<!-- BEGIN:generated profile -->
| Position in file | Session id | First event (UTC) | Last event (UTC) | Events |
|---|---|---|---|---|
| 0% | 0 | 2022-07-31T22:00:00Z | 2022-08-28T11:09:43Z | 276 |
| 10% | 489965 | 2022-08-01T11:22:33Z | 2022-08-21T12:32:57Z | 16 |
| 20% | 1141389 | 2022-08-01T20:09:45Z | 2022-08-08T13:45:05Z | 6 |
| 30% | 1914898 | 2022-08-02T17:52:22Z | 2022-08-27T12:23:58Z | 15 |
| 40% | 2867943 | 2022-08-03T19:07:10Z | 2022-08-06T21:45:56Z | 15 |
| 50% | 4000429 | 2022-08-05T13:28:53Z | 2022-08-05T13:32:52Z | 2 |
| 60% | 5239430 | 2022-08-07T18:23:52Z | 2022-08-07T20:09:26Z | 3 |
| 70% | 6718585 | 2022-08-11T05:10:47Z | 2022-08-12T06:08:51Z | 6 |
| 80% | 8513556 | 2022-08-14T17:51:55Z | 2022-08-25T09:18:02Z | 3 |
| 90% | 10529858 | 2022-08-20T10:24:02Z | 2022-08-24T18:07:13Z | 2 |

Verified by 10 byte-offset spot checks and the first 100,000 sessions. NOT a full scan of the file. Spot-check session start times non-decreasing: True. First 100,000 sessions: start times 2022-07-31T22:00:00Z to 2022-08-01T04:05:11Z (0.254 days), non-decreasing: True. Total sessions (lines): 12,899,779; suggested strides: 129 (about 100,000 sessions), 13 (about 1,000,000 sessions).
<!-- END:generated profile -->

- **Consequence:** because sessions are long-lived and the file is ordered by start time, a
  *prefix* of N sessions is a short time window and must not be used on OTTO. `read_sessions_jsonl`
  and `temporal_split` say so (ADR-016).
- **Still unverified:** that the order holds across the whole file (only samples were checked).
  `scripts/validate_data.py` does not test ordering; the profile script is the evidence.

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
  metrics on every run (the `train_rows` of runs A1 to A3 differ; see the table in EVAL.md).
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

## ADR-016 — Stride sampling for real OTTO data
- **Context:** the first 100k sessions of the file are not a usable sample:

<!-- BEGIN:generated sampling_p1 -->
First 100,000 sessions (5,227,653 events): session start times span 0.254 days. With 1-day validation and 1-day test tails the split would be train 0 / val 0 / test 100,000. `temporal_split` now refuses it: `SplitError: the train split would be empty: the sample's session start times cover only 0.25 days, so every session falls in the validation or test window (val_days=1, test_days=1). A prefix of a time-ordered file is a short time window; use data.sample_mode: stride (data.session_stride) so the sample spans the whole period.`
<!-- END:generated sampling_p1 -->

- **Choice:** `data.sample_mode: prefix | stride` (default `prefix`, so the fixture is unchanged)
  and `data.session_stride: k`. Stride mode keeps a session iff `session_id % k == 0`: deterministic
  and spanning the whole period. The reader works on bytes, takes the session id from the start of
  each line without JSON-parsing it and parses only kept lines with orjson; it logs sessions and
  events kept, lines scanned and seconds. `config/dryrun.yaml` uses stride 129 (about 100,000
  sessions), `config/full.yaml` stride 13 (about 1,000,000 sessions), both from the line count in
  `results/real/data_profile.json`. **The full-run stride is UNTESTED until the 100k dry run
  measures time and memory.**
- **Safety:** `temporal_split` raises `SplitError` if the train split would be empty or if the
  sample's start-time span is not larger than `val_days + test_days + 1` days (and says to use
  stride mode); it warns when validation or test has fewer than 1,000 sessions.
- **Trade-off:** a stride-k sample keeps about 1/k of the sessions, so co-visitation, popularity
  and item2vec signals are **sparser than a dense time window**, and the metrics are **not
  comparable with leaderboard numbers**. Each kept session keeps all its events.
- **Recorded:** `metrics.json` has `sample.sample_mode`, `session_stride`, `sessions` and `events`
  actually used.
- **UNVERIFIED:** reader time and memory on the full file (nothing but the 100k stride was
  measured); whether session ids are spread evenly in time.

## ADR-017 — Clip training events at the validation boundary
- **Context:** sessions are assigned whole by start time, but OTTO sessions are long-lived, so a
  train session can have events after the boundaries. Before the fix all of them entered training:

<!-- BEGIN:generated leakage_p2 -->
| Stride sample (session id % 129 == 0) | Value |
|---|---|
| Sessions / events | 99,999 / 1,671,572 |
| Start-time span | 27.999 days |
| Split (train / val / test sessions) | 95,995 / 1,827 / 2,177 |
| Events of train sessions before the fix | 1,639,556 |
| ... with ts >= val boundary | 102,359 (6.243%) |
| ... with ts >= test boundary | 56,315 (3.435%) |
| Train sessions with an event >= val boundary | 13,325 of 95,995 |
| Train sessions with an event >= test boundary | 8,218 of 95,995 |
| Train events after clipping (ADR-017) | 1,537,197 |
<!-- END:generated leakage_p2 -->

- **Choice:** `train_events(df, splits)` in `data/split.py` returns the events of train sessions
  with `ts < val_boundary_ts`. It is used for every fit: popularity, co-visitation and item2vec
  candidates, features, ranker training pairs (sessions with fewer than 2 events after clipping are
  skipped) and the item store. Validation and test sessions are never used to fit; validation is
  used only to early-stop the LightGBM rankers.
- **Session membership is unchanged**, so `splits.lock` still verifies without re-freezing
  (tested on the fixture).
- **Consequence:** the fixture results changed; the earlier fixture numbers are superseded (EVAL.md).
- **UNVERIFIED:** the effect on real-data metrics (not run). Validation sessions' labels may include
  events after the test boundary; this only affects early stopping, not the test split.

