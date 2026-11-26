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

## A prefix sample of the real file covers only a few hours
- **Symptom (measured):** `temporal_split` on `read_sessions_jsonl(max_sessions=100_000)` of the real
  file would give an empty train split (all sessions in the test window):

<!-- BEGIN:generated sampling_p1 -->
First 100,000 sessions (5,227,653 events): session start times span 0.254 days. With 1-day validation and 1-day test tails the split would be train 0 / val 0 / test 100,000. `temporal_split` now refuses it: `SplitError: the train split would be empty: the sample's session start times cover only 0.25 days, so every session falls in the validation or test window (val_days=1, test_days=1). A prefix of a time-ordered file is a short time window; use data.sample_mode: stride (data.session_stride) so the sample spans the whole period.`
<!-- END:generated sampling_p1 -->

- **Cause (measured):** the file is ordered by session start time (10 spot checks and the first
  100k sessions; not a full scan), so a prefix is a short time window:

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

- **Fix (ADR-016):** stride sampling (`data.sample_mode: stride`), plus errors for samples that
  cannot be split and a warning for tiny validation/test splits. The old config
  (`sample_sessions: 1_000_000`, prefix) would have failed on the real file.
- **Still unverified:** the full-run stride (time and memory) and that the whole file is ordered.

## Events after the validation boundary leaked into training
- **Symptom (measured on a stride sample of the real file):** events of train sessions at or after
  the validation (and test) boundaries were used for training:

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

- **Cause (measured):** whole sessions are assigned by start time, but sessions are long-lived;
  `train.py` fitted on all events of the train sessions. On the synthetic fixture this was
  negligible (its sessions are short), which is why it went unnoticed.
- **Fix (ADR-017):** training uses only train-session events before the validation boundary
  (`train_events`), for candidates, features, item2vec, ranker pairs and the item store. Session
  membership and `splits.lock` are unchanged. A test plants an item in late events of a train
  session and asserts it never reaches any fitted data; it fails on the old code.
- **Still unverified:** the effect on real-data metrics, which have not been computed.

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
