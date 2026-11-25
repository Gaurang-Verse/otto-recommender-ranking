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

## Known limitations
- **One retailer, no live traffic.** This is an engineering study, not a leaderboard result and
  not a production system. Strong public Kaggle OTTO solutions exist and are more accurate.
- **Experiment replay is a simulation.** No logged propensities exist in OTTO, so the IPS replay
  rests on an *assumed* popularity logging policy; the A/B is a random offline split. Both are
  directional, clearly labelled, and must not be read as online results.
- **Fixture `+extra features` slightly underperforms `+ranker`** (−0.011 weighted Recall@20). On
  the tiny synthetic fixture the extra behavioural/recency features overfit; on the larger real
  sample they are expected to help. We report the measured result rather than hiding it.
- **Cold-start is hard.** Cold-start sessions (≤2 events) score well below average — expected,
  since co-visitation and embedding signals are thin with little history.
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
