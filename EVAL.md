# EVAL.md — Evaluation methodology & results

## Metrics
- **Recall@20** per event type (clicks/carts/orders), OTTO definition:
  `recall = |pred@20 ∩ labels| / min(20, |labels|)`, aggregated as
  `Σ hits / Σ min(20, |labels|)` over sessions that have a label of that type.
- **MRR@20** per event type: mean reciprocal rank of the first hit.
- **OTTO-weighted Recall@20** = 0.10·clicks + 0.30·carts + 0.60·orders.
- **Bootstrap 95% CIs** on every headline recall (resampling sessions, `n=bootstrap_samples`).

## Split & protocol
- **Temporal, leakage-safe.** Whole sessions are assigned to train/val/test by their **start
  time** (day-sized validation and test tails). No random splitting.
- **Frozen test split.** `data/splits/splits.lock` stores the split boundaries, per-split counts
  and a SHA-256 hash of the sorted test session ids. The hash is frozen **before** tuning;
  `verify_lock` aborts training/eval if the test membership ever changes.
- **Per-session prediction task.** For each eval session, the events are cut into a prefix (fed to
  the model) and a hidden suffix; labels are the suffix aids per event type (OTTO-style next-item
  prediction). Sessions with <2 events are skipped.
- **Candidate models fit on TRAIN only.** The ranker trains on prefix→suffix pairs derived from
  TRAIN/VAL sessions; the TEST split is scored once.

## Ablation ladder (one component per rung)
`popularity → + co-visitation → + embeddings (item2vec+FAISS) → + ranker → + extra features`

## Slices
- **Cold-start:** prefix length ≤ `cold_start_max_events`.
- **Long-session:** original session length ≥ `long_session_min_events`.

## Experiment replay (labelled simulation)
- **Simulated A/B:** sessions randomly split into control (popularity) and treatment (ranker);
  OTTO-weighted reward per arm with a bootstrap CI on the lift.
- **IPS replay:** inverse-propensity rejection-sampling replay under an *assumed* popularity
  logging policy. **Not a real online experiment** — there is no live traffic or logged
  propensity in OTTO. Directional only.

---

## Results — ⚠️ SYNTHETIC FIXTURE (pipeline smoke test, NOT OTTO)

> The numbers below are produced by `make all` on the **synthetic fixture** (`data/fixtures/`),
> not the OTTO dataset. They exist only to prove the pipeline runs end-to-end and that each
> ablation rung behaves sanely. `results/metrics.json` carries `"dataset": "synthetic-fixture"`.
> **Real-OTTO numbers are pending** and will replace this section once `make all CONFIG=config/full.yaml`
> is run on the downloaded data. Do not quote these as OTTO results.

Fixture split: train 3928 / val 533 / test 539 (505 evaluable test sessions). Source:
`results/experiment_summary.csv`, `results/ablation_results.csv`.

| Rung | Recall@20 (weighted) | clicks | carts | orders |
|------|----------------------|--------|-------|--------|
| popularity        | 0.163 | 0.184 | 0.178 | 0.152 |
| + co-visitation   | 0.347 | 0.333 | 0.349 | 0.348 |
| + embeddings      | 0.378 | 0.360 | 0.402 | 0.370 |
| + ranker          | 0.487 | 0.427 | 0.438 | 0.522 |
| + extra features  | 0.476 | 0.431 | 0.444 | 0.500 |

Example bootstrap CI (full model, clicks): point 0.431, 95% CI [0.409, 0.458], n=496.
Simulated A/B lift (ranker vs popularity): +0.067, 95% CI [0.042, 0.094] — labelled simulation.
Slices: cold-start n=137; long-session n=221 (weighted Recall@20 ≈ 0.479).

**Reading of the fixture ladder:** co-visitation is the dominant signal over popularity;
embeddings add a little; the ranker gives the largest single jump. On this tiny fixture the
`+extra features` rung slightly *overfits* relative to `+ranker` (−0.011 weighted) — an honest
result; the extra behavioural features are expected to help more on the larger, noisier real
dataset. See FAILURES.md.

## Reproducibility
Seeds are set across `random`/`numpy`; LightGBM uses a fixed `random_state`. Minor nondeterminism
can arise from threaded word2vec/LightGBM; the frozen split and committed `uv.lock` bound this.
Run metadata (python, platform, LightGBM params, feature names) is stored in `results/metrics.json`.
