# COST.md

Compute, storage and hosting assumptions. Prices/limits change — **verify before relying on
them** (last checked 2026-11-25). Model names, prices and free-tier limits live in `config/`.

## Local (MacBook Air M4, 16 GB)
- Development, data validation, fixture experiments, feature engineering, API, Docker, tests, Git:
  **$0** (local). Whether the roughly 1M-session stride sample fits in 16 GB is **UNVERIFIED**
  until the 100k dry run measures time and memory; raise `data.session_stride` to shrink it.

## Google Colab (optional, GPU)
- Only if a workload needs GPU/memory beyond the Mac (e.g. large item2vec or a future two-tower).
  Free tier (T4) is **$0** but time-limited and not guaranteed. No paid Colab assumed.

## External APIs
- **None.** No paid inference/LLM APIs are used.

## Dataset
- OTTO via Kaggle API: **$0** (account required). Data is not stored in Git.

## Deployment (prototype demo)
- Recommended free target: **Render (Docker web service)** — **$0** on the free tier (750
  instance-hours/month, spins down after 15 min idle, ephemeral filesystem; fine for this stateless
  demo). See `config/deploy.yaml` and `docs/DEPLOYMENT.md`.
- **Hugging Face Spaces** free CPU Basic is listed as $0 but appears **PRO-gated (~$9/mo) for new
  accounts as of mid-2026** — verify before relying on it; do not assume it is free.
- Fly.io: usage-based, no guaranteed free tier now — verify.
- **No paid infrastructure will be created without the owner's explicit approval.** No charges
  have been incurred by this project to date.

## Storage
- Model artefacts (item2vec vectors, FAISS index, LightGBM boosters, SQLite item store) are small
  (MBs on the fixture; low hundreds of MB expected on a 1M-session sample). Not committed to Git.
