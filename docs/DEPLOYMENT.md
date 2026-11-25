# Deployment (prototype demo)

> **No deployment is claimed until the hosted endpoint has actually been tested.** This document
> describes *how* to deploy; the README demo link stays empty until a live endpoint is verified.
> **Do not create any paid resource without the owner's explicit approval** (ENGINEERING_STANDARDS
> §10). Prices and free-tier limits change — figures below were checked **2026-11-25**; verify
> before relying on them. Host facts live in `config/deploy.yaml`.

## What gets deployed
The Dockerised FastAPI app. On start, `entrypoint.sh` builds a demo model on the synthetic fixture
if no `artifacts/` are present, then serves:
- `POST /recommend` → top-20 with scores + metadata, interactive docs at `/docs`
- `GET /health`, `GET /ready`, `GET /metrics`
The app is stateless and its SQLite item store is read-only and rebuilt at startup, so an
**ephemeral filesystem is fine**.

## Verify locally first
```bash
docker compose up --build        # API :8000, Prometheus :9090, Grafana :3000
curl localhost:8000/health
curl -X POST localhost:8000/recommend -H 'content-type: application/json' \
  -d '{"session_events":[{"aid":3,"ts":1661200050000,"type":"clicks"}],"top_n":20}'
```

## Free-tier host options (verified 2026-11-25)

### Option A — Render (Docker web service) — recommended free path
- **Free tier:** 750 instance-hours/month per workspace; **spins down after 15 min idle**, ~1 min
  cold start; **ephemeral filesystem**; 100 GB/month bandwidth. Suitable for this stateless demo.
- **Caveat:** cold starts of ~30–60 s after idle; not for production traffic.
- Deploy: create a **Web Service** from the repo, environment **Docker**, no start command needed
  (the image has an entrypoint). Health check path `/health`.

### Option B — Hugging Face Spaces (Docker) — verify availability first
- Docs list **CPU Basic (2 vCPU, 16 GB, 50 GB non-persistent disk) as free**, **but** as of
  ~mid-2026 multiple users report the free CPU Basic / Docker SDK being **restricted to PRO** on
  new accounts, with docs and enforcement out of step. **Check your account can create a free
  Docker Space before relying on this**; it may now require HF **PRO (~$9/mo)**.
- If available: create a **Docker Space**, push this repo, expose port 8000 (set `app_port` in the
  Space README). Spaces sleep on inactivity.

### Option C — Fly.io (Docker machines)
- Usage-based; historically small free allowance, no guaranteed standing free tier now — **verify
  at fly.io/docs/about/pricing** before deploying. Good for always-on if you accept small cost.

## Recommendation
Use **Render free** for a zero-cost, reproducible Docker demo, accepting cold starts. Treat HF
Spaces free as **unverified** until you confirm your account can create a free Docker Space.

## After deploying
1. Hit `/health` and a real `/recommend` call against the **hosted** URL.
2. Only then add the link + a screenshot to `README.md` (Demo section).
3. Record the chosen host, region and any cost in `COST.md`.
4. For a real-data demo, train on OTTO locally and mount/copy `artifacts/` into the image or a
   volume so the demo serves the real model instead of the fixture model.
