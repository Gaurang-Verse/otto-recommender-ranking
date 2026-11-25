#!/usr/bin/env bash
set -euo pipefail

# If no trained artefacts are mounted/present, build a working demo model on the synthetic
# fixture so the API is usable out of the box. For real OTTO serving, mount a trained artifacts/
# directory and data, and this step is skipped.
if [ ! -d "${OTTO_ARTIFACTS_DIR:-artifacts}/candidates" ]; then
  echo "[entrypoint] no artefacts found — building fixture demo model..."
  otto --config "${OTTO_CONFIG:-config/fixture.yaml}" all --no-mlflow
fi

echo "[entrypoint] starting API on :8000"
exec uvicorn recommender.serving.app:app --host 0.0.0.0 --port 8000
