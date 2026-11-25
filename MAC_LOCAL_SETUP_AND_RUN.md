# MAC_LOCAL_SETUP_AND_RUN.md — Run P1 on a MacBook Air M4 (Apple Silicon)

Copy-paste commands for macOS (Apple Silicon, 16 GB). Tested toolchain: Python 3.11, `uv`.
Everything runs locally except the dataset download (Kaggle account).

---

## 1. Prerequisites
- macOS on Apple Silicon (M4). VS Code installed.
- Command Line Tools: `xcode-select --install` (if not already present).
- A Kaggle account (free) for the dataset.

## 2. Install Python 3.11 and uv
```bash
# Install uv (Astral) — the Python/venv/lock manager
curl -LsSf https://astral.sh/uv/install.sh | sh
exec $SHELL -l            # reload so `uv` is on PATH
uv python install 3.11   # fetch a managed CPython 3.11 (arm64)
uv --version
```

## 3. Install Docker Desktop (for the container demo)
Download Docker Desktop for **Apple Silicon** from docker.com, install, launch it once, and wait
until it says "Engine running". Verify:
```bash
docker --version && docker info >/dev/null && echo "docker ok"
```

## 4. Clone the repository
```bash
cd ~/code    # or wherever you keep projects
git clone https://github.com/Gaurang-Verse/otto-recommender-ranking.git
cd otto-recommender-ranking
```

## 5. Open in VS Code
```bash
code .
```
Install the Python + Ruff extensions when prompted. Select the interpreter `.venv/bin/python`
after step 6.

## 6. Create the virtual environment & install
```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
python -c "import faiss, gensim, lightgbm; print('deps ok')"
```

## 7. (Optional) Prove it works on the synthetic fixture — no download needed
```bash
make all CONFIG=config/fixture.yaml      # fixture -> split -> train -> eval
cat results/experiment_summary.csv       # labelled "synthetic-fixture"
```

## 8. Download the OTTO dataset (Kaggle)
1. Create an API token: kaggle.com → Settings → **Create New Token** → downloads `kaggle.json`.
2. Place it and secure it:
   ```bash
   mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
   uv pip install kaggle
   ```
3. Fetch the ready-to-use jsonl dataset:
   ```bash
   python -I scripts/fetch_data.py --dest data/raw --unzip
   ```
   (Alternative source — the competition files: `kaggle competitions download -c otto-recommender-system`.)

## 9. Place the dataset in the correct directory
The fetch script downloads into `data/raw/`. You need a `data/raw/train.jsonl` (and optionally
`test.jsonl`). If the archive produced differently-named files, move/rename so that
`config/full.yaml`'s `data.train_jsonl: data/raw/train.jsonl` points at the sessions file. **Do not
commit `data/raw/` — it is gitignored.**

## 10. Validate the dataset
```bash
python -I scripts/validate_data.py --path data/raw/train.jsonl --sample 100000
# expect: VALIDATION OK  with session/event/item counts
```

## 11. Prepare the temporal splits (freezes splits.lock)
```bash
otto --config config/full.yaml split
cat data/splits/splits.lock      # boundaries, counts, test sha256
```

## 12. Train the models
```bash
otto --config config/full.yaml train
# fits popularity + co-visitation + item2vec/FAISS + two LightGBM rankers; saves artifacts/
# Tip: start with a smaller sample by editing data.sample_sessions in config/full.yaml if memory is tight.
```

## 13. Run evaluation (writes results/)
```bash
otto --config config/full.yaml eval
cat results/experiment_summary.csv     # now dataset = "real-otto"
cat results/ablation_results.csv
```
Then fill the README results table from these files.

## 14. Start the API
```bash
otto --config config/full.yaml serve      # http://localhost:8000
# (fixture model instead: OTTO_CONFIG=config/fixture.yaml make api)
```

## 15. Run with Docker Compose (API + Prometheus + Grafana)
```bash
docker compose up --build
```

## 16. Access Swagger documentation
Open **http://localhost:8000/docs** — interactive API docs with a "Try it out" button.

## 17. Test recommendations
```bash
curl -X POST localhost:8000/recommend -H 'content-type: application/json' -d '{
  "session_events": [
    {"aid": 3, "ts": 1661200050000, "type": "clicks"},
    {"aid": 3, "ts": 1661200060000, "type": "carts"}
  ],
  "top_n": 20
}'
```

## 18. Access monitoring
- Prometheus: **http://localhost:9090**
- Grafana: **http://localhost:3000** (admin/admin; dashboard auto-provisioned). See
  `docs/MONITORING.md`.

## 19. Troubleshooting
| Symptom | Fix |
|--------|-----|
| `uv: command not found` | reopen the terminal, or `source ~/.zshrc`; re-run the uv install |
| `faiss`/`gensim` wheel errors | ensure the venv is **Python 3.11** (`python --version`); recreate with `uv venv --python 3.11 .venv` |
| `kaggle: 401` / forbidden | token not placed/chmod'd; re-do step 8.2; accept the dataset/competition rules on Kaggle once |
| `/recommend` returns 503 | no artefacts — run `otto --config … train` first; check `GET /ready` detail |
| `docker compose` can't connect | Docker Desktop not running; open it and wait for "Engine running" |
| Out of memory during train | lower `data.sample_sessions` in `config/full.yaml`; or use the Colab notebook (`notebooks/colab_train.ipynb`) for the heavy fit, then copy `artifacts/` back |
| Port already in use | change `--port`, or stop the other process |
| `FROZEN TEST SPLIT CHANGED` | the data or split params changed after freezing — intended guard; re-run `split` only if you meant to re-freeze |

## Minimal end-to-end (copy block)
```bash
git clone https://github.com/Gaurang-Verse/otto-recommender-ranking.git && cd otto-recommender-ranking
uv venv --python 3.11 .venv && source .venv/bin/activate && uv pip install -e ".[dev]"
make all CONFIG=config/fixture.yaml           # prove the pipeline (synthetic)
# ... download OTTO per step 8, then:
otto --config config/full.yaml split && otto --config config/full.yaml train && otto --config config/full.yaml eval
docker compose up --build                     # demo + monitoring
```
