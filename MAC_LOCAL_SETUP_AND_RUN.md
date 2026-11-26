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

# Apple Silicon only: make faiss, LightGBM and scikit-learn share ONE OpenMP runtime
brew install libomp
make fix-openmp          # links the .venv libomp copies to Homebrew's; prints each change
make check-openmp        # expect: "OK: exactly one libomp loaded"
```
Run `make fix-openmp` **again after any venv reinstall** (a reinstall restores the bundled
copies). Why this is needed: see [OpenMP troubleshooting](#openmp-troubleshooting-apple-silicon).

## 7. (Optional) Prove it works on the synthetic fixture — no download needed
```bash
make all CONFIG=config/fixture.yaml      # fixture -> split -> train -> eval
cat results/experiment_summary.csv       # labelled "synthetic-fixture"
```

## 8. Download the OTTO dataset (Kaggle)
1. Install the Kaggle client (the `data` extra pins `kaggle>=1.8` and `six`):
   ```bash
   uv pip install -e ".[data]"
   ```
2. Authenticate with **one** of the current methods (never paste a token into a chat or commit it):
   - `kaggle auth login` (interactive)
   - `export KAGGLE_API_TOKEN=<token>` (create the token at kaggle.com → Settings → API)
   - put the token alone in `~/.kaggle/access_token`, then `chmod 600 ~/.kaggle/access_token`
   - legacy: `~/.kaggle/kaggle.json` (`chmod 600`), or `KAGGLE_USERNAME` + `KAGGLE_KEY`

   The new-style tokens need **kaggle CLI >= 1.8.0**. If `import kaggle` fails with
   `No module named 'six'`: `uv pip install six` (observed with kaggle 2.2.5, which imports `six`
   without declaring it). `scripts/fetch_data.py` prints the real exception and these options.
3. Fetch the ready-to-use jsonl dataset. By default this downloads **only the train file**
   (`otto-recsys-train.jsonl`, large) and creates the symlink `data/raw/train.jsonl` to it
   (`--file all` fetches the whole dataset):
   ```bash
   python -I scripts/fetch_data.py --dest data/raw --unzip
   ```
   (Alternative source — the competition files: `kaggle competitions download -c otto-recommender-system`.)

## 9. Place the dataset in the correct directory
The configs read `data/raw/train.jsonl`. If the download left `data/raw/otto-recsys-train.jsonl`
and the fetch script did not create the link, create it yourself:
```bash
ln -s otto-recsys-train.jsonl data/raw/train.jsonl    # run inside data/raw/, or use full paths
ls -l data/raw/                                       # train.jsonl -> otto-recsys-train.jsonl
```
**Do not commit `data/raw/`: it is gitignored.**

## 10. Validate and profile the dataset
```bash
python -I scripts/validate_data.py --path data/raw/train.jsonl --sample 100000   # schema check only (first 100,000 sessions); time order and the split are measured by profile_otto_order.py and measure_split_leakage.py
# expect: VALIDATION OK  with session/event/item counts
python -I scripts/profile_otto_order.py --path data/raw/train.jsonl --count-lines
# writes results/real/data_profile.json: 10 spot checks of start/end times, the start-time range of
# the first 100k sessions, a non-decreasing flag, the session count and the suggested strides.
# It stores only ids, timestamps and counts. It reads the whole file once to count lines.
```
The profile is the evidence that the file is ordered by session start time (spot checks and the
first 100k sessions only, **not a full scan**) and why the real-data configs use **stride**
sampling: a prefix of the file spans only a few hours and cannot be split into train/val/test.
`scripts/measure_split_leakage.py --path data/raw/train.jsonl` (read-only, writes no lock) records
the evidence in `results/real/split_measurement.json`.

## 11. Real-data runs: where the outputs go
Real runs write to their **own** directories, so they can never overwrite the synthetic-fixture
files:

| Run | Config | Splits lock | Artefacts | Results |
|---|---|---|---|---|
| 100k-session trial | `config/dryrun.yaml` | `data/splits/real_dryrun/` | `artifacts/real_dryrun/` | `results/real_dryrun/` |
| Full run | `config/full.yaml` | `data/splits/real/` | `artifacts/real/` | `results/real/` |
| Synthetic fixture | `config/fixture.yaml` | `data/splits/` | `artifacts/` | `results/` |

`real_dryrun/` directories are gitignored. `data/splits/real/splits.lock` and `results/real/` are
small evidence files and may be committed.

## 12. Run the 100k-session trial first
```bash
make real-dryrun        # checks data/raw/train.jsonl exists, then: otto --config config/dryrun.yaml all
cat artifacts/real_dryrun/timings.json   # Word2Vec fit time + workers: the first real-data timing
cat results/real_dryrun/experiment_summary.csv   # dataset = "real-otto"
```
Equivalent step by step: `otto --config config/dryrun.yaml split | train | eval`.
The dry run reads the whole file once (stride 129 keeps a session iff `session_id % 129 == 0`,
about 100,000 sessions spread over the whole period); `data.sample_mode: stride` is set in
`config/dryrun.yaml`. The log shows sessions and events kept, lines scanned and seconds.
`word2vec_workers` is 1 by default (reproducible, slower). Setting
`candidates.embedding.workers: 4` in a config is faster but **not reproducible** (ADR-013). Decide
after reading the measured time in `timings.json`.

## 13. Full run and evaluation
```bash
make real-full          # otto --config config/full.yaml all   (writes only the *_real paths above)
cat results/real/experiment_summary.csv
cat results/real/ablation_results.csv
cat data/splits/real/splits.lock        # boundaries, counts, test sha256
```
Then fill the README results table from `results/real/`. Tip: if memory is tight, raise
`data.session_stride` in a copy of `config/full.yaml` (a larger stride keeps fewer sessions).

`make clean` removes fixture and dry-run outputs only. `make clean-real` deletes real-data
outputs and `mlruns/` and asks you to type `DELETE-REAL` first.

### MLflow UI
Tracking uses a SQLite database (MLflow 3 no longer accepts the old file store):
```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db     # then open http://127.0.0.1:5000
```

## 14. Start the API
```bash
otto --config config/full.yaml serve      # http://localhost:8000
# (real model instead: OTTO_CONFIG=config/full.yaml make api; fixture: OTTO_CONFIG=config/fixture.yaml)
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
| `Segmentation fault` (address `0x580`, in `libomp.dylib`) during LightGBM `Dataset` construction | Several OpenMP runtimes in one process. Run `make check-openmp`; if it reports more than one, run `make fix-openmp`. Details below. Do **not** use `KMP_DUPLICATE_LIB_OK`. |
| `kaggle` import / auth error | see step 8: the script prints the real exception and the current auth options |
| `MlflowException … filesystem tracking backend … maintenance mode` | an old `file:./mlruns` URI; the repo now uses `sqlite:///mlruns/mlflow.db` (ADR-012). Do not set `MLFLOW_ALLOW_FILE_STORE` |
| Out of memory during train | raise `data.session_stride` in a copy of `config/full.yaml` (fewer sessions); or use the Colab notebook (`notebooks/colab_train.ipynb`) for the heavy fit, then copy `artifacts/` back |
| Port already in use | change `--port`, or stop the other process |
| `SplitError: the train split would be empty …` / `… cannot be split` | the sample covers too few days (a prefix of the real file spans hours): use `data.sample_mode: stride` with `data.session_stride` (see steps 10 and 12) |
| `FROZEN TEST SPLIT CHANGED` | the data or split params changed after freezing — intended guard; re-run `split` only if you meant to re-freeze |

## OpenMP troubleshooting (Apple Silicon)
- **Symptom:** a segmentation fault (address `0x580`) inside `libomp.dylib` while LightGBM builds a
  `Dataset` (`LGBM_DatasetCreateFromMat`); typically from `make test`, `otto train` or
  `tests/test_ranker.py`.
- **Cause (measured):** `faiss-cpu`, `scikit-learn` and LightGBM each use a different
  `libomp.dylib`, so three OpenMP runtimes are loaded in one Python process. That the extra
  runtimes cause the **crash** itself is the working diagnosis (a crash report supplied by the
  owner); the crash has not been reproduced on demand, so "the single runtime prevents it" is
  **UNVERIFIED**. What is verified: after the fix exactly one runtime is loaded and the tests pass.
- **Fix:** `brew install libomp`, then `make fix-openmp` (= `scripts/fix_macos_openmp.sh`): each
  `libomp*.dylib` inside this repo's `.venv` is backed up as `<name>.orig` and replaced by a symlink
  to Homebrew's libomp. It is idempotent and only touches this repo's `.venv`.
- **Check:** `make check-openmp` lists the distinct libomp paths loaded in one process (expect 1).
- **Undo:** `scripts/fix_macos_openmp.sh --undo` restores the `.orig` files. `--dry-run` shows what
  would change.
- **Re-run it after any venv reinstall** (`uv venv`, `uv pip install`, `uv sync`): the reinstall
  puts the bundled copies back.
- **Fallback if you cannot link:** cap threads. `OTTO_OMP_THREADS=1 make test`, or
  `runtime.omp_threads: 1` in the config. This is a workaround (slower, single-threaded), off by
  default.

## Minimal end-to-end (copy block)
```bash
git clone https://github.com/Gaurang-Verse/otto-recommender-ranking.git && cd otto-recommender-ranking
uv venv --python 3.11 .venv && source .venv/bin/activate && uv pip install -e ".[dev,data]"
brew install libomp && make fix-openmp && make check-openmp   # Apple Silicon: one OpenMP runtime
make all CONFIG=config/fixture.yaml           # prove the pipeline (synthetic)
# ... download OTTO per step 8, then:
make real-dryrun                              # 100k-session trial -> results/real_dryrun/
make real-full                                # full run -> results/real/
docker compose up --build                     # demo + monitoring
```
