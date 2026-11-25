.PHONY: help install fixture validate split train eval all api docker-up docker-down lint fmt test audit clean fix-openmp check-openmp real-dryrun real-full clean-real

CONFIG ?= config/fixture.yaml
PY ?= .venv/bin/python
OTTO ?= .venv/bin/otto

help:
	@echo "Targets:"
	@echo "  install     create .venv (py3.11) and install the package + dev deps"
	@echo "  fixture     generate the synthetic fixture jsonl"
	@echo "  validate    schema-validate the configured dataset (CONFIG=...)"
	@echo "  split       temporal split + freeze data/splits/splits.lock"
	@echo "  train       fit candidates + rankers, save artefacts"
	@echo "  eval        score the frozen test split, write results/"
	@echo "  all         fixture -> split -> train -> eval (on the fixture by default)"
	@echo "  api         run the FastAPI app on :8000"
	@echo "  docker-up   docker compose up --build (API + Prometheus + Grafana)"
	@echo "  lint fmt    ruff check / ruff format"
	@echo "  test        run pytest"
	@echo "  audit       pip-audit dependency scan"
	@echo "  real-dryrun 100k-session trial on real OTTO (needs data/raw/train.jsonl; not part of all/CI)"
	@echo "  real-full   full real-OTTO run, config/full.yaml (needs data/raw/train.jsonl; not part of all/CI)"
	@echo "  clean       remove fixture + dry-run outputs (never real-data outputs)"
	@echo "  clean-real  DELETE real-data outputs and mlruns (asks you to type DELETE-REAL)"
	@echo "  fix-openmp  macOS arm64: link the venv to ONE Homebrew libomp (re-run after venv reinstall)"
	@echo "  check-openmp  macOS: list the libomp runtimes loaded in one process (expect 1)"

install:
	uv venv --python 3.11 .venv
	. .venv/bin/activate && uv pip install -e ".[dev]"

fixture:
	$(OTTO) --config $(CONFIG) fixture --sessions 5000

validate:
	$(OTTO) --config $(CONFIG) validate

split:
	$(OTTO) --config $(CONFIG) split

train:
	$(OTTO) --config $(CONFIG) train

eval:
	$(OTTO) --config $(CONFIG) eval

all:
	$(OTTO) --config $(CONFIG) all

api:
	$(OTTO) --config $(CONFIG) serve --host 0.0.0.0 --port 8000

docker-up:
	docker compose up --build

docker-down:
	docker compose down

lint:
	$(PY) -m ruff check src tests scripts

fmt:
	$(PY) -m ruff format src tests scripts

test:
	$(PY) -m pytest

audit:
	$(PY) -m pip_audit || true

fix-openmp:
	scripts/fix_macos_openmp.sh

check-openmp:
	$(PY) scripts/check_openmp.py

RAW_TRAIN ?= data/raw/train.jsonl

real-dryrun:
	@test -f $(RAW_TRAIN) || { echo "missing $(RAW_TRAIN): download the OTTO data first (python scripts/fetch_data.py, see MAC_LOCAL_SETUP_AND_RUN.md)"; exit 1; }
	$(OTTO) --config config/dryrun.yaml all

real-full:
	@test -f $(RAW_TRAIN) || { echo "missing $(RAW_TRAIN): download the OTTO data first (python scripts/fetch_data.py, see MAC_LOCAL_SETUP_AND_RUN.md)"; exit 1; }
	$(OTTO) --config config/full.yaml all

# Removes FIXTURE and DRY-RUN outputs only. It never touches artifacts/real, results/real,
# data/splits/real or mlruns (real-run history): use `make clean-real` for those.
clean:
	find artifacts -mindepth 1 -maxdepth 1 -not -name real -exec rm -rf {} + 2>/dev/null || true
	rm -rf results/real_dryrun data/splits/real_dryrun
	rm -f results/*.json results/*.csv
	rm -rf .pytest_cache .ruff_cache

# DESTRUCTIVE: deletes real-data outputs and the MLflow history. Asks for a typed word first.
clean-real:
	@printf "This deletes artifacts/real, results/real, data/splits/real and mlruns/.\nType DELETE-REAL to continue: "; \
	read answer; \
	if [ "$$answer" = "DELETE-REAL" ]; then \
		rm -rf artifacts/real results/real data/splits/real mlruns && echo "deleted"; \
	else echo "aborted, nothing deleted"; exit 1; fi
