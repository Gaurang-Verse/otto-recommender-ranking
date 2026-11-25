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

clean:
	rm -rf artifacts mlruns results/*.json results/*.csv .pytest_cache .ruff_cache
