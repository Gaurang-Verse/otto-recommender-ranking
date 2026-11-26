"""Command-line entry point: ``otto <command>``.

Commands (run in order for a full build):

    otto fixture      generate the synthetic fixture jsonl
    otto validate     load + schema-validate the configured dataset
    otto split        temporal split + freeze data/splits/splits.lock
    otto train        fit candidates + rankers, save artefacts
    otto eval         score the frozen test split, write results/
    otto all          fixture (if needed) -> split -> train -> eval
    otto serve        run the FastAPI app with uvicorn
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from recommender.config import load_config
from recommender.data.io import read_sessions_jsonl, write_sessions_jsonl
from recommender.data.split import freeze_splits, load_lock, temporal_split, verify_lock
from recommender.data.synthetic import generate_fixture
from recommender.data.validate import validate_events
from recommender.logging import get_logger
from recommender.seed import set_seed

log = get_logger("otto.cli")


def _cfg(args) -> dict:
    cfg = load_config(args.config)
    cfg["_config_name"] = args.config
    set_seed(cfg.get("seed", 42))
    return cfg


def _dataset_label(cfg: dict) -> str:
    return "synthetic-fixture" if "fixtures/" in cfg["data"]["train_jsonl"] else "real-otto"


def _load_data(cfg: dict) -> pd.DataFrame:
    path = cfg["data"]["train_jsonl"]
    d = cfg["data"]
    return read_sessions_jsonl(
        path,
        max_sessions=d.get("sample_sessions"),
        sample_mode=d.get("sample_mode", "prefix"),
        session_stride=d.get("session_stride"),
    )


def cmd_fixture(args) -> None:
    cfg = _cfg(args)
    out = Path(cfg["data"]["train_jsonl"])
    df = generate_fixture(n_sessions=args.sessions, seed=cfg.get("seed", 42))
    n = write_sessions_jsonl(df, out)
    log.info("fixture_written", path=str(out), sessions=n, events=len(df))


def cmd_validate(args) -> None:
    cfg = _cfg(args)
    df = _load_data(cfg)
    report = validate_events(df, raise_on_error=False)
    print(report.as_dict())
    if not report.ok:
        raise SystemExit(1)


def cmd_split(args) -> None:
    cfg = _cfg(args)
    df = _load_data(cfg)
    validate_events(df)
    splits = temporal_split(df, cfg["data"]["val_days"], cfg["data"]["test_days"])
    lock_path = Path(cfg["data"]["splits_dir"]) / "splits.lock"
    freeze_splits(splits, lock_path, cfg["_config_name"], cfg.get("seed", 42))
    log.info("split_done", **splits.counts(), lock=str(lock_path))


def cmd_train(args) -> None:
    from recommender.train import fit_and_save

    cfg = _cfg(args)
    df = _load_data(cfg)
    splits = temporal_split(df, cfg["data"]["val_days"], cfg["data"]["test_days"])
    lock_path = Path(cfg["data"]["splits_dir"]) / "splits.lock"
    if lock_path.exists():
        verify_lock(splits, lock_path)
    fit_and_save(df, cfg, splits, cfg["serving"]["artifacts_dir"], mlflow_log=not args.no_mlflow)


def cmd_eval(args) -> None:
    from recommender.evaluation.evaluate import evaluate_from_artifacts

    cfg = _cfg(args)
    df = _load_data(cfg)
    splits = temporal_split(df, cfg["data"]["val_days"], cfg["data"]["test_days"])
    lock_path = Path(cfg["data"]["splits_dir"]) / "splits.lock"
    if lock_path.exists():
        verify_lock(splits, lock_path)
        lock_payload = load_lock(lock_path)
    else:
        lock_payload = {}
    evaluate_from_artifacts(
        df,
        cfg,
        splits,
        lock_payload,
        artifacts_dir=cfg["serving"]["artifacts_dir"],
        results_dir=cfg["evaluation"]["results_dir"],
        dataset_label=_dataset_label(cfg),
        mlflow_log=not args.no_mlflow,
    )


def cmd_all(args) -> None:
    cfg = load_config(args.config)
    if "fixtures/" in cfg["data"]["train_jsonl"] and not Path(cfg["data"]["train_jsonl"]).exists():
        cmd_fixture(args)
    cmd_split(args)
    cmd_train(args)
    cmd_eval(args)


def cmd_serve(args) -> None:
    import os

    import uvicorn

    os.environ.setdefault("OTTO_CONFIG", args.config)
    uvicorn.run("recommender.serving.app:app", host=args.host, port=args.port, reload=False)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="otto", description="OTTO two-stage recommender CLI")
    p.add_argument("--config", default="config/fixture.yaml", help="path to a config YAML")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("fixture", help="generate synthetic fixture")
    sp.add_argument("--sessions", type=int, default=5000)
    sp.set_defaults(func=cmd_fixture)

    sub.add_parser("validate", help="validate dataset").set_defaults(func=cmd_validate)
    sub.add_parser("split", help="temporal split + lock").set_defaults(func=cmd_split)

    sp = sub.add_parser("train", help="fit candidates + rankers")
    sp.add_argument("--no-mlflow", action="store_true")
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("eval", help="score test split, write results/")
    sp.add_argument("--no-mlflow", action="store_true")
    sp.set_defaults(func=cmd_eval)

    sp = sub.add_parser("all", help="fixture -> split -> train -> eval")
    sp.add_argument("--sessions", type=int, default=5000)
    sp.add_argument("--no-mlflow", action="store_true")
    sp.set_defaults(func=cmd_all)

    sp = sub.add_parser("serve", help="run FastAPI with uvicorn")
    sp.add_argument("--host", default="0.0.0.0")
    sp.add_argument("--port", type=int, default=8000)
    sp.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
