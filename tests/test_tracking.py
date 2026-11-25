"""The SQLite tracking backend is created and usable without MLFLOW_ALLOW_FILE_STORE."""

from __future__ import annotations

from pathlib import Path

import pytest

from recommender.tracking import ensure_tracking_backend


def test_non_sqlite_uri_is_noop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ensure_tracking_backend("file:./mlruns")
    assert not (tmp_path / "mlruns").exists()


def test_sqlite_backend_logs_one_run(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    uri = "sqlite:///mlruns/mlflow.db"

    ensure_tracking_backend(uri)
    assert (tmp_path / "mlruns").is_dir()

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("test-tracking")
    with mlflow.start_run(run_name="t"):
        mlflow.log_param("p", 1)
        mlflow.log_metric("m", 0.5)

    assert Path(tmp_path / "mlruns" / "mlflow.db").exists()
