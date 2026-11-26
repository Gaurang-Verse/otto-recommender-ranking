"""scripts/fetch_data.py error messages: informative, and never leak a credential."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("fetch_data", Path("scripts/fetch_data.py"))
fetch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch)

SECRET = "KGAT_super-secret-token-value-123"


@pytest.fixture(autouse=True)
def _no_token_file(monkeypatch, tmp_path):
    monkeypatch.setattr(fetch, "TOKEN_FILE", tmp_path / "access_token")  # absent by default


def test_message_does_not_leak_env_token(monkeypatch):
    monkeypatch.setenv("KAGGLE_API_TOKEN", SECRET)
    msg = fetch.describe_import_failure(OSError(f"401 Unauthorized for token {SECRET}"))
    assert SECRET not in msg
    assert "OSError" in msg and "401 Unauthorized" in msg  # real type and message are kept


def test_message_does_not_leak_legacy_key(monkeypatch):
    monkeypatch.setenv("KAGGLE_KEY", SECRET)
    assert SECRET not in fetch.describe_import_failure(RuntimeError(f"bad key {SECRET}"))


def test_message_does_not_leak_token_file(tmp_path, monkeypatch):
    token_file = tmp_path / "access_token"
    token_file.write_text(SECRET + "\n")
    monkeypatch.setattr(fetch, "TOKEN_FILE", token_file)
    assert SECRET not in fetch.describe_import_failure(ValueError(f"cannot use {SECRET}"))


def test_six_hint():
    exc = ModuleNotFoundError("No module named 'six'", name="six")
    msg = fetch.describe_import_failure(exc)
    assert "ModuleNotFoundError" in msg and "uv pip install six" in msg


def test_auth_options_listed_for_other_errors():
    msg = fetch.describe_import_failure(OSError("could not authenticate"))
    for option in ("kaggle auth login", "KAGGLE_API_TOKEN", "access_token", "kaggle.json", "1.8.0"):
        assert option in msg


def test_default_command_downloads_only_the_train_file(tmp_path):
    cmd = fetch.build_command(tmp_path, fetch.DEFAULT_FILE, unzip=True)
    assert cmd[:4] == ["kaggle", "datasets", "download", "-d"]
    assert cmd[cmd.index("-f") + 1] == "otto-recsys-train.jsonl"
    assert "--unzip" in cmd
    assert "-f" not in fetch.build_command(tmp_path, "all", unzip=False)  # whole dataset


def test_train_symlink_is_created_only_when_missing(tmp_path):
    (tmp_path / fetch.DEFAULT_FILE).write_text("{}\n")
    assert "created symlink" in fetch.ensure_train_symlink(tmp_path, fetch.DEFAULT_FILE)
    link = tmp_path / "train.jsonl"
    assert link.is_symlink() and link.resolve() == (tmp_path / fetch.DEFAULT_FILE).resolve()
    assert "left unchanged" in fetch.ensure_train_symlink(tmp_path, fetch.DEFAULT_FILE)


def test_symlink_not_created_without_the_file_and_never_replaces_a_real_file(tmp_path):
    assert "no symlink created" in fetch.ensure_train_symlink(tmp_path, fetch.DEFAULT_FILE)
    (tmp_path / "train.jsonl").write_text("mine\n")
    (tmp_path / fetch.DEFAULT_FILE).write_text("{}\n")
    assert "left unchanged" in fetch.ensure_train_symlink(tmp_path, fetch.DEFAULT_FILE)
    assert (tmp_path / "train.jsonl").read_text() == "mine\n"
