"""The OpenMP thread cap is opt-in: no cap by default, a cap only when explicitly set."""

from __future__ import annotations

import pytest

from recommender import runtime


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(runtime.ENV_VAR, raising=False)
    monkeypatch.setattr(runtime, "_cap", None)


class _FakeFaiss:
    def __init__(self):
        self.calls: list[int] = []

    def omp_set_num_threads(self, n: int) -> None:
        self.calls.append(n)


def test_default_is_no_cap():
    runtime.configure({"runtime": {"omp_threads": None}})
    assert runtime.omp_threads() is None
    assert runtime.lightgbm_n_jobs(None) == 4
    fake = _FakeFaiss()
    runtime.apply_to_faiss(fake)
    assert fake.calls == []


def test_missing_runtime_section_is_no_cap():
    runtime.configure({})
    assert runtime.omp_threads() is None


def test_config_key_sets_cap():
    runtime.configure({"runtime": {"omp_threads": 2}})
    assert runtime.omp_threads() == 2
    assert runtime.lightgbm_n_jobs(None) == 2
    fake = _FakeFaiss()
    runtime.apply_to_faiss(fake)
    assert fake.calls == [2]


def test_env_var_wins_over_config(monkeypatch):
    monkeypatch.setenv(runtime.ENV_VAR, "3")
    runtime.configure({"runtime": {"omp_threads": 2}})
    assert runtime.omp_threads() == 3


def test_explicit_n_jobs_wins_over_cap():
    runtime.configure({"runtime": {"omp_threads": 1}})
    assert runtime.lightgbm_n_jobs(6) == 6


def test_invalid_cap_rejected():
    with pytest.raises(ValueError):
        runtime.configure({"runtime": {"omp_threads": 0}})
