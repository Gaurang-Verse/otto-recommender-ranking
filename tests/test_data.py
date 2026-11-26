"""Unit + data tests: schema validation, synthetic shape, io round-trip, split integrity, lock."""

from __future__ import annotations

import pytest

from recommender.data.io import read_sessions_jsonl, write_sessions_jsonl
from recommender.data.split import (
    freeze_splits,
    make_eval_pairs,
    temporal_split,
    verify_lock,
)
from recommender.data.synthetic import generate_fixture
from recommender.data.validate import DataValidationError, validate_events


def test_synthetic_shape_and_types():
    df = generate_fixture(n_sessions=200, n_items=100, seed=1)
    assert set(df.columns) == {"session", "aid", "ts", "type", "order"}
    assert df["session"].nunique() == 200
    assert set(df["type"].astype(str).unique()) <= {"clicks", "carts", "orders"}
    assert (df["aid"] >= 0).all()


def test_validate_catches_bad_types():
    df = generate_fixture(n_sessions=50, seed=1)
    df2 = df.copy()
    df2["type"] = df2["type"].astype(str)
    df2.loc[df2.index[0], "type"] = "wishlist"
    report = validate_events(df2, raise_on_error=False)
    assert not report.ok
    with pytest.raises(DataValidationError):
        validate_events(df2, raise_on_error=True)


def test_io_roundtrip(tmp_path):
    df = generate_fixture(n_sessions=120, seed=2)
    path = tmp_path / "s.jsonl"
    n = write_sessions_jsonl(df, path)
    assert n == 120
    df2 = read_sessions_jsonl(path)
    assert df2["session"].nunique() == 120
    assert len(df2) == len(df)


def test_temporal_split_no_leakage():
    df = generate_fixture(
        n_sessions=1800, seed=3
    )  # >3 days of start times, required by the split guard
    sp = temporal_split(df, val_days=1, test_days=1)
    starts = df.groupby("session")["ts"].min()
    # every test session starts at/after the test boundary; every train session before val boundary
    assert all(starts[s] >= sp.test_boundary_ts for s in sp.test)
    assert all(starts[s] < sp.val_boundary_ts for s in sp.train)
    # disjoint
    assert not (set(sp.train) & set(sp.test))
    assert not (set(sp.val) & set(sp.test))


def test_lock_detects_tampering(tmp_path):
    df = generate_fixture(
        n_sessions=1800, seed=4
    )  # >3 days of start times, required by the split guard
    sp = temporal_split(df, 1, 1)
    lock = tmp_path / "splits.lock"
    freeze_splits(sp, lock, "config/fixture.yaml", 42)
    assert verify_lock(sp, lock)
    sp.test.append(999_999)  # tamper
    with pytest.raises(ValueError):
        verify_lock(sp, lock)


def test_eval_pairs_hide_suffix():
    df = generate_fixture(
        n_sessions=1800, seed=5
    )  # >3 days of start times, required by the split guard
    sp = temporal_split(df, 1, 1)
    pairs = make_eval_pairs(df, sp.test)
    for pair in pairs.values():
        assert len(pair["prefix"]) >= 1
        assert any(pair["labels"].values())
