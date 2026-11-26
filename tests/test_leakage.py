"""Training uses only train-session events BEFORE the validation boundary (ADR-017)."""

from __future__ import annotations

import copy

import pandas as pd

import recommender.train as train_mod
from recommender.candidates.pipeline import CandidatePipeline
from recommender.config import load_config
from recommender.data.io import read_sessions_jsonl
from recommender.data.split import load_lock, temporal_split, train_events, verify_lock

_DAY = 86_400_000
MARKER = 999_999  # an item id that exists nowhere else in the data


def _tiny_frame() -> pd.DataFrame:
    """Session 0 starts on day 0 but has an event on day 4.6, after the validation boundary."""
    rows = [
        (0, 1, 0, "clicks", 0),
        (0, 2, 3_600_000, "carts", 1),
        (0, MARKER, int(4.6 * _DAY), "clicks", 2),
    ]
    for i in range(1, 60):  # one session about every 0.08 days, ending near day 4.7
        start = int(i * 0.08 * _DAY)
        rows += [(i, 3, start, "clicks", 0), (i, 4, start + 1000, "clicks", 1)]
    return pd.DataFrame(rows, columns=["session", "aid", "ts", "type", "order"])


def test_events_after_the_val_boundary_never_reach_training():
    df = _tiny_frame()
    sp = temporal_split(df, 1, 1)
    assert 0 in sp.train  # session 0 STARTS before the boundary, so it is a train session
    assert int(df[df.session == 0].ts.max()) >= sp.val_boundary_ts  # ...but has a later event
    clipped = train_events(df, sp)
    assert (clipped["ts"] < sp.val_boundary_ts).all()
    assert MARKER not in set(clipped["aid"])
    assert len(clipped[clipped.session == 0]) == 2  # its two early events are kept
    assert set(clipped["session"]) <= set(sp.train)


def test_train_events_does_not_change_session_membership():
    df = _tiny_frame()
    before = temporal_split(df, 1, 1)
    train_events(df, before)
    assert temporal_split(df, 1, 1).train == before.train


def test_fixture_splits_lock_still_verifies_without_refreezing():
    cfg = load_config("config/fixture.yaml")
    df = read_sessions_jsonl(
        cfg["data"]["train_jsonl"], max_sessions=cfg["data"]["sample_sessions"]
    )
    sp = temporal_split(df, cfg["data"]["val_days"], cfg["data"]["test_days"])
    assert verify_lock(sp, "data/splits/splits.lock")
    assert load_lock("data/splits/splits.lock")["counts"] == sp.counts()


def test_no_val_or_test_session_and_no_late_event_in_any_fitted_data(
    small_df, cfg, tmp_path, monkeypatch
):
    c = copy.deepcopy(cfg)
    c["serving"]["artifacts_dir"] = str(tmp_path / "artifacts")
    c["serving"]["item_store"] = str(tmp_path / "artifacts" / "item_store.sqlite")
    sp = temporal_split(small_df, c["data"]["val_days"], c["data"]["test_days"])

    # Plant the marker item in two events of a train session, after the validation boundary.
    sid = sp.train[-1]
    last = small_df[small_df.session == sid]
    late = pd.DataFrame(
        {
            "session": [sid, sid],
            "aid": [MARKER, MARKER],
            "ts": [sp.val_boundary_ts + 1, sp.val_boundary_ts + 2],
            "type": pd.Categorical(["clicks", "carts"], categories=small_df["type"].cat.categories),
            "order": [int(last["order"].max()) + 1, int(last["order"].max()) + 2],
        }
    )
    df = pd.concat([small_df, late], ignore_index=True)
    assert temporal_split(df, c["data"]["val_days"], c["data"]["test_days"]).train == sp.train

    seen: dict[str, object] = {}
    orig_fit = CandidatePipeline.fit
    monkeypatch.setattr(
        CandidatePipeline,
        "fit",
        classmethod(lambda cls, d, cf: (seen.setdefault("candidates", d), orig_fit(d, cf))[1]),
    )
    orig_build = train_mod.ItemStore.build
    monkeypatch.setattr(
        train_mod.ItemStore,
        "build",
        classmethod(
            lambda cls, d, path: (seen.setdefault("item_store", d), orig_build(d, path))[1]
        ),
    )
    orig_pairs = train_mod.make_eval_pairs

    def spy_pairs(d, ids, *a, **k):
        seen.setdefault("pairs", []).append((d, list(ids)))
        return orig_pairs(d, ids, *a, **k)

    monkeypatch.setattr(train_mod, "make_eval_pairs", spy_pairs)

    train_mod.fit_and_save(df, c, sp, c["serving"]["artifacts_dir"], mlflow_log=False)

    fitted = [
        seen["candidates"],
        seen["item_store"],
        seen["pairs"][0][0],
    ]  # candidates, store, train pairs
    forbidden = set(sp.val) | set(sp.test)
    for frame in fitted:
        assert not (set(frame["session"]) & forbidden), "a val/test session reached fitting"
        assert MARKER not in set(frame["aid"]), "an event after the val boundary reached fitting"
        assert (frame["ts"] < sp.val_boundary_ts).all()
    train_pair_df, train_pair_ids = seen["pairs"][0]
    assert train_pair_ids == sp.train
    assert set(train_pair_df["session"]) <= set(sp.train)
