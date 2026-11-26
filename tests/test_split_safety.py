"""temporal_split refuses samples that cannot be split and warns about tiny eval splits."""

from __future__ import annotations

import pandas as pd
import pytest

from recommender.data import split as split_mod
from recommender.data.split import SplitError, temporal_split

_DAY = 86_400_000


def _frame(n_sessions: int, span_days: float) -> pd.DataFrame:
    """One session every span/n, each with 3 events one second apart."""
    rows = []
    for i in range(n_sessions):
        start = int(i * span_days * _DAY / max(n_sessions - 1, 1))
        for j in range(3):
            rows.append((i, i % 40, start + j * 1000, "clicks", j))
    return pd.DataFrame(rows, columns=["session", "aid", "ts", "type", "order"])


def test_six_hour_window_has_empty_train_and_suggests_stride():
    # What a 100k prefix of the OTTO file looks like: everything starts within ~6 hours.
    with pytest.raises(SplitError, match=r"train split would be empty.*0\.25 days.*stride"):
        temporal_split(_frame(500, 0.25), 1, 1)


def test_span_not_longer_than_val_plus_test_plus_one_day_is_rejected():
    # 2.5 days: some sessions fall in train, but the span is not > 1 + 1 + 1 days.
    with pytest.raises(
        SplitError, match=r"2\.50 days and cannot be split.*need more than 3 days.*stride"
    ):
        temporal_split(_frame(500, 2.5), 1, 1)


def test_span_longer_than_threshold_is_accepted():
    sp = temporal_split(_frame(500, 4.0), 1, 1)
    assert sp.train and sp.val and sp.test


def test_split_error_is_a_value_error():
    assert issubclass(SplitError, ValueError)


def test_warns_when_val_or_test_has_fewer_than_1000_sessions(monkeypatch):
    events = []
    monkeypatch.setattr(split_mod.log, "warning", lambda event, **kw: events.append((event, kw)))
    temporal_split(_frame(500, 4.0), 1, 1)
    warned = {kw["split"] for ev, kw in events if ev == "small_eval_split"}
    assert warned == {"val", "test"}
    assert split_mod.MIN_EVAL_SESSIONS_WARN == 1000


def test_no_warning_when_both_eval_splits_are_large_enough(monkeypatch):
    events = []
    monkeypatch.setattr(split_mod.log, "warning", lambda event, **kw: events.append(event))
    monkeypatch.setattr(split_mod, "MIN_EVAL_SESSIONS_WARN", 1)
    temporal_split(_frame(500, 4.0), 1, 1)
    assert events == []
