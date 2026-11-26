"""read_sessions_jsonl: prefix mode (first N sessions) and stride mode (session_id % k == 0)."""

from __future__ import annotations

import orjson
import pytest

from recommender.data.io import read_sessions_jsonl


def _write(path, ids, *, reorder_keys_for=()):
    with path.open("wb") as fh:
        for sid in ids:
            events = [
                {"aid": sid * 10 + i, "ts": 1_000 * sid + i, "type": "clicks"} for i in range(3)
            ]
            obj = (
                {"events": events, "session": sid}
                if sid in reorder_keys_for
                else {"session": sid, "events": events}
            )
            fh.write(orjson.dumps(obj) + b"\n")


def test_prefix_takes_first_n_sessions(tmp_path):
    _write(tmp_path / "s.jsonl", range(50))
    df = read_sessions_jsonl(tmp_path / "s.jsonl", max_sessions=7)
    assert sorted(df["session"].unique()) == list(range(7))
    assert len(df) == 7 * 3


def test_stride_keeps_only_multiples_of_k(tmp_path):
    _write(tmp_path / "s.jsonl", range(100))
    df = read_sessions_jsonl(tmp_path / "s.jsonl", sample_mode="stride", session_stride=10)
    assert sorted(df["session"].unique()) == list(range(0, 100, 10))
    assert len(df) == 10 * 3
    assert list(df.columns) == ["session", "aid", "ts", "type", "order"]


def test_stride_ignores_max_sessions_and_spans_the_whole_file(tmp_path):
    _write(tmp_path / "s.jsonl", range(100))
    df = read_sessions_jsonl(
        tmp_path / "s.jsonl", max_sessions=2, sample_mode="stride", session_stride=10
    )
    assert df["session"].max() == 90  # reaches the end of the file, unlike a prefix of 2


def test_stride_handles_lines_with_a_different_key_order(tmp_path):
    # The fast path reads the id from the start of the line; other layouts fall back to a parse.
    _write(tmp_path / "s.jsonl", range(20), reorder_keys_for={0, 5, 10})
    df = read_sessions_jsonl(tmp_path / "s.jsonl", sample_mode="stride", session_stride=5)
    assert sorted(df["session"].unique()) == [0, 5, 10, 15]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sample_mode": "stride"},
        {"sample_mode": "stride", "session_stride": 0},
        {"sample_mode": "x"},
    ],
)
def test_bad_sampling_arguments_raise(tmp_path, kwargs):
    _write(tmp_path / "s.jsonl", range(5))
    with pytest.raises(ValueError):
        read_sessions_jsonl(tmp_path / "s.jsonl", **kwargs)


def test_default_is_prefix_and_reads_everything(tmp_path):
    _write(tmp_path / "s.jsonl", range(12))
    assert read_sessions_jsonl(tmp_path / "s.jsonl")["session"].nunique() == 12
