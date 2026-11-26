"""scripts/profile_otto_order.py: order flags, line count, and no event contents in the output."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import orjson

_spec = importlib.util.spec_from_file_location(
    "profile_otto_order", Path("scripts/profile_otto_order.py")
)
prof = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prof)


def _write(path, starts):
    with path.open("wb") as fh:
        for sid, t in enumerate(starts):
            events = [
                {"aid": 8_765_000 + sid, "ts": t + i * 1000, "type": "clicks"} for i in range(3)
            ]
            fh.write(orjson.dumps({"session": sid, "events": events}) + b"\n")


def test_ordered_file_is_reported_ordered_and_counted(tmp_path):
    src, out = tmp_path / "train.jsonl", tmp_path / "profile.json"
    _write(src, [1_000_000 + 60_000 * i for i in range(300)])
    assert prof.main(["--path", str(src), "--out", str(out), "--count-lines"]) == 0
    p = json.loads(out.read_text())
    assert p["spot_check_start_times_non_decreasing"] is True
    assert p["first_100k"]["start_times_non_decreasing"] is True
    assert p["first_100k"]["sessions"] == 300
    assert p["total_sessions"] == 300
    assert len(p["spot_checks"]) == 10
    assert p["suggested_session_stride"] == {"about_100k_sessions": 0, "about_1m_sessions": 0}


def test_unordered_file_is_flagged(tmp_path):
    src, out = tmp_path / "train.jsonl", tmp_path / "profile.json"
    _write(src, [1_000_000 + 60_000 * ((i * 37) % 300) for i in range(300)])
    prof.main(["--path", str(src), "--out", str(out)])
    p = json.loads(out.read_text())
    assert p["first_100k"]["start_times_non_decreasing"] is False
    assert "total_sessions" not in p  # only with --count-lines


def test_output_has_no_event_contents(tmp_path):
    src, out = tmp_path / "train.jsonl", tmp_path / "profile.json"
    _write(src, [1_000_000 + 60_000 * i for i in range(50)])
    prof.main(["--path", str(src), "--out", str(out)])
    text = out.read_text()
    assert '"aid"' not in text and '"type"' not in text and '"events":' not in text
    assert "8765" not in text  # the item ids used in the file


def test_missing_file_returns_error(tmp_path):
    assert (
        prof.main(["--path", str(tmp_path / "nope.jsonl"), "--out", str(tmp_path / "o.json")]) == 2
    )
