"""Measure two sampling/split problems on the real OTTO file (read-only; never writes a lock).

P1. A PREFIX sample (the first N sessions) of the time-ordered OTTO file covers only a short time
    window, so a split with 1-day validation and test tails leaves train empty.
P2. A train session that starts before the validation boundary can have events after it. Before
    the ADR-017 fix those events entered training; this measures how many, on a stride sample.

Output (counts and timestamps only, no event contents) goes to ``--out`` (default
``results/real/split_measurement.json``), which the docs cite.

    python scripts/measure_split_leakage.py --path data/raw/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from recommender.data.io import read_sessions_jsonl
from recommender.data.split import _DAY_MS, SplitError, temporal_split, train_events


def _day_split_counts(starts, val_days: int, test_days: int) -> dict:
    """The same boundaries as temporal_split, WITHOUT its safety errors (to show the problem)."""
    t_max = int(starts.max())
    test_b = t_max - test_days * _DAY_MS
    val_b = test_b - val_days * _DAY_MS
    return {
        "train": int((starts < val_b).sum()),
        "val": int(((starts >= val_b) & (starts < test_b)).sum()),
        "test": int((starts >= test_b).sum()),
        "val_boundary_ts": val_b,
        "test_boundary_ts": test_b,
    }


def measure_prefix(path: Path, n: int, val_days: int, test_days: int) -> dict:
    df = read_sessions_jsonl(path, max_sessions=n)
    starts = df.groupby("session")["ts"].min()
    out = {
        "sessions": int(len(starts)),
        "events": int(len(df)),
        "start_span_days": round((int(starts.max()) - int(starts.min())) / _DAY_MS, 3),
        "split_without_guard": _day_split_counts(starts, val_days, test_days),
    }
    try:
        temporal_split(df, val_days, test_days)
        out["guard"] = "accepted"
    except SplitError as exc:
        out["guard"] = f"SplitError: {exc}"
    return out


def measure_stride(path: Path, stride: int, val_days: int, test_days: int) -> dict:
    df = read_sessions_jsonl(path, sample_mode="stride", session_stride=stride)
    starts = df.groupby("session")["ts"].min()
    sp = temporal_split(df, val_days, test_days)
    tr = df[df["session"].isin(set(sp.train))]
    late_val = tr["ts"] >= sp.val_boundary_ts
    late_test = tr["ts"] >= sp.test_boundary_ts
    clipped = train_events(df, sp)
    return {
        "session_stride": stride,
        "sessions": int(len(starts)),
        "events": int(len(df)),
        "start_span_days": round((int(starts.max()) - int(starts.min())) / _DAY_MS, 3),
        "split_counts": sp.counts(),
        "val_boundary_ts": sp.val_boundary_ts,
        "test_boundary_ts": sp.test_boundary_ts,
        "train_session_events": int(len(tr)),
        "train_events_at_or_after_val_boundary": int(late_val.sum()),
        "train_events_at_or_after_test_boundary": int(late_test.sum()),
        "train_sessions_with_event_at_or_after_val_boundary": int(
            tr.loc[late_val, "session"].nunique()
        ),
        "train_sessions_with_event_at_or_after_test_boundary": int(
            tr.loc[late_test, "session"].nunique()
        ),
        "train_events_after_clipping": int(len(clipped)),
        "train_sessions_after_clipping": int(clipped["session"].nunique()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--path", required=True)
    ap.add_argument("--stride", type=int, default=129, help="stride of the P2 sample")
    ap.add_argument("--prefix-sessions", type=int, default=100_000)
    ap.add_argument("--val-days", type=int, default=1)
    ap.add_argument("--test-days", type=int, default=1)
    ap.add_argument("--out", default="results/real/split_measurement.json")
    args = ap.parse_args(argv)

    path = Path(args.path)
    if not path.exists():
        print(f"file not found: {path}", file=sys.stderr)
        return 2
    result = {
        "file_name": path.resolve().name,
        "val_days": args.val_days,
        "test_days": args.test_days,
        "p1_prefix": measure_prefix(path, args.prefix_sessions, args.val_days, args.test_days),
        "p2_stride": measure_stride(path, args.stride, args.val_days, args.test_days),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
