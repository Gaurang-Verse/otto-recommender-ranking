"""Profile the time ordering of the OTTO sessions file and write the evidence to a JSON file.

Read-only on the data. The output holds ONLY session ids, timestamps (ms since epoch, plus an ISO
UTC rendering) and counts: no event contents. It is the evidence file that docs cite for ADR-002
(the file is ordered by session start time) and ADR-016 (stride sampling).

What it checks, and what it does NOT:

* 10 byte-offset spot checks (0%, 10%, ... 90% of the file): session id, first and last event time,
  event count, and whether the session start times rise across the spot checks.
* The first 100,000 sessions: start-time range in days and whether the start times are
  non-decreasing.
* It is NOT a full scan, so "time-ordered" is verified on those samples only.
* With ``--count-lines`` it also counts the sessions (one per line) and suggests strides for
  about 100,000 and 1,000,000 sessions.

    python scripts/profile_otto_order.py --path data/raw/train.jsonl --count-lines
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import orjson

DAY_MS = 86_400_000
FIRST_N = 100_000


def iso(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000, dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def session_info(line: bytes) -> dict:
    d = orjson.loads(line)
    ev = d["events"]
    return {
        "session": d["session"],
        "first_event_ts": ev[0]["ts"],
        "last_event_ts": ev[-1]["ts"],
        "n_events": len(ev),
    }


def spot_checks(path: Path, size: int) -> list[dict]:
    out = []
    with path.open("rb") as fh:
        for pct in range(0, 100, 10):
            fh.seek(size * pct // 100)
            if pct:
                fh.readline()  # discard the partial line, land on the next full one
            info = session_info(fh.readline())
            info.update(
                percent=pct,
                first_event_iso=iso(info["first_event_ts"]),
                last_event_iso=iso(info["last_event_ts"]),
            )
            out.append(info)
    return out


def first_n(path: Path, n: int) -> dict:
    starts, ids = [], []
    with path.open("rb") as fh:
        for i, line in enumerate(fh):
            if i >= n:
                break
            info = session_info(line)
            starts.append(info["first_event_ts"])
            ids.append(info["session"])
    lo, hi = min(starts), max(starts)
    return {
        "sessions": len(starts),
        "start_min_ts": lo,
        "start_max_ts": hi,
        "start_min_iso": iso(lo),
        "start_max_iso": iso(hi),
        "span_days": round((hi - lo) / DAY_MS, 3),
        "start_times_non_decreasing": all(a <= b for a, b in zip(starts, starts[1:], strict=False)),
        "session_id_min": min(ids),
        "session_id_max": max(ids),
    }


def count_lines(path: Path) -> int:
    n = 0
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 24):
            n += chunk.count(b"\n")
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--path", required=True, help="OTTO train jsonl (a symlink is fine)")
    ap.add_argument("--out", default="results/real/data_profile.json")
    ap.add_argument(
        "--count-lines", action="store_true", help="also count sessions (reads the file)"
    )
    args = ap.parse_args(argv)

    path = Path(args.path)
    if not path.exists():
        print(f"file not found: {path}", file=sys.stderr)
        return 2
    real = path.resolve()
    size = real.stat().st_size

    spots = spot_checks(real, size)
    starts = [s["first_event_ts"] for s in spots]
    head = first_n(real, FIRST_N)
    profile = {
        "file_name": real.name,
        "file_bytes": size,
        "scope": (
            "Verified by 10 byte-offset spot checks and the first 100,000 sessions. "
            "NOT a full scan of the file."
        ),
        "spot_checks": spots,
        "spot_check_start_times_non_decreasing": all(
            a <= b for a, b in zip(starts, starts[1:], strict=False)
        ),
        "first_100k": head,
        "longest_spot_checked_session_days": round(
            max((s["last_event_ts"] - s["first_event_ts"]) / DAY_MS for s in spots), 3
        ),
    }
    if args.count_lines:
        total = count_lines(real)
        profile["total_sessions"] = total
        profile["suggested_session_stride"] = {
            "about_100k_sessions": round(total / 100_000),
            "about_1m_sessions": round(total / 1_000_000),
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out}")
    print(
        f"spot-check starts non-decreasing: {profile['spot_check_start_times_non_decreasing']}; "
        f"first 100k: {head['span_days']} days, non-decreasing: {head['start_times_non_decreasing']}"
    )
    if args.count_lines:
        print(
            f"sessions: {profile['total_sessions']}; strides: {profile['suggested_session_stride']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
