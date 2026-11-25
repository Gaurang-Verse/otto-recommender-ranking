"""Validate a downloaded OTTO jsonl file: parse a sample, check schema and print a report.

Run:  python -I scripts/validate_data.py --path data/raw/train.jsonl --sample 50000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from recommender.data.io import read_sessions_jsonl
from recommender.data.validate import validate_events


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate an OTTO jsonl file.")
    ap.add_argument("--path", required=True, help="path to a sessions jsonl file")
    ap.add_argument(
        "--sample", type=int, default=50_000, help="max sessions to read for validation"
    )
    args = ap.parse_args()

    p = Path(args.path)
    if not p.exists():
        print(f"file not found: {p}", file=sys.stderr)
        return 2

    df = read_sessions_jsonl(p, max_sessions=args.sample)
    report = validate_events(df, raise_on_error=False)
    print(report.as_dict())
    if not report.ok:
        print("VALIDATION FAILED", file=sys.stderr)
        return 1
    print("VALIDATION OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
