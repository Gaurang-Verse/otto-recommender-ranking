"""Read OTTO ``.jsonl`` sessions into a flat long-format DataFrame, with sampling.

Long format columns: ``session`` (int), ``aid`` (int), ``ts`` (int, ms), ``type`` (str),
``order`` (int, position within session). Keeping events long makes feature engineering and
splitting straightforward.
"""

from __future__ import annotations

from pathlib import Path

import orjson
import pandas as pd

from recommender.logging import get_logger

log = get_logger(__name__)

_COLUMNS = ["session", "aid", "ts", "type", "order"]


def read_sessions_jsonl(
    path: str | Path,
    max_sessions: int | None = None,
) -> pd.DataFrame:
    """Read up to ``max_sessions`` sessions from a jsonl file into long format.

    Sessions are taken in file order (the OTTO files are already time-ordered), which gives a
    deterministic, documented sample. The choice is recorded in DECISIONS.md.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"sessions file not found: {path}")

    rows: list[tuple] = []
    n = 0
    with path.open("rb") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = orjson.loads(line)
            sid = obj["session"]
            for i, ev in enumerate(obj["events"]):
                rows.append((sid, ev["aid"], ev["ts"], ev["type"], i))
            n += 1
            if max_sessions is not None and n >= max_sessions:
                break

    df = pd.DataFrame(rows, columns=_COLUMNS)
    df = df.astype({"session": "int64", "aid": "int64", "ts": "int64", "order": "int32"})
    df["type"] = df["type"].astype("category")
    log.info("read_sessions", path=str(path), sessions=n, events=len(df))
    return df


def write_sessions_jsonl(df: pd.DataFrame, path: str | Path) -> int:
    """Write a long-format DataFrame back to OTTO jsonl. Returns number of sessions written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("wb") as fh:
        for sid, grp in df.sort_values(["session", "order", "ts"]).groupby("session", sort=True):
            events = [
                {"aid": int(r.aid), "ts": int(r.ts), "type": str(r.type)} for r in grp.itertuples()
            ]
            fh.write(orjson.dumps({"session": int(sid), "events": events}))
            fh.write(b"\n")
            n += 1
    return n
