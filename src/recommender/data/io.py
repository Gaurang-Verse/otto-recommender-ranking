"""Read OTTO ``.jsonl`` sessions into a flat long-format DataFrame, with sampling.

Long format columns: ``session`` (int), ``aid`` (int), ``ts`` (int, ms), ``type`` (str),
``order`` (int, position within session). Keeping events long makes feature engineering and
splitting straightforward.

Two sampling modes (ADR-002, ADR-016):

* ``prefix``: the first ``max_sessions`` sessions in file order. The real OTTO file is ordered by
  session start time (checked on 10 spot checks and the first 100k sessions, NOT a full scan), so
  a prefix is a SHORT TIME WINDOW (the first 100k sessions start within about six hours). It cannot
  be split into train/val/test by day and must not be used on OTTO. It is the default only so the
  synthetic fixture behaves as before.
* ``stride``: keep a session iff ``session_id % session_stride == 0``. Deterministic, and it spans
  the whole period of the file.
"""

from __future__ import annotations

import time
from array import array
from pathlib import Path

import numpy as np
import orjson
import pandas as pd

from recommender.logging import get_logger

log = get_logger(__name__)

_COLUMNS = ["session", "aid", "ts", "type", "order"]
_SESSION_PREFIX = b'{"session":'


def _session_id(line: bytes) -> int | None:
    """Session id from the start of a line without JSON-parsing it (None if the layout differs)."""
    if line.startswith(_SESSION_PREFIX):
        end = line.find(b",", len(_SESSION_PREFIX))
        if end > 0:
            try:
                return int(line[len(_SESSION_PREFIX) : end])
            except ValueError:
                return None
    return None


def read_sessions_jsonl(
    path: str | Path,
    max_sessions: int | None = None,
    sample_mode: str = "prefix",
    session_stride: int | None = None,
) -> pd.DataFrame:
    """Read sessions from a jsonl file into long format.

    ``sample_mode="prefix"`` takes the first ``max_sessions`` sessions (all if ``None``).
    ``sample_mode="stride"`` keeps sessions with ``session_id % session_stride == 0`` and ignores
    ``max_sessions``. In stride mode lines are read as bytes, the session id is taken from the start
    of the line, and only kept lines are parsed with orjson.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"sessions file not found: {path}")
    if sample_mode not in ("prefix", "stride"):
        raise ValueError(f"sample_mode must be 'prefix' or 'stride', got {sample_mode!r}")
    if sample_mode == "stride" and (not session_stride or session_stride < 1):
        raise ValueError("sample_mode 'stride' needs data.session_stride >= 1")

    t0 = time.perf_counter()
    sess, aid, ts, order = array("q"), array("q"), array("q"), array("i")
    type_codes: array = array("b")
    type_index: dict[str, int] = {}
    kept = scanned = 0
    with path.open("rb") as fh:
        for line in fh:
            scanned += 1
            line = line.strip()
            if not line:
                continue
            if sample_mode == "stride":
                sid = _session_id(line)
                if sid is not None and sid % session_stride:
                    continue
            obj = orjson.loads(line)
            sid = obj["session"]
            if sample_mode == "stride" and sid % session_stride:
                continue
            for i, ev in enumerate(obj["events"]):
                sess.append(sid)
                aid.append(ev["aid"])
                ts.append(ev["ts"])
                order.append(i)
                type_codes.append(type_index.setdefault(ev["type"], len(type_index)))
            kept += 1
            if sample_mode == "prefix" and max_sessions is not None and kept >= max_sessions:
                break

    # Categories sorted, as ``astype("category")`` would give, so downstream behaviour is unchanged.
    names = sorted(type_index)
    remap = np.array([names.index(t) for t, _ in sorted(type_index.items(), key=lambda kv: kv[1])])
    codes = remap[np.frombuffer(type_codes, dtype="int8")] if len(type_codes) else np.array([], int)
    df = pd.DataFrame(
        {
            "session": np.frombuffer(sess, dtype="int64"),
            "aid": np.frombuffer(aid, dtype="int64"),
            "ts": np.frombuffer(ts, dtype="int64"),
            "type": pd.Categorical.from_codes(codes, categories=names),
            "order": np.frombuffer(order, dtype="int32"),
        },
        columns=_COLUMNS,
    )
    log.info(
        "read_sessions",
        path=str(path),
        sample_mode=sample_mode,
        session_stride=session_stride,
        sessions=kept,
        events=len(df),
        lines_scanned=scanned,
        seconds=round(time.perf_counter() - t0, 1),
    )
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
