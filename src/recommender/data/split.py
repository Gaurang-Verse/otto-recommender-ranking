"""Temporal, leakage-safe splitting and a frozen ``splits.lock``.

Sessions are assigned **whole** to train / validation / test by their *start* timestamp, so no
future *session* is a training session. That alone is NOT enough on data with long-lived sessions
(OTTO sessions can run for weeks): a train session that starts before the validation boundary can
still have events after it. Training therefore uses ``train_events``: only events of train sessions
with ``ts < val_boundary_ts`` (ADR-017). Validation and test sessions are used for evaluation only.
Within each eval session we later build a (prefix, held-out) pair, feeding the prefix and scoring
predictions against the hidden suffix (OTTO-style next-item prediction).

``splits.lock`` records the split boundaries, per-split session counts and a SHA-256 hash of the
sorted test (and validation) session ids. The test split is frozen **before** any model tuning;
``verify_lock`` fails loudly if the test membership ever changes. Clipping training events does not
change session membership, so it does not affect the lock.

Safety checks in ``temporal_split``: a sample whose session start times do not span more than
``val_days + test_days + 1`` days cannot be split (for example a prefix of the OTTO file), and an
empty train split is an error.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from recommender.logging import get_logger

log = get_logger(__name__)

_DAY_MS = 86_400_000
MIN_EVAL_SESSIONS_WARN = 1_000


class SplitError(ValueError):
    """The sample cannot be split into a usable train/validation/test set."""


@dataclass
class Splits:
    train: list[int]
    val: list[int]
    test: list[int]
    val_boundary_ts: int
    test_boundary_ts: int

    def counts(self) -> dict[str, int]:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}


def _session_start(df: pd.DataFrame) -> pd.Series:
    return df.groupby("session")["ts"].min()


def temporal_split(df: pd.DataFrame, val_days: int = 1, test_days: int = 1) -> Splits:
    """Assign sessions to train/val/test by start time using day-sized tail windows."""
    starts = _session_start(df)
    t_max = int(starts.max())
    span_days = (t_max - int(starts.min())) / _DAY_MS
    needed = val_days + test_days + 1
    hint = (
        "A prefix of a time-ordered file is a short time window; use data.sample_mode: stride "
        "(data.session_stride) so the sample spans the whole period."
    )
    test_boundary = t_max - test_days * _DAY_MS
    val_boundary = test_boundary - val_days * _DAY_MS

    train, val, test = [], [], []
    for sid, start in starts.items():
        start = int(start)
        if start >= test_boundary:
            test.append(int(sid))
        elif start >= val_boundary:
            val.append(int(sid))
        else:
            train.append(int(sid))

    if not train:
        raise SplitError(
            f"the train split would be empty: the sample's session start times cover only "
            f"{span_days:.2f} days, so every session falls in the validation or test window "
            f"(val_days={val_days}, test_days={test_days}). {hint}"
        )
    if span_days <= needed:
        raise SplitError(
            f"the sample's session start times cover {span_days:.2f} days and cannot be split: "
            f"val_days={val_days} and test_days={test_days} need more than {needed} days. {hint}"
        )
    splits = Splits(
        train=sorted(train),
        val=sorted(val),
        test=sorted(test),
        val_boundary_ts=int(val_boundary),
        test_boundary_ts=int(test_boundary),
    )
    log.info(
        "temporal_split", **splits.counts(), val_boundary=val_boundary, test_boundary=test_boundary
    )
    for name, ids in (("val", splits.val), ("test", splits.test)):
        if len(ids) < MIN_EVAL_SESSIONS_WARN:
            log.warning(
                "small_eval_split",
                split=name,
                sessions=len(ids),
                note=f"fewer than {MIN_EVAL_SESSIONS_WARN} sessions: metrics will be noisy",
            )
    return splits


def train_events(df: pd.DataFrame, splits: Splits) -> pd.DataFrame:
    """Events that may be used to FIT anything: train sessions' events before the val boundary.

    Session membership is unchanged; this only drops the events of long-lived train sessions that
    happen at or after ``val_boundary_ts`` (the validation period), which would otherwise leak
    future behaviour into candidate generators, features, the item store and ranker pairs.
    """
    mask = df["session"].isin(set(splits.train)) & (df["ts"] < splits.val_boundary_ts)
    return df[mask]


def _hash_ids(ids: list[int]) -> str:
    h = hashlib.sha256()
    for i in sorted(ids):
        h.update(str(i).encode())
        h.update(b",")
    return h.hexdigest()


def freeze_splits(splits: Splits, lock_path: str | Path, config_name: str, seed: int) -> dict:
    """Write ``splits.lock``. Must be called before model tuning; the test hash is authoritative."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": 1,
        "config": config_name,
        "seed": seed,
        "boundaries": {
            "val_boundary_ts": splits.val_boundary_ts,
            "test_boundary_ts": splits.test_boundary_ts,
        },
        "counts": splits.counts(),
        "hashes": {
            "test_sha256": _hash_ids(splits.test),
            "val_sha256": _hash_ids(splits.val),
        },
    }
    with lock_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    log.info("froze_splits", lock=str(lock_path), test_sha256=payload["hashes"]["test_sha256"][:12])
    return payload


def load_lock(lock_path: str | Path) -> dict:
    with Path(lock_path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def verify_lock(splits: Splits, lock_path: str | Path) -> bool:
    """Return True iff the current test/val membership matches the frozen lock. Raises on mismatch."""
    lock = load_lock(lock_path)
    cur_test = _hash_ids(splits.test)
    cur_val = _hash_ids(splits.val)
    if cur_test != lock["hashes"]["test_sha256"]:
        raise ValueError(
            "FROZEN TEST SPLIT CHANGED: current test hash does not match splits.lock. "
            "Refusing to proceed — re-freeze deliberately only if the split definition changed."
        )
    if cur_val != lock["hashes"]["val_sha256"]:
        log.warning("val_split_changed", note="validation membership differs from lock")
    return True


def make_eval_pairs(
    df: pd.DataFrame,
    session_ids: list[int],
    prefix_fraction: float = 0.5,
    min_prefix: int = 1,
) -> dict[int, dict]:
    """Build (prefix events, held-out labels-by-type) for each eval session.

    Sessions with fewer than two events are skipped (no future to predict). Labels are the sets of
    aids that appear in the hidden suffix, per event type — matching OTTO's per-type recall.
    """
    pairs: dict[int, dict] = {}
    wanted = set(session_ids)
    sub = df[df["session"].isin(wanted)].sort_values(["session", "order", "ts"])
    for sid, grp in sub.groupby("session", sort=False):
        events = grp.to_dict("records")
        n = len(events)
        if n < 2:
            continue
        cut = max(min_prefix, int(round(n * prefix_fraction)))
        cut = min(cut, n - 1)
        prefix = events[:cut]
        suffix = events[cut:]
        labels = {
            t: sorted({e["aid"] for e in suffix if e["type"] == t})
            for t in ("clicks", "carts", "orders")
        }
        if not any(labels.values()):
            continue
        pairs[int(sid)] = {"prefix": prefix, "labels": labels}
    return pairs
