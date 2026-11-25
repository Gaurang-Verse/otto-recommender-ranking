"""Generate a small, synthetic OTTO-shaped fixture.

The fixture is deliberately **not** OTTO data. It is a redistributable stand-in used for tests,
CI and the end-to-end smoke evaluation while the real dataset is downloaded separately. It is
built with structure the models can actually learn:

* a Zipfian item-popularity distribution (so a popularity baseline is non-trivial);
* latent item "clusters" with within-cluster co-visitation (so co-visitation and item2vec
  retrieve sensible neighbours);
* realistic event-type mix dominated by clicks, with fewer carts and orders.

Any metric computed on this fixture is a smoke test of the pipeline, never an OTTO result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from recommender.data.schemas import EVENT_TYPES

_TYPE_PROBS = {"clicks": 0.90, "carts": 0.08, "orders": 0.02}


def generate_fixture(
    n_sessions: int = 5000,
    n_items: int = 800,
    n_clusters: int = 25,
    start_ts: int = 1_661_200_000_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Return a long-format DataFrame of synthetic sessions (columns match ``io.read_sessions_jsonl``)."""
    rng = np.random.default_rng(seed)

    # Zipfian popularity over items.
    ranks = np.arange(1, n_items + 1)
    pop = 1.0 / np.power(ranks, 1.1)
    pop /= pop.sum()

    # Assign each item to a latent cluster; sessions prefer one cluster (co-visitation signal).
    item_cluster = rng.integers(0, n_clusters, size=n_items)
    clusters: dict[int, np.ndarray] = {c: np.where(item_cluster == c)[0] for c in range(n_clusters)}

    rows: list[tuple] = []
    ts_cursor = start_ts
    for sid in range(n_sessions):
        length = int(rng.integers(1, 16))
        # Pick a dominant cluster for the session, but allow popularity-driven exploration.
        cluster = int(rng.integers(0, n_clusters))
        members = clusters[cluster]
        ts = ts_cursor
        for order in range(length):
            if len(members) > 0 and rng.random() < 0.7:
                aid = int(rng.choice(members))
            else:
                aid = int(rng.choice(n_items, p=pop))
            etype = _weighted_type(rng)
            ts += int(rng.integers(1_000, 120_000))  # 1s–2min between events
            rows.append((sid, aid, ts, etype, order))
        # Advance global clock between sessions so timestamps are globally increasing-ish.
        # A dense gap keeps the whole fixture within a short span, so the day-sized temporal
        # tail used for validation/test captures a meaningful number of sessions.
        ts_cursor += int(rng.integers(20_000, 300_000))

    df = pd.DataFrame(rows, columns=["session", "aid", "ts", "type", "order"])
    df = df.astype({"session": "int64", "aid": "int64", "ts": "int64", "order": "int32"})
    df["type"] = pd.Categorical(df["type"], categories=list(EVENT_TYPES))
    return df


def _weighted_type(rng: np.random.Generator) -> str:
    r = rng.random()
    cum = 0.0
    for etype, p in _TYPE_PROBS.items():
        cum += p
        if r <= cum:
            return etype
    return "clicks"
