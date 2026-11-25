"""Build ranking features for (session prefix, candidate) pairs.

Every feature is computed **only** from the session prefix and from models fit on the training
split — never from the held-out suffix — so there is no label leakage. The feature list is stable
and shared between training and serving (``FEATURE_NAMES``).
"""

from __future__ import annotations

import numpy as np

from recommender.candidates.embedding import EmbeddingCandidates
from recommender.data.schemas import EVENT_TYPES

FEATURE_NAMES: list[str] = [
    "pop_global",  # global popularity score of the candidate
    "cov_score",  # aggregated co-visitation score from the prefix
    "emb_score",  # FAISS retrieval score (session vector · item)
    "emb_sim_last",  # cosine sim to the last prefix item
    "emb_sim_mean",  # mean cosine sim to recent prefix items
    "from_pop",  # candidate came from popularity source
    "from_cov",  # candidate came from co-visitation source
    "from_emb",  # candidate came from embedding source
    "n_sources",  # how many sources proposed it
    "in_prefix",  # candidate already appears in the prefix
    "prefix_count",  # times candidate appears in the prefix
    "prefix_len",  # number of events in the prefix
    "n_clicks",  # event-type counts in the prefix
    "n_carts",
    "n_orders",
    "last_pos_frac",  # recency of candidate's last occurrence in prefix (0..1), else 0
]


# "Core" features = candidate-source signals only. The ablation ladder's final rung adds the
# "extra" behavioural/recency features on top of these (see evaluation.evaluate).
CORE_FEATURES: list[str] = [
    "pop_global",
    "cov_score",
    "emb_score",
    "from_pop",
    "from_cov",
    "from_emb",
    "n_sources",
    "in_prefix",
]
CORE_FEATURE_IDX: list[int] = [FEATURE_NAMES.index(f) for f in CORE_FEATURES]


def _prefix_stats(prefix: list[dict]) -> dict:
    n = len(prefix)
    counts = dict.fromkeys(EVENT_TYPES, 0)
    for ev in prefix:
        counts[str(ev["type"])] = counts.get(str(ev["type"]), 0) + 1
    last_aid = int(prefix[-1]["aid"]) if prefix else -1
    recent_aids = [int(e["aid"]) for e in prefix[-20:]]
    return {
        "prefix_len": n,
        "n_clicks": counts["clicks"],
        "n_carts": counts["carts"],
        "n_orders": counts["orders"],
        "last_aid": last_aid,
        "recent_aids": recent_aids,
    }


def build_features(
    prefix: list[dict],
    candidates: dict[int, dict],
    emb: EmbeddingCandidates,
) -> tuple[list[int], np.ndarray]:
    """Return (candidate aids, feature matrix [n_candidates, n_features])."""
    stats = _prefix_stats(prefix)
    prefix_counter: dict[int, int] = {}
    last_pos: dict[int, int] = {}
    for i, ev in enumerate(prefix):
        a = int(ev["aid"])
        prefix_counter[a] = prefix_counter.get(a, 0) + 1
        last_pos[a] = i
    n_prefix = max(stats["prefix_len"], 1)

    aids: list[int] = []
    rows: list[list[float]] = []
    for aid, sc in candidates.items():
        sims = [emb.similarity(aid, r) for r in stats["recent_aids"]] or [0.0]
        emb_sim_last = emb.similarity(aid, stats["last_aid"]) if stats["last_aid"] >= 0 else 0.0
        sources = sc.get("sources", [])
        row = [
            float(sc.get("pop", 0.0)),
            float(sc.get("cov", 0.0)),
            float(sc.get("emb", 0.0)),
            float(emb_sim_last),
            float(np.mean(sims)),
            1.0 if "pop" in sources else 0.0,
            1.0 if "cov" in sources else 0.0,
            1.0 if "emb" in sources else 0.0,
            float(len(sources)),
            1.0 if aid in prefix_counter else 0.0,
            float(prefix_counter.get(aid, 0)),
            float(stats["prefix_len"]),
            float(stats["n_clicks"]),
            float(stats["n_carts"]),
            float(stats["n_orders"]),
            float((last_pos[aid] + 1) / n_prefix) if aid in last_pos else 0.0,
        ]
        aids.append(int(aid))
        rows.append(row)

    mat = (
        np.asarray(rows, dtype="float32") if rows else np.empty((0, len(FEATURE_NAMES)), "float32")
    )
    return aids, mat
