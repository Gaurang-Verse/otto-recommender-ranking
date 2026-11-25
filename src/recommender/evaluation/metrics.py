"""Ranking metrics and bootstrap confidence intervals.

Per-type Recall@k follows the OTTO definition: for a session with held-out label set ``L`` of a
given type, ``recall = |pred@k ∩ L| / min(k, |L|)``. The aggregate recall is
``sum(|pred ∩ L|) / sum(min(k, |L|))`` over all sessions that have at least one label of that type.
MRR@k is the mean reciprocal rank of the first hit.
"""

from __future__ import annotations

import numpy as np

from recommender.data.schemas import EVENT_TYPES


def _per_session_recall(pred: list[int], labels: list[int], k: int) -> tuple[int, int]:
    """Return (hits, denominator) for one session; denominator is min(k, |labels|)."""
    if not labels:
        return 0, 0
    lab = set(labels)
    hits = sum(1 for a in pred[:k] if a in lab)
    return hits, min(k, len(lab))


def _per_session_mrr(pred: list[int], labels: list[int], k: int) -> float:
    lab = set(labels)
    for rank, a in enumerate(pred[:k], start=1):
        if a in lab:
            return 1.0 / rank
    return 0.0


def evaluate_predictions(
    predictions: dict[int, list[int]],
    labels_by_session: dict[int, dict],
    k: int = 20,
) -> dict:
    """Compute aggregate Recall@k and MRR@k per event type and the OTTO-weighted combined recall.

    ``predictions``: session_id -> ranked aid list.
    ``labels_by_session``: session_id -> {"clicks": [...], "carts": [...], "orders": [...]}.
    """
    out: dict[str, float] = {}
    recall_components: dict[str, tuple[int, int]] = {}
    for etype in EVENT_TYPES:
        hit_sum = 0
        den_sum = 0
        mrr_vals: list[float] = []
        for sid, labels in labels_by_session.items():
            lab = labels.get(etype, [])
            if not lab:
                continue
            pred = predictions.get(sid, [])
            h, d = _per_session_recall(pred, lab, k)
            hit_sum += h
            den_sum += d
            mrr_vals.append(_per_session_mrr(pred, lab, k))
        recall = hit_sum / den_sum if den_sum else 0.0
        recall_components[etype] = (hit_sum, den_sum)
        out[f"recall@{k}_{etype}"] = recall
        out[f"mrr@{k}_{etype}"] = float(np.mean(mrr_vals)) if mrr_vals else 0.0

    # OTTO-weighted combined recall (0.10 clicks + 0.30 carts + 0.60 orders).
    weights = {"clicks": 0.10, "carts": 0.30, "orders": 0.60}
    combined = sum(weights[t] * out[f"recall@{k}_{t}"] for t in EVENT_TYPES)
    out[f"recall@{k}_weighted"] = float(combined)
    return out


def bootstrap_recall_ci(
    predictions: dict[int, list[int]],
    labels_by_session: dict[int, dict],
    etype: str,
    k: int = 20,
    n_boot: int = 200,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    """Bootstrap a CI for aggregate Recall@k of one event type by resampling sessions."""
    sids = [s for s, lab in labels_by_session.items() if lab.get(etype)]
    if not sids:
        return {"point": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    per = {}
    for sid in sids:
        h, d = _per_session_recall(predictions.get(sid, []), labels_by_session[sid][etype], k)
        per[sid] = (h, d)
    point_h = sum(v[0] for v in per.values())
    point_d = sum(v[1] for v in per.values())
    point = point_h / point_d if point_d else 0.0

    rng = np.random.default_rng(seed)
    arr = np.array([per[s] for s in sids], dtype="float64")
    boots = np.empty(n_boot, dtype="float64")
    n = len(sids)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample = arr[idx]
        d = sample[:, 1].sum()
        boots[b] = sample[:, 0].sum() / d if d else 0.0
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    return {"point": float(point), "lo": lo, "hi": hi, "n": n}
