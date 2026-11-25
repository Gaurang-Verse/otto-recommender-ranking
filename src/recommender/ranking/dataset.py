"""Assemble the learning-to-rank dataset from (prefix, labels) pairs.

Graded relevance mirrors OTTO's objective weighting: an order is worth more than a cart, a cart
more than a click. Relevance of a candidate = max over the event types in which the candidate
appears in the held-out suffix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from recommender.candidates.pipeline import CandidatePipeline
from recommender.features.build import build_features

_RELEVANCE = {"orders": 3, "carts": 2, "clicks": 1}


@dataclass
class RankDataset:
    X: np.ndarray
    y: np.ndarray
    group: list[int]  # number of candidates per session (LightGBM group)
    session_ids: list[int]
    aids_per_session: list[list[int]]
    labels_per_session: list[dict]


def _relevance(aid: int, labels: dict) -> int:
    rel = 0
    for etype, weight in _RELEVANCE.items():
        if aid in set(labels.get(etype, [])):
            rel = max(rel, weight)
    return rel


def build_dataset(
    pairs: dict[int, dict],
    pipeline: CandidatePipeline,
    training: bool = False,
) -> RankDataset:
    """Build features/labels for every session in ``pairs``.

    When ``training=True``, sessions with no positive candidate are dropped (an all-zero group
    teaches the ranker nothing). For evaluation, every session is kept.
    """
    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    group: list[int] = []
    session_ids: list[int] = []
    aids_per_session: list[list[int]] = []
    labels_per_session: list[dict] = []

    for sid, pair in pairs.items():
        prefix, labels = pair["prefix"], pair["labels"]
        cands = pipeline.generate(prefix)
        if not cands:
            continue
        aids, feats = build_features(prefix, cands, pipeline.emb)
        rels = np.array([_relevance(a, labels) for a in aids], dtype="int32")
        if training and rels.max(initial=0) == 0:
            continue
        X_parts.append(feats)
        y_parts.append(rels)
        group.append(len(aids))
        session_ids.append(int(sid))
        aids_per_session.append(aids)
        labels_per_session.append(labels)

    if X_parts:
        X = np.vstack(X_parts)
        y = np.concatenate(y_parts)
    else:
        from recommender.features.build import FEATURE_NAMES

        X = np.empty((0, len(FEATURE_NAMES)), dtype="float32")
        y = np.empty((0,), dtype="int32")

    return RankDataset(X, y, group, session_ids, aids_per_session, labels_per_session)
