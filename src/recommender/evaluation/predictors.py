"""Per-session top-N predictors for each rung of the ablation ladder.

Each predictor returns ``{session_id: [ranked aids]}``. Lists are backfilled with global
popularity so every session has a full top-N, matching how a real recommender must always
return N items.
"""

from __future__ import annotations

import numpy as np

from recommender.candidates.pipeline import CandidatePipeline
from recommender.features.build import build_features
from recommender.ranking.lightgbm_ranker import LightGBMRanker


def _backfill(ranked: list[int], pop_list: list[int], n: int) -> list[int]:
    seen = set(ranked)
    out = list(ranked[:n])
    for a in pop_list:
        if len(out) >= n:
            break
        if a not in seen:
            out.append(a)
            seen.add(a)
    return out[:n]


def _pop_list(pipeline: CandidatePipeline, n: int) -> list[int]:
    return [a for a, _ in pipeline.pop.candidates([], n * 2)][: n * 2]


def predict_popularity(pairs: dict[int, dict], pipeline: CandidatePipeline, n: int = 20) -> dict:
    pop = _pop_list(pipeline, n)[:n]
    return {sid: list(pop) for sid in pairs}


def predict_covis(pairs: dict[int, dict], pipeline: CandidatePipeline, n: int = 20) -> dict:
    pop = _pop_list(pipeline, n)
    out = {}
    for sid, pair in pairs.items():
        cand = pipeline.cov.candidates(pair["prefix"], n)
        ranked = [a for a, _ in sorted(cand, key=lambda x: x[1], reverse=True)]
        out[sid] = _backfill(ranked, pop, n)
    return out


def predict_covis_emb(pairs: dict[int, dict], pipeline: CandidatePipeline, n: int = 20) -> dict:
    pop = _pop_list(pipeline, n)
    out = {}
    for sid, pair in pairs.items():
        merged: dict[int, float] = {}
        for a, s in pipeline.cov.candidates(pair["prefix"], n * 2):
            merged[a] = merged.get(a, 0.0) + s
        for a, s in pipeline.emb.candidates(pair["prefix"], n * 2):
            merged[a] = merged.get(a, 0.0) + s
        ranked = [a for a, _ in sorted(merged.items(), key=lambda x: x[1], reverse=True)]
        out[sid] = _backfill(ranked, pop, n)
    return out


def predict_ranker(
    pairs: dict[int, dict],
    pipeline: CandidatePipeline,
    ranker: LightGBMRanker,
    n: int = 20,
    feature_idx: list[int] | None = None,
) -> dict:
    pop = _pop_list(pipeline, n)
    out = {}
    for sid, pair in pairs.items():
        cands = pipeline.generate(pair["prefix"])
        if not cands:
            out[sid] = list(pop[:n])
            continue
        aids, feats = build_features(pair["prefix"], cands, pipeline.emb)
        X = feats[:, feature_idx] if feature_idx is not None else feats
        scores = ranker.predict(X)
        order = np.argsort(-scores)
        ranked = [aids[i] for i in order]
        out[sid] = _backfill(ranked, pop, n)
    return out
