"""Model tests for feature building and the LightGBM ranker."""

from __future__ import annotations

import numpy as np

from recommender.candidates.pipeline import CandidatePipeline
from recommender.data.split import make_eval_pairs, temporal_split
from recommender.features.build import FEATURE_NAMES, build_features
from recommender.ranking.dataset import build_dataset
from recommender.ranking.lightgbm_ranker import LightGBMRanker


def test_feature_matrix_shape(small_df, cfg):
    sp = temporal_split(small_df, 1, 1)
    train = small_df[small_df["session"].isin(sp.train)]
    pipe = CandidatePipeline.fit(train, cfg)
    pairs = make_eval_pairs(small_df, sp.test)
    prefix = next(iter(pairs.values()))["prefix"]
    cands = pipe.generate(prefix)
    aids, feats = build_features(prefix, cands, pipe.emb)
    assert feats.shape == (len(aids), len(FEATURE_NAMES))
    assert np.isfinite(feats).all()


def test_ranker_fits_and_predicts_finite(small_df, cfg):
    sp = temporal_split(small_df, 1, 1)
    train = small_df[small_df["session"].isin(sp.train)]
    pipe = CandidatePipeline.fit(train, cfg)
    ds = build_dataset(make_eval_pairs(small_df, sp.train), pipe, training=True)
    assert len(ds.y) > 0
    ranker = LightGBMRanker(dict(cfg["ranking"]["lightgbm"], seed=1)).fit(ds.X, ds.y, ds.group)
    scores = ranker.predict(ds.X[:50])
    assert scores.shape == (50,)
    assert np.isfinite(scores).all()


def test_ranker_save_load(small_df, cfg, tmp_path):
    sp = temporal_split(small_df, 1, 1)
    train = small_df[small_df["session"].isin(sp.train)]
    pipe = CandidatePipeline.fit(train, cfg)
    ds = build_dataset(make_eval_pairs(small_df, sp.train), pipe, training=True)
    ranker = LightGBMRanker(dict(cfg["ranking"]["lightgbm"], seed=1)).fit(ds.X, ds.y, ds.group)
    path = str(tmp_path / "r.txt")
    ranker.save(path)
    loaded = LightGBMRanker.load(path)
    a = ranker.predict(ds.X[:10])
    b = loaded.predict(ds.X[:10])
    assert np.allclose(a, b, atol=1e-6)
