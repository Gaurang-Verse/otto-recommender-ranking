"""Model tests for Stage-1 candidate generators."""

from __future__ import annotations

from recommender.candidates.covisitation import CovisitationCandidates
from recommender.candidates.embedding import EmbeddingCandidates
from recommender.candidates.pipeline import CandidatePipeline
from recommender.candidates.popularity import PopularityCandidates
from recommender.data.split import make_eval_pairs, temporal_split


def _prefix(df, sp):
    pairs = make_eval_pairs(df, sp.test)
    return next(iter(pairs.values()))["prefix"]


def test_popularity_ranks_and_scores(small_df):
    sp = temporal_split(small_df, 1, 1)
    train = small_df[small_df["session"].isin(sp.train)]
    pop = PopularityCandidates(top_k=50).fit(train)
    cands = pop.candidates([], 20)
    assert len(cands) == 20
    scores = [s for _, s in cands]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_covisitation_returns_neighbours(small_df):
    sp = temporal_split(small_df, 1, 1)
    train = small_df[small_df["session"].isin(sp.train)]
    cov = CovisitationCandidates(top_k=30).fit(train)
    prefix = _prefix(small_df, sp)
    cands = cov.candidates(prefix, 20)
    assert len(cands) <= 20
    assert all(isinstance(a, int) for a, _ in cands)


def test_embedding_and_faiss_retrieval(small_df):
    sp = temporal_split(small_df, 1, 1)
    train = small_df[small_df["session"].isin(sp.train)]
    emb = EmbeddingCandidates(vector_size=16, epochs=2, workers=1).fit(train)
    prefix = _prefix(small_df, sp)
    cands = emb.candidates(prefix, 20)
    assert len(cands) <= 20
    # self-similarity is 1.0
    aid = prefix[0]["aid"]
    assert abs(emb.similarity(aid, aid) - 1.0) < 1e-5


def test_pipeline_merges_sources(small_df, cfg):
    sp = temporal_split(small_df, 1, 1)
    train = small_df[small_df["session"].isin(sp.train)]
    pipe = CandidatePipeline.fit(train, cfg)
    prefix = _prefix(small_df, sp)
    merged = pipe.generate(prefix)
    assert len(merged) > 0
    for row in merged.values():
        assert set(row["sources"]) <= {"pop", "cov", "emb"}


def test_pipeline_save_load(small_df, cfg, tmp_path):
    sp = temporal_split(small_df, 1, 1)
    train = small_df[small_df["session"].isin(sp.train)]
    pipe = CandidatePipeline.fit(train, cfg)
    pipe.save(str(tmp_path / "cand"))
    loaded = CandidatePipeline.load(str(tmp_path / "cand"), cfg)
    prefix = _prefix(small_df, sp)
    assert set(loaded.generate(prefix)) == set(pipe.generate(prefix))
