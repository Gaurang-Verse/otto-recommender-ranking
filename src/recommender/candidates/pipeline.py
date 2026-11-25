"""Unified Stage-1 candidate pipeline: fit/save/load the three generators and merge their output.

``generate`` returns, for a session prefix, a dict ``{aid: {"pop": s, "cov": s, "emb": s,
"sources": [...]}}`` — the union of candidates from every source with each source's score attached.
This same object feeds both the ranker's feature builder (training) and the serving path (inference),
so training and serving see identical candidates.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from recommender.candidates.covisitation import CovisitationCandidates
from recommender.candidates.embedding import EmbeddingCandidates
from recommender.candidates.popularity import PopularityCandidates


class CandidatePipeline:
    def __init__(
        self,
        popularity: PopularityCandidates,
        covisitation: CovisitationCandidates,
        embedding: EmbeddingCandidates,
        k_each: int = 40,
        max_candidates: int = 120,
    ):
        self.pop = popularity
        self.cov = covisitation
        self.emb = embedding
        self.k_each = k_each
        self.max_candidates = max_candidates

    @classmethod
    def fit(cls, train_df: pd.DataFrame, cfg: dict) -> CandidatePipeline:
        c = cfg["candidates"]
        pop = PopularityCandidates(top_k=c["popularity"]["top_k"]).fit(train_df)
        cov = CovisitationCandidates(
            top_k=c["covisitation"]["top_k"],
            max_neighbours=c["covisitation"]["max_neighbours"],
            time_window_s=c["covisitation"]["time_window_s"],
            recency_halflife_s=c["covisitation"]["recency_halflife_s"],
        ).fit(train_df)
        emb = EmbeddingCandidates(
            vector_size=c["embedding"]["vector_size"],
            window=c["embedding"]["window"],
            min_count=c["embedding"]["min_count"],
            epochs=c["embedding"]["epochs"],
            workers=c["embedding"]["workers"],
            sg=c["embedding"]["sg"],
            negative=c["embedding"]["negative"],
            top_k=c["embedding"]["top_k"],
            nlist=c["faiss"]["nlist"],
            seed=cfg.get("seed", 42),
        ).fit(train_df)
        return cls(
            pop,
            cov,
            emb,
            k_each=max(c["covisitation"]["top_k"], c["embedding"]["top_k"]),
            max_candidates=cfg["ranking"]["max_candidates_per_session"],
        )

    def generate(self, prefix: list[dict]) -> dict[int, dict]:
        merged: dict[int, dict] = {}

        def _add(aid: int, source: str, score: float) -> None:
            row = merged.setdefault(aid, {"pop": 0.0, "cov": 0.0, "emb": 0.0, "sources": []})
            row[source] = max(row[source], score)
            if source not in row["sources"]:
                row["sources"].append(source)

        for aid, s in self.pop.candidates(prefix, self.k_each):
            _add(aid, "pop", s)
        for aid, s in self.cov.candidates(prefix, self.k_each):
            _add(aid, "cov", s)
        for aid, s in self.emb.candidates(prefix, self.k_each):
            _add(aid, "emb", s)

        # Cap by a simple blended score to bound ranker work per session.
        if len(merged) > self.max_candidates:
            ranked = sorted(
                merged.items(),
                key=lambda kv: kv[1]["cov"] + kv[1]["emb"] + 0.1 * kv[1]["pop"],
                reverse=True,
            )[: self.max_candidates]
            merged = dict(ranked)
        return merged

    def save(self, dir_path: str) -> None:
        d = Path(dir_path)
        d.mkdir(parents=True, exist_ok=True)
        self.pop.save(str(d / "popularity.pkl"))
        self.cov.save(str(d / "covisitation.pkl"))
        self.emb.save(str(d / "embedding"))

    @classmethod
    def load(cls, dir_path: str, cfg: dict) -> CandidatePipeline:
        d = Path(dir_path)
        pop = PopularityCandidates.load(str(d / "popularity.pkl"))
        cov = CovisitationCandidates.load(str(d / "covisitation.pkl"))
        emb = EmbeddingCandidates.load(str(d / "embedding"))
        return cls(
            pop,
            cov,
            emb,
            k_each=max(
                cfg["candidates"]["covisitation"]["top_k"], cfg["candidates"]["embedding"]["top_k"]
            ),
            max_candidates=cfg["ranking"]["max_candidates_per_session"],
        )
