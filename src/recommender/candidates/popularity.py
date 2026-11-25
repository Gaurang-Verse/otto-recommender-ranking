"""Global popularity baseline.

Items are scored by event-type-weighted frequency across the training sessions. The candidate
list is the globally most popular items; scores are min-max normalised to ``[0, 1]`` so they can
be compared/combined with other sources as ranker features.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from recommender.data.schemas import EVENT_WEIGHTS


class PopularityCandidates:
    name = "popularity"

    def __init__(self, top_k: int = 100):
        self.top_k = top_k
        self._ranked: list[tuple[int, float]] = []
        self._score: dict[int, float] = {}

    def fit(self, train_df: pd.DataFrame) -> PopularityCandidates:
        w = train_df["type"].map(EVENT_WEIGHTS).astype(float)
        agg = train_df.assign(w=w).groupby("aid")["w"].sum()
        if len(agg) == 0:
            self._ranked, self._score = [], {}
            return self
        scores = agg.sort_values(ascending=False)
        lo, hi = float(scores.min()), float(scores.max())
        span = (hi - lo) or 1.0
        norm = ((scores - lo) / span).clip(lower=1e-6)
        self._score = {int(a): float(s) for a, s in norm.items()}
        self._ranked = list(self._score.items())[: max(self.top_k, 1)]
        self._ranked = sorted(self._ranked, key=lambda x: x[1], reverse=True)[: self.top_k]
        return self

    def candidates(self, prefix: list[dict], k: int) -> list[tuple[int, float]]:
        return self._ranked[:k]

    def global_score(self, aid: int) -> float:
        return self._score.get(int(aid), 0.0)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("wb") as fh:
            pickle.dump({"top_k": self.top_k, "ranked": self._ranked, "score": self._score}, fh)

    @classmethod
    def load(cls, path: str) -> PopularityCandidates:
        with Path(path).open("rb") as fh:
            state = pickle.load(fh)
        obj = cls(top_k=state["top_k"])
        obj._ranked = state["ranked"]
        obj._score = state["score"]
        return obj
