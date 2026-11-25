"""Item-to-item co-visitation candidate generation.

For each training session, items that occur close together in time are "co-visited". We accumulate
a directed, time-decayed, event-type-weighted co-visitation weight for ordered pairs within a time
window, then keep the top ``max_neighbours`` neighbours per item.

At inference we aggregate the neighbour lists of the most recent items in the session prefix
(recency-weighted), producing (aid, score) candidates. This is the standard, strong OTTO baseline.
"""

from __future__ import annotations

import math
import pickle
from collections import defaultdict
from pathlib import Path

import pandas as pd

from recommender.data.schemas import EVENT_WEIGHTS
from recommender.logging import get_logger

log = get_logger(__name__)


class CovisitationCandidates:
    name = "covisitation"

    def __init__(
        self,
        top_k: int = 40,
        max_neighbours: int = 20,
        time_window_s: int = 86_400,
        recency_halflife_s: int = 86_400,
        recent_items: int = 20,
    ):
        self.top_k = top_k
        self.max_neighbours = max_neighbours
        self.time_window_ms = time_window_s * 1000
        self.halflife_ms = recency_halflife_s * 1000
        self.recent_items = recent_items
        self._neighbours: dict[int, list[tuple[int, float]]] = {}

    def fit(self, train_df: pd.DataFrame) -> CovisitationCandidates:
        counts: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
        df = train_df.sort_values(["session", "ts"])
        type_w = EVENT_WEIGHTS

        for _sid, grp in df.groupby("session", sort=False):
            aids = grp["aid"].to_numpy()
            tss = grp["ts"].to_numpy()
            types = grp["type"].astype(str).to_numpy()
            n = len(aids)
            for i in range(n):
                for j in range(i + 1, n):
                    dt = int(tss[j] - tss[i])
                    if dt > self.time_window_ms:
                        break
                    w = (type_w.get(types[j], 0.1)) * math.exp(-dt / self.halflife_ms)
                    a, b = int(aids[i]), int(aids[j])
                    if a == b:
                        continue
                    counts[a][b] += w
                    counts[b][a] += w * 0.5  # weaker reverse edge

        self._neighbours = {}
        for a, nbrs in counts.items():
            top = sorted(nbrs.items(), key=lambda x: x[1], reverse=True)[: self.max_neighbours]
            self._neighbours[a] = [(int(b), float(s)) for b, s in top]
        log.info("covisitation_fit", items_with_neighbours=len(self._neighbours))
        return self

    def candidates(self, prefix: list[dict], k: int) -> list[tuple[int, float]]:
        if not prefix:
            return []
        recent = prefix[-self.recent_items :]
        scores: dict[int, float] = defaultdict(float)
        m = len(recent)
        for pos, ev in enumerate(recent):
            recency = (pos + 1) / m  # more recent prefix items weigh more
            for nb, w in self._neighbours.get(int(ev["aid"]), []):
                scores[nb] += w * recency
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
        return [(int(a), float(s)) for a, s in ranked]

    def pair_score(self, aid: int, candidate_aid: int) -> float:
        for nb, s in self._neighbours.get(int(aid), []):
            if nb == int(candidate_aid):
                return float(s)
        return 0.0

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("wb") as fh:
            pickle.dump(
                {
                    "params": {
                        "top_k": self.top_k,
                        "max_neighbours": self.max_neighbours,
                        "time_window_ms": self.time_window_ms,
                        "halflife_ms": self.halflife_ms,
                        "recent_items": self.recent_items,
                    },
                    "neighbours": self._neighbours,
                },
                fh,
            )

    @classmethod
    def load(cls, path: str) -> CovisitationCandidates:
        with Path(path).open("rb") as fh:
            state = pickle.load(fh)
        p = state["params"]
        obj = cls(
            top_k=p["top_k"],
            max_neighbours=p["max_neighbours"],
            time_window_s=p["time_window_ms"] // 1000,
            recency_halflife_s=p["halflife_ms"] // 1000,
            recent_items=p["recent_items"],
        )
        obj._neighbours = state["neighbours"]
        return obj
