"""The recommender service: loads artefacts once and serves ranked recommendations.

Model loading is kept separate from request handling (``RecommenderService.load`` vs
``recommend``) so the FastAPI app can load once at startup and keep handlers cheap.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from recommender import __version__
from recommender.candidates.pipeline import CandidatePipeline
from recommender.features.build import build_features
from recommender.logging import get_logger
from recommender.monitoring import metrics as M
from recommender.ranking.lightgbm_ranker import LightGBMRanker
from recommender.serving.item_store import ItemStore

log = get_logger(__name__)


class RecommenderService:
    def __init__(
        self,
        pipeline: CandidatePipeline,
        ranker: LightGBMRanker,
        item_store: ItemStore | None,
        cfg: dict,
    ):
        self.pipeline = pipeline
        self.ranker = ranker
        self.item_store = item_store
        self.cfg = cfg
        self.top_n_default = cfg["serving"]["top_n"]
        self.model_version = __version__

    @classmethod
    def load(cls, artifacts_dir: str, cfg: dict) -> RecommenderService:
        art = Path(artifacts_dir)
        pipeline = CandidatePipeline.load(str(art / "candidates"), cfg)
        ranker = LightGBMRanker.load(str(art / "ranker_full.txt"))
        store_path = cfg["serving"]["item_store"]
        item_store = ItemStore(store_path) if Path(store_path).exists() else None
        log.info("service_loaded", artifacts=str(art), item_store=bool(item_store))
        return cls(pipeline, ranker, item_store, cfg)

    def recommend(self, session_events: list[dict], top_n: int | None = None) -> dict:
        top_n = top_n or self.top_n_default
        M.REQUESTS.inc()
        t0 = time.perf_counter()
        try:
            prefix = [dict(e) for e in session_events]

            ts = time.perf_counter()
            cands = self.pipeline.generate(prefix)
            M.STAGE_LATENCY.labels(stage="candidates").observe(time.perf_counter() - ts)

            if not cands:
                M.EMPTY.inc()
                latency = (time.perf_counter() - t0) * 1000
                M.LATENCY.observe(latency / 1000)
                return {
                    "recommendations": [],
                    "model_version": self.model_version,
                    "n_candidates": 0,
                    "latency_ms": latency,
                }

            ts = time.perf_counter()
            aids, feats = build_features(prefix, cands, self.pipeline.emb)
            scores = self.ranker.predict(feats)
            M.STAGE_LATENCY.labels(stage="ranking").observe(time.perf_counter() - ts)

            order = np.argsort(-scores)[:top_n]
            meta = self.item_store.get_many([aids[i] for i in order]) if self.item_store else {}
            recs = []
            for i in order:
                aid = int(aids[i])
                m = meta.get(aid)
                recs.append(
                    {
                        "aid": aid,
                        "score": float(scores[i]),
                        "sources": cands[aid].get("sources", []),
                        "meta": {"n_events": m["n_events"], "popularity": m["popularity"]}
                        if m
                        else None,
                    }
                )
                M.RECOMMENDED_ITEMS.labels(aid=str(aid)).inc()

            if not recs:
                M.EMPTY.inc()
            latency = (time.perf_counter() - t0) * 1000
            M.LATENCY.observe(latency / 1000)
            return {
                "recommendations": recs,
                "model_version": self.model_version,
                "n_candidates": len(cands),
                "latency_ms": latency,
            }
        except Exception:
            M.ERRORS.inc()
            raise
