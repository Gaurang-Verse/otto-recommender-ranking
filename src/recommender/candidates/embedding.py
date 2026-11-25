"""item2vec embedding candidate generation with FAISS ANN retrieval.

Each training session is treated as a "sentence" of article ids; a skip-gram word2vec model
(gensim) learns item embeddings from item co-occurrence. Items are indexed in FAISS. At inference
we build a recency-weighted mean of the prefix item vectors and retrieve nearest items.

Why item2vec over a two-tower model: see DECISIONS.md. In short — on a single retailer's session
logs with no rich side features, item2vec gives comparable retrieval at a fraction of the
engineering and compute cost; a two-tower model is justified only when user/item side features and
GPU training are available.
"""

from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec

from recommender.candidates.faiss_index import FaissItemIndex
from recommender.logging import get_logger

log = get_logger(__name__)

# gensim's training logs are extremely verbose; keep them at WARNING.
logging.getLogger("gensim").setLevel(logging.WARNING)
logging.getLogger("gensim.models.word2vec").setLevel(logging.WARNING)


class EmbeddingCandidates:
    name = "embedding"

    def __init__(
        self,
        vector_size: int = 64,
        window: int = 5,
        min_count: int = 1,
        epochs: int = 5,
        workers: int = 4,
        sg: int = 1,
        negative: int = 10,
        top_k: int = 40,
        nlist: int = 0,
        seed: int = 42,
        recent_items: int = 20,
    ):
        self.params = {
            "vector_size": vector_size,
            "window": window,
            "min_count": min_count,
            "epochs": epochs,
            "workers": workers,
            "sg": sg,
            "negative": negative,
            "seed": seed,
        }
        self.top_k = top_k
        self.nlist = nlist
        self.recent_items = recent_items
        self.vectors: dict[int, np.ndarray] = {}
        self.fit_seconds: float | None = None  # Word2Vec training time, recorded by fit()
        self._index: FaissItemIndex | None = None

    def _sessions_as_sentences(self, df: pd.DataFrame) -> list[list[str]]:
        df = df.sort_values(["session", "ts"])
        return [
            [str(a) for a in grp["aid"].tolist()] for _, grp in df.groupby("session", sort=False)
        ]

    def fit(self, train_df: pd.DataFrame) -> EmbeddingCandidates:
        sentences = self._sessions_as_sentences(train_df)
        t0 = time.perf_counter()
        model = Word2Vec(sentences=sentences, **self.params)
        self.fit_seconds = round(time.perf_counter() - t0, 2)
        aids = np.array([int(t) for t in model.wv.index_to_key], dtype="int64")
        mat = np.vstack([model.wv[str(a)] for a in aids]).astype("float32")
        self.vectors = {int(a): mat[i] for i, a in enumerate(aids)}
        self._index = FaissItemIndex(dim=mat.shape[1], nlist=self.nlist).build(mat, aids)
        log.info(
            "embedding_fit",
            items=len(aids),
            dim=int(mat.shape[1]),
            workers=self.params["workers"],
            word2vec_fit_seconds=self.fit_seconds,
        )
        return self

    def _session_vector(self, prefix: list[dict]) -> np.ndarray | None:
        recent = prefix[-self.recent_items :]
        vecs, weights = [], []
        m = len(recent)
        for pos, ev in enumerate(recent):
            v = self.vectors.get(int(ev["aid"]))
            if v is not None:
                vecs.append(v)
                weights.append((pos + 1) / m)
        if not vecs:
            return None
        w = np.asarray(weights, dtype="float32").reshape(-1, 1)
        return (np.vstack(vecs) * w).sum(axis=0)

    def candidates(self, prefix: list[dict], k: int) -> list[tuple[int, float]]:
        if self._index is None:
            return []
        q = self._session_vector(prefix)
        if q is None:
            return []
        return self._index.search(q, k)

    def similarity(self, aid_a: int, aid_b: int) -> float:
        va, vb = self.vectors.get(int(aid_a)), self.vectors.get(int(aid_b))
        if va is None or vb is None:
            return 0.0
        na, nb = np.linalg.norm(va), np.linalg.norm(vb)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(va, vb) / (na * nb))

    def save(self, dir_path: str) -> None:
        d = Path(dir_path)
        d.mkdir(parents=True, exist_ok=True)
        with (d / "embedding_meta.pkl").open("wb") as fh:
            pickle.dump(
                {
                    "params": self.params,
                    "top_k": self.top_k,
                    "nlist": self.nlist,
                    "recent_items": self.recent_items,
                    "vectors": {a: v.tolist() for a, v in self.vectors.items()},
                },
                fh,
            )
        if self._index is not None:
            self._index.save(str(d / "items.faiss"), str(d / "items_faiss.json"))

    @classmethod
    def load(cls, dir_path: str) -> EmbeddingCandidates:
        d = Path(dir_path)
        with (d / "embedding_meta.pkl").open("rb") as fh:
            state = pickle.load(fh)
        obj = cls(
            top_k=state["top_k"],
            nlist=state["nlist"],
            recent_items=state["recent_items"],
            **state["params"],
        )
        obj.vectors = {int(a): np.asarray(v, dtype="float32") for a, v in state["vectors"].items()}
        if (d / "items.faiss").exists():
            obj._index = FaissItemIndex.load(str(d / "items.faiss"), str(d / "items_faiss.json"))
        return obj
