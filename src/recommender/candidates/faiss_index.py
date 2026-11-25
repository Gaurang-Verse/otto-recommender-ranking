"""Thin FAISS wrapper for approximate nearest-neighbour item retrieval.

Vectors are L2-normalised and indexed with inner product, so inner product ranks by cosine
similarity. For small catalogues an exact ``IndexFlatIP`` is used; set ``nlist > 0`` to use an
IVF index for large catalogues (documented in DECISIONS.md).
"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from recommender import runtime

runtime.apply_to_faiss(faiss)


class FaissItemIndex:
    def __init__(self, dim: int, nlist: int = 0):
        runtime.apply_to_faiss(faiss)  # picks up runtime.omp_threads after load_config()
        self.dim = dim
        self.nlist = nlist
        self.index: faiss.Index | None = None
        self.aids: np.ndarray | None = None  # row i of index -> aids[i]

    def build(self, vectors: np.ndarray, aids: np.ndarray) -> FaissItemIndex:
        vecs = np.ascontiguousarray(vectors.astype("float32"))
        faiss.normalize_L2(vecs)
        if self.nlist and self.nlist > 0 and len(aids) > self.nlist:
            quant = faiss.IndexFlatIP(self.dim)
            index = faiss.IndexIVFFlat(quant, self.dim, self.nlist, faiss.METRIC_INNER_PRODUCT)
            index.train(vecs)
            index.add(vecs)
            index.nprobe = min(16, self.nlist)
        else:
            index = faiss.IndexFlatIP(self.dim)
            index.add(vecs)
        self.index = index
        self.aids = aids.astype("int64")
        return self

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        if self.index is None or self.aids is None:
            return []
        q = np.ascontiguousarray(query.astype("float32")).reshape(1, -1)
        faiss.normalize_L2(q)
        k = min(k, len(self.aids))
        scores, idx = self.index.search(q, k)
        out: list[tuple[int, float]] = []
        for score, i in zip(scores[0], idx[0], strict=False):
            if i < 0:
                continue
            out.append((int(self.aids[i]), float(score)))
        return out

    def save(self, index_path: str, meta_path: str) -> None:
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, index_path)
        with Path(meta_path).open("w", encoding="utf-8") as fh:
            json.dump({"dim": self.dim, "nlist": self.nlist, "aids": self.aids.tolist()}, fh)

    @classmethod
    def load(cls, index_path: str, meta_path: str) -> FaissItemIndex:
        with Path(meta_path).open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        obj = cls(dim=meta["dim"], nlist=meta["nlist"])
        obj.index = faiss.read_index(index_path)
        obj.aids = np.asarray(meta["aids"], dtype="int64")
        return obj
