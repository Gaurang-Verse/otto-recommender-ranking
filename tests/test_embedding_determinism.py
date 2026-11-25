"""item2vec training is reproducible with workers=1 (measured: ADR-013, FAILURES.md)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from recommender.candidates.embedding import EmbeddingCandidates
from recommender.config import load_config


def _tiny_sessions() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for s in range(120):
        for t in range(8):
            rows.append({"session": s, "aid": int(rng.integers(0, 40)), "ts": 1000 * s + t})
    return pd.DataFrame(rows)


def _vectors(workers: int) -> dict[int, np.ndarray]:
    emb = EmbeddingCandidates(vector_size=8, epochs=2, workers=workers, seed=42)
    return emb.fit(_tiny_sessions()).vectors


def test_workers_1_gives_identical_vectors():
    a, b = _vectors(1), _vectors(1)
    assert a.keys() == b.keys()
    for aid in a:
        assert np.array_equal(a[aid], b[aid])


def test_fixture_config_uses_deterministic_workers():
    assert load_config("config/fixture.yaml")["candidates"]["embedding"]["workers"] == 1
