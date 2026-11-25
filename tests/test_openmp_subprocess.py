"""Regression test for the macOS OpenMP crash (FAILURES.md, ADR-010).

faiss search followed by a multi-row LightGBM fit/predict used to SIGSEGV on Apple Silicon (three
libomp copies in one process). It runs in a subprocess, with default threading, so a crash fails
this test instead of killing the pytest process. It makes no platform assumption: on Linux it
simply checks the same sequence works. The macOS fix itself is ``make fix-openmp``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

SCRIPT = textwrap.dedent(
    """
    import numpy as np
    import sklearn  # noqa: F401  (a third libomp on macOS wheels)
    from recommender.candidates.faiss_index import FaissItemIndex
    from recommender.ranking.lightgbm_ranker import LightGBMRanker

    rng = np.random.default_rng(0)
    vecs = rng.random((2000, 16), dtype=np.float32)
    idx = FaissItemIndex(dim=16).build(vecs, np.arange(2000))
    assert len(idx.search(vecs[0], 5)) == 5

    X = rng.random((600, 8))
    y = rng.integers(0, 3, 600)
    ranker = LightGBMRanker({"n_estimators": 20}, feature_names=[f"f{i}" for i in range(8)])
    ranker.fit(X, y, [20] * 30)
    assert len(ranker.model.predict(X)) == 600
    print("ok")
    """
)


def test_faiss_then_lightgbm_does_not_crash():
    # Default threading: no cap variables, so this exercises library-default OpenMP behaviour.
    env = {k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "OTTO_OMP_THREADS")}
    for _ in range(2):
        proc = subprocess.run(
            [sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=180, env=env
        )
        assert proc.returncode == 0, f"exit {proc.returncode}\n{proc.stderr[-2000:]}"
        assert proc.stdout.strip().endswith("ok")
