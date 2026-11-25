"""Time item2vec (Word2Vec) training at workers=1 versus workers=4 on synthetic sessions.

    python scripts/bench_word2vec.py --sessions 200000

Prints the fit time of two runs per setting. Informational: it measures speed only. The cost on
real OTTO data is UNVERIFIED until a real dry run measures it (artifacts/<run>/timings.json).
"""

from __future__ import annotations

import argparse
import time

from recommender.candidates.embedding import EmbeddingCandidates
from recommender.data.synthetic import generate_fixture


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions", type=int, default=200_000)
    ap.add_argument("--items", type=int, default=20_000)
    args = ap.parse_args()

    df = generate_fixture(n_sessions=args.sessions, n_items=args.items, seed=7)
    print(f"sessions={args.sessions} events={len(df)}")
    for workers in (1, 4):
        times = []
        for _ in range(2):
            t0 = time.perf_counter()
            EmbeddingCandidates(vector_size=64, epochs=5, workers=workers, seed=42).fit(df)
            times.append(round(time.perf_counter() - t0, 1))
        print(f"workers={workers}: fit seconds {times}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
