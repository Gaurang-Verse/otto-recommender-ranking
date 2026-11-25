"""Run the fixture pipeline once in an isolated scratch directory and print one JSON record.

Used for the reproducibility experiments recorded in results/repro_experiment.jsonl. Nothing in
the tracked results/, data/splits/ or artifacts/ is touched (all outputs go to --out).

    python scripts/repro_experiment.py --label B1 --workers 1 --out /tmp/repro_B1
    PYTHONHASHSEED=1 python scripts/repro_experiment.py --label C1 --workers 1 --n-jobs 1 --out /tmp/c1
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import shutil
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--workers", type=int, required=True, help="Word2Vec workers")
    ap.add_argument("--n-jobs", type=int, default=None, help="LightGBM n_jobs (default: config)")
    ap.add_argument("--out", required=True, help="scratch output directory (recreated)")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    cfg = (
        "extends: config/fixture.yaml\n"
        f"candidates:\n  embedding:\n    workers: {args.workers}\n"
        f"data:\n  splits_dir: {out}/splits\n"
        f"serving:\n  artifacts_dir: {out}/artifacts\n  item_store: {out}/artifacts/item_store.sqlite\n"
        f"evaluation:\n  results_dir: {out}/results\n"
    )
    if args.n_jobs is not None:
        cfg += f"ranking:\n  lightgbm:\n    n_jobs: {args.n_jobs}\n"
    (out / "cfg.yaml").write_text(cfg)

    from recommender.cli import main as otto_main

    buf = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(buf):
        sys.argv = ["otto", "--config", str(out / "cfg.yaml"), "all", "--no-mlflow"]
        otto_main()
    wall = time.time() - t0

    rows = None
    for line in buf.getvalue().splitlines():
        if line.startswith("{") and '"fit_and_save_done"' in line:
            rows = json.loads(line)["train_rows"]
    with (out / "results" / "ablation_results.csv").open() as fh:
        recall = {r["rung"]: float(r["recall@20_weighted"]) for r in csv.DictReader(fh)}
    print(
        json.dumps(
            {"label": args.label, "train_rows": rows, "wall_s": round(wall, 1), "recall": recall}
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
