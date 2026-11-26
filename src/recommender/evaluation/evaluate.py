"""Score the frozen test split and write the ``results/`` artefacts.

Loads the artefacts produced by ``recommender.train.fit_and_save`` (no refitting), runs the full
ablation ladder on the frozen test pairs, computes bootstrap CIs and slice metrics, runs the
labelled offline replay / simulated A/B, and writes ``metrics.json``, ``experiment_summary.csv``
and ``ablation_results.csv``.

Every number is measured on the given split. ``dataset`` records real-otto vs synthetic-fixture.
"""

from __future__ import annotations

import csv
import json
import platform
import sys
from pathlib import Path

import pandas as pd

from recommender import __version__
from recommender.candidates.pipeline import CandidatePipeline
from recommender.data.split import Splits, make_eval_pairs
from recommender.evaluation import predictors as P
from recommender.evaluation.metrics import bootstrap_recall_ci, evaluate_predictions
from recommender.evaluation.replay import replay_ips, simulated_ab
from recommender.features.build import CORE_FEATURE_IDX, FEATURE_NAMES
from recommender.logging import get_logger
from recommender.ranking.lightgbm_ranker import LightGBMRanker

log = get_logger(__name__)

LADDER = ["popularity", "covisitation", "covis+emb", "+ranker", "+extra_features"]


def _session_lengths(df: pd.DataFrame) -> dict[int, int]:
    return df.groupby("session").size().to_dict()


def evaluate_from_artifacts(
    df: pd.DataFrame,
    cfg: dict,
    splits: Splits,
    lock_payload: dict,
    artifacts_dir: str,
    results_dir: str,
    dataset_label: str,
    mlflow_log: bool = False,
) -> dict:
    k = cfg["evaluation"]["k"]
    seed = cfg.get("seed", 42)
    n_boot = cfg["evaluation"]["bootstrap_samples"]
    art = Path(artifacts_dir)
    res = Path(results_dir)
    res.mkdir(parents=True, exist_ok=True)

    pipeline = CandidatePipeline.load(str(art / "candidates"), cfg)
    ranker_core = LightGBMRanker.load(str(art / "ranker_core.txt"))
    ranker_full = LightGBMRanker.load(str(art / "ranker_full.txt"))

    test_pairs = make_eval_pairs(df, splits.test)
    if not test_pairs:
        raise RuntimeError("no evaluable test sessions (need >=2 events with a held-out label)")
    labels_by_session = {sid: p["labels"] for sid, p in test_pairs.items()}
    session_len = _session_lengths(df)
    log.info("test_eval_pairs", n=len(test_pairs))

    preds = {
        "popularity": P.predict_popularity(test_pairs, pipeline, k),
        "covisitation": P.predict_covis(test_pairs, pipeline, k),
        "covis+emb": P.predict_covis_emb(test_pairs, pipeline, k),
        "+ranker": P.predict_ranker(test_pairs, pipeline, ranker_core, k, CORE_FEATURE_IDX),
        "+extra_features": P.predict_ranker(test_pairs, pipeline, ranker_full, k),
    }
    rung_metrics = {
        rung: evaluate_predictions(p, labels_by_session, k) for rung, p in preds.items()
    }
    bootstrap = {
        rung: {
            etype: bootstrap_recall_ci(p, labels_by_session, etype, k, n_boot, seed)
            for etype in cfg["evaluation"]["event_types"]
        }
        for rung, p in preds.items()
    }

    # Slices
    cold_max = cfg["evaluation"]["cold_start_max_events"]
    long_min = cfg["evaluation"]["long_session_min_events"]
    cold_sids = {s for s, pr in test_pairs.items() if len(pr["prefix"]) <= cold_max}
    long_sids = {s for s in test_pairs if session_len.get(s, 0) >= long_min}
    slices = {}
    for name, sids in [("cold_start", cold_sids), ("long_session", long_sids)]:
        if not sids:
            slices[name] = {"n_sessions": 0}
            continue
        m = evaluate_predictions(
            {s: preds["+extra_features"][s] for s in sids},
            {s: labels_by_session[s] for s in sids},
            k,
        )
        m["n_sessions"] = len(sids)
        slices[name] = m

    # Labelled offline replay + simulated A/B
    pop_order = [a for a, _ in pipeline.pop.candidates([], 100)]
    ab = simulated_ab(labels_by_session, preds["popularity"], preds["+extra_features"], k, seed)
    ips = replay_ips(labels_by_session, preds["+extra_features"], pop_order, k, seed)

    results = {
        "dataset": dataset_label,
        "k": k,
        "seed": seed,
        "package_version": __version__,
        "config_name": cfg.get("_config_name", "unknown"),
        "split": {
            "counts": splits.counts(),
            "boundaries": lock_payload.get("boundaries"),
            "test_sha256": lock_payload.get("hashes", {}).get("test_sha256"),
        },
        "sample": {
            "sample_mode": cfg["data"].get("sample_mode", "prefix"),
            "session_stride": cfg["data"].get("session_stride"),
            "sample_sessions": cfg["data"].get("sample_sessions"),
            "sessions": int(df["session"].nunique()),
            "events": int(len(df)),
        },
        "n_test_eval_sessions": len(test_pairs),
        "ladder": LADDER,
        "metrics": rung_metrics,
        "bootstrap_recall_ci": bootstrap,
        "slices": slices,
        "experiment_replay": {"simulated_ab": ab, "ips_replay": ips},
        "feature_importance_full": ranker_full.feature_importance(),
        "reproducibility": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "feature_names": FEATURE_NAMES,
            "lightgbm_params": dict(cfg["ranking"]["lightgbm"], seed=seed),
        },
    }

    _write_json(res / "metrics.json", results)
    _write_summary_csv(res / "experiment_summary.csv", rung_metrics, k, dataset_label)
    _write_ablation_csv(res / "ablation_results.csv", rung_metrics, k)
    if mlflow_log:
        _log_mlflow(cfg, results)

    log.info(
        "evaluation_done",
        dataset=dataset_label,
        weighted_full=round(rung_metrics["+extra_features"][f"recall@{k}_weighted"], 4),
    )
    return results


def _write_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")


def _write_summary_csv(path: Path, rung_metrics: dict, k: int, dataset_label: str) -> None:
    cols = [
        "dataset",
        "rung",
        f"recall@{k}_weighted",
        f"recall@{k}_clicks",
        f"recall@{k}_carts",
        f"recall@{k}_orders",
        f"mrr@{k}_clicks",
        f"mrr@{k}_carts",
        f"mrr@{k}_orders",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for rung, m in rung_metrics.items():
            w.writerow([dataset_label, rung] + [round(m[c], 6) for c in cols[2:]])


def _write_ablation_csv(path: Path, rung_metrics: dict, k: int) -> None:
    key = f"recall@{k}_weighted"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rung", key, "delta_vs_previous"])
        prev = None
        for rung in LADDER:
            val = rung_metrics[rung][key]
            delta = "" if prev is None else round(val - prev, 6)
            w.writerow([rung, round(val, 6), delta])
            prev = val


def _log_mlflow(cfg: dict, results: dict) -> None:
    try:
        import mlflow
    except ImportError:
        log.warning("mlflow_missing")
        return
    from recommender.tracking import ensure_tracking_backend

    tracking_uri = cfg["mlflow"]["tracking_uri"]
    ensure_tracking_backend(tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    k = results["k"]
    with mlflow.start_run(run_name=f"eval-{results['dataset']}"):
        mlflow.log_param("dataset", results["dataset"])
        mlflow.log_param("seed", results["seed"])
        for rung, m in results["metrics"].items():
            safe = rung.replace("+", "plus_").replace("@", "_").replace("/", "_")
            mlflow.log_metric(f"{safe}_recall_weighted", m[f"recall@{k}_weighted"])
            for etype in ("clicks", "carts", "orders"):
                mlflow.log_metric(f"{safe}_recall_{etype}", m[f"recall@{k}_{etype}"])
