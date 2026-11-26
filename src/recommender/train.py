"""Fit Stage-1 candidates and Stage-2 rankers, and persist all serving artefacts.

Separated from evaluation so ``make train`` produces artefacts and ``make eval`` only *reads* them
and scores the frozen test split. Two rankers are trained: ``ranker_core`` (candidate-source
features only, the ``+ranker`` ablation rung) and ``ranker_full`` (all features, the
``+extra_features`` rung, and the model used in serving).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from recommender.candidates.pipeline import CandidatePipeline
from recommender.data.split import Splits, make_eval_pairs, train_events
from recommender.features.build import CORE_FEATURE_IDX, CORE_FEATURES, FEATURE_NAMES
from recommender.logging import get_logger
from recommender.ranking.dataset import build_dataset
from recommender.ranking.lightgbm_ranker import LightGBMRanker
from recommender.serving.item_store import ItemStore

log = get_logger(__name__)


def fit_and_save(
    df: pd.DataFrame,
    cfg: dict,
    splits: Splits,
    artifacts_dir: str,
    mlflow_log: bool = False,
) -> dict:
    seed = cfg.get("seed", 42)
    art = Path(artifacts_dir)
    art.mkdir(parents=True, exist_ok=True)
    # Only train sessions' events BEFORE the validation boundary may fit anything (ADR-017).
    # Val and test sessions are never used for fitting.
    train_df = train_events(df, splits)

    # Stage 1
    pipeline = CandidatePipeline.fit(train_df, cfg)
    pipeline.save(str(art / "candidates"))

    # Item store for serving metadata
    ItemStore.build(train_df, cfg["serving"]["item_store"])

    # Ranking datasets
    train_pairs = make_eval_pairs(train_df, splits.train)  # clipped; <2 events -> skipped
    val_pairs = make_eval_pairs(df, splits.val)
    train_ds = build_dataset(train_pairs, pipeline, training=True)
    val_ds = build_dataset(val_pairs, pipeline, training=False)

    lgb_params = dict(cfg["ranking"]["lightgbm"], seed=seed)
    val_core = (val_ds.X[:, CORE_FEATURE_IDX], val_ds.y, val_ds.group) if len(val_ds.y) else None
    val_full = (val_ds.X, val_ds.y, val_ds.group) if len(val_ds.y) else None

    ranker_core = LightGBMRanker(lgb_params, feature_names=CORE_FEATURES).fit(
        train_ds.X[:, CORE_FEATURE_IDX], train_ds.y, train_ds.group, eval_set=val_core
    )
    ranker_full = LightGBMRanker(lgb_params, feature_names=FEATURE_NAMES).fit(
        train_ds.X, train_ds.y, train_ds.group, eval_set=val_full
    )
    ranker_core.save(str(art / "ranker_core.txt"))
    ranker_full.save(str(art / "ranker_full.txt"))

    # Timing evidence lives next to the model, NOT in results/ (results must be byte-identical
    # across identical runs; a wall-clock time never is).
    (art / "timings.json").write_text(
        json.dumps(
            {
                "word2vec_fit_seconds": pipeline.emb.fit_seconds,
                "word2vec_workers": cfg["candidates"]["embedding"]["workers"],
                "train_sessions": len(set(splits.train)),
                "train_events": int(len(train_df)),
            },
            indent=2,
        )
        + "\n"
    )

    log.info(
        "fit_and_save_done",
        artifacts=str(art),
        train_rows=int(len(train_ds.y)),
        val_rows=int(len(val_ds.y)),
    )

    if mlflow_log:
        _log_params(cfg, lgb_params, splits)

    return {
        "artifacts_dir": str(art),
        "train_rows": int(len(train_ds.y)),
        "val_rows": int(len(val_ds.y)),
        "feature_importance_full": ranker_full.feature_importance(),
    }


def _log_params(cfg: dict, lgb_params: dict, splits: Splits) -> None:
    try:
        import mlflow
    except ImportError:
        return
    from recommender.tracking import ensure_tracking_backend

    tracking_uri = cfg["mlflow"]["tracking_uri"]
    ensure_tracking_backend(tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name="train", nested=False):
        mlflow.log_params({f"lgb_{k}": v for k, v in lgb_params.items()})
        mlflow.log_params({f"split_{k}": v for k, v in splits.counts().items()})
