"""LightGBM LambdaRank wrapper for the ranking stage."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from recommender import runtime
from recommender.features.build import FEATURE_NAMES
from recommender.logging import get_logger

log = get_logger(__name__)


class LightGBMRanker:
    def __init__(self, params: dict | None = None, feature_names: list[str] | None = None):
        self.params = params or {}
        self.model: lgb.LGBMRanker | None = None
        self.feature_names = (
            list(feature_names) if feature_names is not None else list(FEATURE_NAMES)
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        group: list[int],
        eval_set: tuple[np.ndarray, np.ndarray, list[int]] | None = None,
    ) -> LightGBMRanker:
        p = dict(self.params)
        eval_at = p.pop("eval_at", [20])
        self.model = lgb.LGBMRanker(
            objective=p.get("objective", "lambdarank"),
            metric=p.get("metric", "ndcg"),
            n_estimators=p.get("n_estimators", 300),
            learning_rate=p.get("learning_rate", 0.05),
            num_leaves=p.get("num_leaves", 63),
            min_child_samples=p.get("min_child_samples", 20),
            subsample=p.get("subsample", 0.8),
            colsample_bytree=p.get("colsample_bytree", 0.8),
            reg_lambda=p.get("lambda_l2", 1.0),
            random_state=p.get("seed", 42),
            n_jobs=runtime.lightgbm_n_jobs(p.get("n_jobs")),
            verbose=-1,
        )
        fit_kwargs: dict = {"group": group, "eval_at": eval_at}
        callbacks = [lgb.log_evaluation(period=0)]
        if eval_set is not None:
            Xv, yv, gv = eval_set
            if len(yv) > 0:
                fit_kwargs["eval_set"] = [(Xv, yv)]
                fit_kwargs["eval_group"] = [gv]
                callbacks.append(lgb.early_stopping(stopping_rounds=30, verbose=False))
        self.model.fit(X, y, feature_name=self.feature_names, callbacks=callbacks, **fit_kwargs)
        log.info("ranker_fit", n=len(y), groups=len(group), best_iter=self.model.best_iteration_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("ranker not fitted")
        if len(X) == 0:
            return np.empty((0,), dtype="float32")
        return self.model.predict(X)

    def feature_importance(self) -> dict[str, float]:
        if self.model is None:
            return {}
        imp = self.model.feature_importances_
        return {n: float(v) for n, v in zip(self.feature_names, imp, strict=False)}

    def save(self, path: str) -> None:
        if self.model is None:
            raise RuntimeError("nothing to save")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.model.booster_.save_model(path)
        with Path(path + ".meta.json").open("w", encoding="utf-8") as fh:
            json.dump({"feature_names": self.feature_names, "params": self.params}, fh)

    @classmethod
    def load(cls, path: str) -> LightGBMRanker:
        obj = cls()
        booster = lgb.Booster(model_file=path)
        # Wrap the booster for predict; store directly.
        obj.model = _BoosterRanker(booster)
        meta_path = Path(path + ".meta.json")
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as fh:
                meta = json.load(fh)
            obj.feature_names = meta["feature_names"]
            obj.params = meta["params"]
        return obj


class _BoosterRanker:
    """Minimal adapter so a loaded Booster supports ``.predict`` and ``.feature_importances_``."""

    def __init__(self, booster: lgb.Booster):
        self.booster_ = booster
        self.best_iteration_ = booster.best_iteration

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.booster_.predict(X)

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.booster_.feature_importance()
