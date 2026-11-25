"""Regression gate: run the full fit+eval on the deterministic fixture and assert the ablation
ladder behaves sanely. This is the CI gate that guards against pipeline regressions.
"""

from __future__ import annotations

import copy

from recommender.data.split import freeze_splits, temporal_split
from recommender.evaluation.evaluate import LADDER, evaluate_from_artifacts
from recommender.train import fit_and_save


def test_full_pipeline_regression(small_df, cfg, tmp_path):
    c = copy.deepcopy(cfg)
    c["serving"]["artifacts_dir"] = str(tmp_path / "artifacts")
    c["serving"]["item_store"] = str(tmp_path / "artifacts" / "item_store.sqlite")

    sp = temporal_split(small_df, c["data"]["val_days"], c["data"]["test_days"])
    lock = freeze_splits(sp, tmp_path / "splits.lock", "config/fixture.yaml", c["seed"])

    fit_and_save(small_df, c, sp, c["serving"]["artifacts_dir"], mlflow_log=False)
    results = evaluate_from_artifacts(
        small_df,
        c,
        sp,
        lock,
        artifacts_dir=c["serving"]["artifacts_dir"],
        results_dir=str(tmp_path / "results"),
        dataset_label="synthetic-fixture",
        mlflow_log=False,
    )

    m = results["metrics"]
    assert results["ladder"] == LADDER
    assert set(m) == set(LADDER)

    # Every reported recall/mrr is a valid probability.
    for rung in LADDER:
        for key, val in m[rung].items():
            if key.startswith(("recall@", "mrr@")):
                assert 0.0 <= val <= 1.0, f"{rung}.{key}={val} out of range"

    # Co-visitation must beat global popularity on this structured fixture (the core signal).
    k = results["k"]
    assert m["covisitation"][f"recall@{k}_weighted"] > m["popularity"][f"recall@{k}_weighted"]

    # Candidate-generation rungs are a strict subset ladder: +emb >= covis (within noise).
    assert (
        m["covis+emb"][f"recall@{k}_weighted"] >= m["covisitation"][f"recall@{k}_weighted"] - 0.05
    )

    # Replay/AB are present and labelled as simulation.
    assert "SIMULATED" in results["experiment_replay"]["simulated_ab"]["note"]
    assert results["dataset"] == "synthetic-fixture"
