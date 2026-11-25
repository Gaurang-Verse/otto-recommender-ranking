"""Unit tests for ranking metrics with hand-computed expected values."""

from __future__ import annotations

from recommender.evaluation.metrics import evaluate_predictions


def test_recall_and_mrr_exact():
    # One session; clicks label {5}, predicted at rank 2 -> recall=1/1, mrr=1/2.
    preds = {1: [9, 5, 7, 2]}
    labels = {1: {"clicks": [5], "carts": [], "orders": []}}
    out = evaluate_predictions(preds, labels, k=20)
    assert out["recall@20_clicks"] == 1.0
    assert abs(out["mrr@20_clicks"] - 0.5) < 1e-9
    # no carts/orders labels -> those recalls default to 0
    assert out["recall@20_carts"] == 0.0


def test_recall_denominator_is_min_k_labels():
    # labels has 3 orders, predicted hits 2 of them in top-2, k=2 -> recall = 2/min(2,3)=1.0
    preds = {1: [1, 2]}
    labels = {1: {"clicks": [], "carts": [], "orders": [1, 2, 3]}}
    out = evaluate_predictions(preds, labels, k=2)
    assert out["recall@2_orders"] == 1.0


def test_weighted_combination():
    preds = {1: [1]}
    labels = {1: {"clicks": [1], "carts": [1], "orders": [1]}}
    out = evaluate_predictions(preds, labels, k=20)
    # all three recalls = 1 -> weighted = 0.1+0.3+0.6 = 1.0
    assert abs(out["recall@20_weighted"] - 1.0) < 1e-9
