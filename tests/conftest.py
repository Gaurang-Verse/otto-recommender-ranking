"""Shared pytest fixtures: a small synthetic dataset and config, trained once per session."""

from __future__ import annotations

import pytest

from recommender.config import load_config
from recommender.data.split import temporal_split
from recommender.data.synthetic import generate_fixture


@pytest.fixture(scope="session")
def small_df():
    # Enough sessions that the day-sized temporal tail still leaves a majority for training.
    return generate_fixture(n_sessions=4000, n_items=500, seed=7)


@pytest.fixture(scope="session")
def cfg():
    c = load_config("config/fixture.yaml")
    c["_config_name"] = "config/fixture.yaml"
    # Keep tests fast.
    c["candidates"]["embedding"]["epochs"] = 2
    c["candidates"]["embedding"]["vector_size"] = 16
    c["candidates"]["embedding"]["workers"] = 1
    c["ranking"]["lightgbm"]["n_estimators"] = 40
    c["evaluation"]["bootstrap_samples"] = 30
    return c


@pytest.fixture(scope="session")
def splits(small_df, cfg):
    return temporal_split(small_df, cfg["data"]["val_days"], cfg["data"]["test_days"])
