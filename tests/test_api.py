"""API tests: health, readiness, /recommend happy path and validation errors."""

from __future__ import annotations

import copy

import pytest
from fastapi.testclient import TestClient

import recommender.serving.app as appmod
from recommender.config import load_config
from recommender.data.split import temporal_split
from recommender.data.synthetic import generate_fixture
from recommender.serving.service import RecommenderService
from recommender.train import fit_and_save


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api_artifacts")
    df = generate_fixture(
        n_sessions=1800, n_items=300, seed=11
    )  # >3 days of start times, required by the split guard
    cfg = load_config("config/fixture.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["_config_name"] = "config/fixture.yaml"
    cfg["candidates"]["embedding"].update(epochs=2, vector_size=16, workers=1)
    cfg["ranking"]["lightgbm"]["n_estimators"] = 40
    cfg["serving"]["artifacts_dir"] = str(tmp / "artifacts")
    cfg["serving"]["item_store"] = str(tmp / "artifacts" / "item_store.sqlite")

    sp = temporal_split(df, cfg["data"]["val_days"], cfg["data"]["test_days"])
    fit_and_save(df, cfg, sp, cfg["serving"]["artifacts_dir"], mlflow_log=False)

    service = RecommenderService.load(cfg["serving"]["artifacts_dir"], cfg)
    # Inject the service and neutralise the env-based startup loader.
    appmod._STATE["service"] = service
    appmod._STATE["error"] = None
    appmod._load_service = lambda: None

    with TestClient(appmod.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_ready(client):
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json()["ready"] is True


def test_metrics_endpoint(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert b"otto_recommend_requests_total" in r.content


def test_recommend_happy_path(client):
    payload = {
        "session_events": [
            {"aid": 3, "ts": 1661200050000, "type": "clicks"},
            {"aid": 3, "ts": 1661200060000, "type": "carts"},
        ],
        "top_n": 20,
    }
    r = client.post("/recommend", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert len(body["recommendations"]) <= 20
    assert body["n_candidates"] >= 0
    if body["recommendations"]:
        assert {"aid", "score", "sources"} <= set(body["recommendations"][0])


def test_recommend_rejects_empty_events(client):
    r = client.post("/recommend", json={"session_events": [], "top_n": 20})
    assert r.status_code == 422


def test_recommend_rejects_bad_type(client):
    payload = {"session_events": [{"aid": 1, "ts": 1, "type": "wishlist"}]}
    r = client.post("/recommend", json=payload)
    assert r.status_code == 422
