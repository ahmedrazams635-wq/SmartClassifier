"""API tests.

These require `fastapi` and `httpx` (used by Starlette's TestClient). Both
are declared in requirements.txt; if they are not installed in the current
environment the whole module is skipped rather than failing, so the rest of
the suite (preprocessing/training/prediction) still runs cleanly.
"""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def client(trained_artifacts):
    from app.main import app

    with TestClient(app) as c:
        yield c


def test_health_when_model_loaded(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert set(body["class_names"]) == {"cats", "dogs"}


def test_health_when_model_not_loaded(isolated_model_dir):
    # No trained_artifacts fixture here, so the isolated model dir is empty
    # and the app should start in a degraded state instead of crashing.
    from app.main import app

    with TestClient(app) as c:
        resp = c.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["model_loaded"] is False


def test_predict_single(client):
    resp = client.post("/predict", json={"text": "The kitten loves to play with the cat every day."})
    assert resp.status_code == 200
    body = resp.json()
    assert body["category"] in {"cats", "dogs"}


def test_predict_rejects_empty_text(client):
    resp = client.post("/predict", json={"text": ""})
    assert resp.status_code == 422


def test_predict_rejects_whitespace_only_text(client):
    resp = client.post("/predict", json={"text": "   "})
    assert resp.status_code == 422


def test_predict_batch(client):
    resp = client.post(
        "/predict/batch",
        json={
            "texts": [
                "The puppy loves to play fetch with the retriever every day.",
                "The cat loves to play with the kitten every day.",
            ]
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["predictions"]) == 2


def test_predict_batch_rejects_empty_list(client):
    resp = client.post("/predict/batch", json={"texts": []})
    assert resp.status_code == 422


def test_predict_batch_rejects_oversized_list(client):
    resp = client.post("/predict/batch", json={"texts": ["hello"] * 101})
    assert resp.status_code == 422


def test_predict_returns_503_when_model_not_loaded(isolated_model_dir):
    from app.main import app

    with TestClient(app) as c:
        resp = c.post("/predict", json={"text": "anything at all"})
    assert resp.status_code == 503
