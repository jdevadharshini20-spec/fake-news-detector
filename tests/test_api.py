import pytest
from fastapi.testclient import TestClient

from fakenews.api import app, get_predictor
from fakenews.baselines import build_pipelines
from fakenews.data import make_synthetic
from fakenews.predictor import SklearnPredictor


@pytest.fixture()
def client():
    df = make_synthetic(400)
    pipe = build_pipelines(min_df=1)["logistic_regression"].fit(df["text"], df["label"])
    app.dependency_overrides[get_predictor] = lambda: SklearnPredictor(pipe)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health_endpoint():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_valid_schema(client):
    response = client.post(
        "/predict", json={"text": "shocking secret exposed hoax truth hiding banned"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in {"FAKE", "REAL"}
    assert 0.0 <= body["fake_probability"] <= 1.0


def test_predict_separates_obvious_examples(client):
    fake = client.post("/predict", json={"text": "shocking secret exposed hoax bombshell truth"})
    real = client.post(
        "/predict", json={"text": "government ministry officials said budget committee report"}
    )
    assert fake.json()["label"] == "FAKE"
    assert real.json()["label"] == "REAL"


def test_batch_endpoint(client):
    response = client.post(
        "/predict/batch",
        json={"texts": ["shocking secret hoax exposed truth", "government officials said report"]},
    )
    assert response.status_code == 200
    assert len(response.json()) == 2


def test_validation_rejects_short_text(client):
    assert client.post("/predict", json={"text": "hi"}).status_code == 422


def test_returns_503_when_no_model_loaded():
    app.dependency_overrides.clear()
    response = TestClient(app).post("/predict", json={"text": "some article text here"})
    assert response.status_code == 503
