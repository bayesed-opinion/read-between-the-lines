import pytest
from fakes import make_detector
from fastapi.testclient import TestClient

from app.backend.main import MAX_CHARS, app, get_detector


@pytest.fixture
def client():
    app.dependency_overrides[get_detector] = make_detector
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_predict(client):
    response = client.post("/predict_all", json={"text": "hello world"})
    assert response.status_code == 200
    assert response.json()["lr"] == {"label": "AI", "confidence": 0.8}


@pytest.mark.parametrize("path", ["/predict_all", "/explain"])
@pytest.mark.parametrize("text", ["", "a" * (MAX_CHARS + 1)])
def test_empty_and_long_texts_are_refused(client, path, text):
    assert client.post(path, json={"text": text, "model_type": "lr"}).status_code == 422


def test_explain_takes_the_text_in_the_body(client):
    body = {"text": "hello world", "model_type": "lr"}
    assert client.post("/explain", json=body).status_code == 200
    assert client.get("/explain", params=body).status_code == 405


def test_unknown_model_is_refused(client):
    assert client.post("/explain", json={"text": "hello", "model_type": "gpt"}).status_code == 422
