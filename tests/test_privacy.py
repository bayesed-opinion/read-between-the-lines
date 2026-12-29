"""Submitted text must never be written to disk or shown to another visitor."""

from pathlib import Path

import joblib
import numpy as np
import torch
import transformers
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
SECRET = "my private medical letter"


class FakeVectorizer:
    def transform(self, texts):
        return np.zeros((len(texts), 1))


class FakeClassifier:
    def predict_proba(self, features):
        return np.tile([0.2, 0.8], (features.shape[0], 1))


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    def __call__(self, texts, **kwargs):
        return FakeBatch(n=1 if isinstance(texts, str) else len(texts))


class FakeBert:
    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, n):
        return type("Output", (), {"logits": torch.tensor([[0.0, 1.0]] * n)})()


def fake_torch_load(path, **kwargs):
    if "vocab" in str(path):
        return {"<PAD>": 0, "<UNK>": 1}
    embedding = torch.nn.Embedding(2, 128)
    lstm = torch.nn.LSTM(128, 128, batch_first=True)
    linear = torch.nn.Linear(128, 1)
    layers = {"embedding": embedding, "lstm": lstm, "linear": linear}
    return {f"{name}.{key}": value for name, layer in layers.items() for key, value in layer.state_dict().items()}


def open_app():
    return AppTest.from_file(str(ROOT / "app" / "cloud_app.py"), default_timeout=60).run()


def test_text_is_not_stored_or_shared(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch, "load", fake_torch_load)
    monkeypatch.setattr(joblib, "load", lambda path: FakeVectorizer() if "tfidf" in str(path) else FakeClassifier())
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    monkeypatch.setattr(transformers.AutoModelForSequenceClassification, "from_pretrained", lambda *a, **k: FakeBert())

    first = open_app()
    assert not first.exception
    first.text_area[0].set_value(SECRET)
    first.button[0].click().run()
    assert not first.exception

    second = open_app()
    assert not second.exception
    for position in range(len(second.button)):
        second.button[position].click().run()
    shown_to_second = "".join(frame.value.to_string() for frame in second.dataframe)
    assert SECRET not in shown_to_second
    assert list(tmp_path.iterdir()) == []

    assert len(first.dataframe) == 1
    assert SECRET not in first.dataframe[0].value.to_string()
    assert len(second.dataframe) == 0
