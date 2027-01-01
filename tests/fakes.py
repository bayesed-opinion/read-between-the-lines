"""Tiny stand-ins for the trained models, so tests need no model files."""

import numpy as np
import torch
from inference import Detector, LSTMModel

VOCAB = {"<PAD>": 0, "<UNK>": 1, "hello": 2, "world": 3}


class FakeVectorizer:
    def transform(self, texts):
        self.texts = texts
        return np.zeros((len(texts), 1))


class FakeClassifier:
    def predict_proba(self, features):
        return np.tile([0.2, 0.8], (features.shape[0], 1))


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    def __call__(self, texts, **options):
        self.options = options
        return FakeBatch(n=len(texts))


class FakeBert:
    def __call__(self, n):
        return type("Output", (), {"logits": torch.tensor([[2.0, 0.0]] * n)})()


def make_detector():
    return Detector(
        tfidf=FakeVectorizer(), lr=FakeClassifier(), vocab=VOCAB, lstm=LSTMModel(len(VOCAB), 4, 4).eval(),
        tokenizer=FakeTokenizer(), bert=FakeBert(),
    )
