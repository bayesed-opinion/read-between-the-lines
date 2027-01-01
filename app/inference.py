"""Loads the three detectors and runs them. Used by the Streamlit app and the API."""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import transformers
from torch import nn

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
CLASS_NAMES = ["Human", "AI"]
MAX_CHARS = 10_000
LSTM_TOKENS = 350


class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.linear = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        _, (hidden, _) = self.lstm(self.embedding(x))
        return self.sigmoid(self.linear(hidden[-1]))


def clean_text(text):
    """The same cleaning as in training: lower case, single spaces."""
    return re.sub(r"\s+", " ", text.lower())


def encode(text, vocab, max_len=LSTM_TOKENS):
    """Word ids, cut or padded with zeros at the end to max_len."""
    unknown = vocab.get("<UNK>", 0)
    ids = [vocab.get(word, unknown) for word in clean_text(text).split()][:max_len]
    return ids + [0] * (max_len - len(ids))


def to_result(probabilities):
    """Label and confidence from the probabilities of Human and AI."""
    human, ai = (float(p) for p in probabilities)
    return {"label": "AI" if ai > 0.5 else "Human", "confidence": max(human, ai)}


@dataclass
class Detector:
    tfidf: Any
    lr: Any
    vocab: dict
    lstm: nn.Module
    tokenizer: Any
    bert: Any
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    def lr_probabilities(self, texts):
        return self.lr.predict_proba(self.tfidf.transform([text.lower() for text in texts]))

    def lstm_probabilities(self, texts):
        rows = []
        for text in texts:
            ids = torch.tensor([encode(text, self.vocab)]).to(self.device)
            with torch.no_grad():
                ai = self.lstm(ids).item()
            rows.append([1 - ai, ai])
        return np.array(rows)

    def bert_probabilities(self, texts):
        inputs = self.tokenizer(
            list(texts), padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            logits = self.bert(**inputs).logits
        return torch.softmax(logits, dim=1).cpu().numpy()

    @property
    def models(self):
        return {"lr": self.lr_probabilities, "lstm": self.lstm_probabilities, "bert": self.bert_probabilities}

    def predict_all(self, text):
        return {name: to_result(probabilities([text])[0]) for name, probabilities in self.models.items()}

    def explain(self, text, model):
        """LIME explanation of one model's score, as an HTML page."""
        from lime.lime_text import LimeTextExplainer

        explanation = LimeTextExplainer(class_names=CLASS_NAMES).explain_instance(
            text, self.models[model], num_features=10, labels=(1,), num_samples=100
        )
        return explanation.as_html()


def load_detector(folder=MODELS_DIR, device="cpu"):
    folder, device = Path(folder), torch.device(device)
    vocab = torch.load(folder / "vocab.pth", map_location=device, weights_only=True)
    lstm = LSTMModel(len(vocab))
    lstm.load_state_dict(torch.load(folder / "lstm_model.pth", map_location=device, weights_only=True))
    return Detector(
        tfidf=joblib.load(folder / "tfidf_vectorizer.joblib"),
        lr=joblib.load(folder / "logistic_regression_model.joblib"),
        vocab=vocab,
        lstm=lstm.to(device).eval(),
        tokenizer=transformers.AutoTokenizer.from_pretrained(folder),
        bert=transformers.AutoModelForSequenceClassification.from_pretrained(folder).to(device).eval(),
        device=device,
    )
