"""Streamlit app that asks the API for predictions. Start the API first."""

import os
import sys
from pathlib import Path

import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ui import show_page  # noqa: E402

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
MAX_CHARS = 10_000

st.set_page_config(page_title="Read Between the Lines", layout="wide")


def post(path, body):
    try:
        response = requests.post(f"{API_URL}{path}", json=body, timeout=120)
        response.raise_for_status()
    except requests.RequestException as error:
        st.error(f"The API did not answer: {error}")
        st.stop()
    return response


def predict(text):
    return post("/predict_all", {"text": text}).json()


def explain(text, model):
    return post("/explain", {"text": text, "model_type": model}).text


show_page(predict, explain, MAX_CHARS)
