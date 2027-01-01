"""HTTP API. Run from the project folder: uvicorn app.backend.main:app"""

from functools import lru_cache
from typing import Annotated, Literal

import torch
from fastapi import Depends, FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.inference import MAX_CHARS, Detector, load_detector

app = FastAPI(title="Read Between the Lines")


@lru_cache
def get_detector() -> Detector:
    return load_detector(device="cuda" if torch.cuda.is_available() else "cpu")


Models = Annotated[Detector, Depends(get_detector)]


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)


class ExplainRequest(TextRequest):
    model_type: Literal["lr", "lstm", "bert"]


@app.post("/predict_all")
def predict_all(request: TextRequest, detector: Models):
    return detector.predict_all(request.text)


@app.post("/explain", response_class=HTMLResponse)
def explain(request: ExplainRequest, detector: Models):
    return detector.explain(request.text, request.model_type)
