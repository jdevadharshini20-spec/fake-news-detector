"""FastAPI service exposing the trained model.

Run:  uvicorn fakenews.api:app --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .predictor import load_predictor

logger = logging.getLogger("fakenews.api")
_state: dict = {"predictor": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _state["predictor"] = load_predictor()
        logger.info("Loaded model: %s", _state["predictor"].name)
    except FileNotFoundError as exc:
        logger.warning("Starting without a model: %s", exc)
    yield
    _state["predictor"] = None


app = FastAPI(
    title="Fake News Detection API",
    description="Classifies a news article as REAL or FAKE.",
    version=__version__,
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=50_000, description="Article text")


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=100)


class Prediction(BaseModel):
    label: str
    confidence: float
    fake_probability: float


def get_predictor():
    predictor = _state["predictor"]
    if predictor is None:
        raise HTTPException(503, "Model not loaded. Train a model first (see README).")
    return predictor


PredictorDep = Annotated[object, Depends(get_predictor)]


@app.get("/health")
def health() -> dict:
    predictor = _state["predictor"]
    return {
        "status": "ok",
        "model_loaded": predictor is not None,
        "model": getattr(predictor, "name", None),
    }


@app.post("/predict", response_model=Prediction)
def predict(request: PredictRequest, predictor: PredictorDep) -> dict:
    return predictor.predict([request.text])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(request: BatchRequest, predictor: PredictorDep) -> list[dict]:
    return predictor.predict(request.texts)
