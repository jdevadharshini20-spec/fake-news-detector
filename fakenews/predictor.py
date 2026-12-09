"""Inference wrappers used by the API (and usable from a notebook)."""
from __future__ import annotations

import math
import os
from pathlib import Path

import joblib

from . import config
from .preprocess import clean_text


def _result(fake_probability: float) -> dict:
    fake_probability = float(min(max(fake_probability, 0.0), 1.0))
    label = "FAKE" if fake_probability >= 0.5 else "REAL"
    return {
        "label": label,
        "confidence": round(max(fake_probability, 1 - fake_probability), 4),
        "fake_probability": round(fake_probability, 4),
    }


class SklearnPredictor:
    """Wraps a fitted scikit-learn text Pipeline."""

    def __init__(self, pipeline, name: str = "baseline"):
        self.pipeline = pipeline
        self.name = name

    def predict(self, texts: list[str]) -> list[dict]:
        cleaned = [clean_text(t) for t in texts]
        if hasattr(self.pipeline, "predict_proba"):
            fake_idx = list(self.pipeline.classes_).index(1)
            probs = self.pipeline.predict_proba(cleaned)[:, fake_idx]
        else:
            # LinearSVC has no probabilities: squash the margin with a sigmoid.
            # This is an uncalibrated score, not a true probability.
            margins = self.pipeline.decision_function(cleaned)
            probs = [1 / (1 + math.exp(-float(m))) for m in margins]
        return [_result(p) for p in probs]


class TransformerPredictor:
    """Wraps a fine-tuned Hugging Face sequence-classification model."""

    name = "distilbert"

    def __init__(self, model_dir: Path):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        self.model.eval()

    def predict(self, texts: list[str]) -> list[dict]:
        cleaned = [clean_text(t) for t in texts]
        batch = self.tokenizer(
            cleaned, truncation=True, max_length=256, padding=True, return_tensors="pt"
        )
        with self._torch.no_grad():
            logits = self.model(**batch).logits
        probs = self._torch.softmax(logits, dim=-1)[:, 1].tolist()
        return [_result(p) for p in probs]


def load_predictor(model_type: str | None = None, models_dir: Path = config.MODELS_DIR):
    """Load the model chosen by MODEL_TYPE ('baseline' or 'transformer')."""
    model_type = (model_type or os.getenv("MODEL_TYPE", "baseline")).lower()
    models_dir = Path(models_dir)
    if model_type == "transformer":
        path = models_dir / "transformer"
        if not path.exists():
            raise FileNotFoundError(f"No transformer model found at {path}")
        return TransformerPredictor(path)
    path = models_dir / "baseline.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No baseline model found at {path}")
    return SklearnPredictor(joblib.load(path))
