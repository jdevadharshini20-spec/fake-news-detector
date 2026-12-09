"""Classical baselines: TF-IDF + Logistic Regression / Linear SVM / Naive Bayes."""
from __future__ import annotations

import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from . import config
from .evaluate import compute_metrics


def _tfidf(min_df: int, max_features: int) -> TfidfVectorizer:
    return TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
    )


def build_pipelines(min_df: int = 2, max_features: int = 50_000) -> dict[str, Pipeline]:
    """Return one un-fitted sklearn Pipeline per baseline model."""
    return {
        "logistic_regression": Pipeline(
            [
                ("tfidf", _tfidf(min_df, max_features)),
                ("clf", LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE)),
            ]
        ),
        "linear_svm": Pipeline(
            [("tfidf", _tfidf(min_df, max_features)), ("clf", LinearSVC())]
        ),
        "naive_bayes": Pipeline(
            [("tfidf", _tfidf(min_df, max_features)), ("clf", MultinomialNB())]
        ),
    }


def train_and_evaluate(
    train_df: pd.DataFrame, test_df: pd.DataFrame, min_df: int = 2
) -> tuple[dict[str, Pipeline], dict[str, dict]]:
    """Fit every baseline on train_df and score it on test_df."""
    pipelines = build_pipelines(min_df=min_df)
    results: dict[str, dict] = {}
    for name, pipe in pipelines.items():
        start = time.perf_counter()
        pipe.fit(train_df["text"], train_df["label"])
        seconds = time.perf_counter() - start
        y_pred = pipe.predict(test_df["text"])
        results[name] = {
            "metrics": compute_metrics(test_df["label"], y_pred),
            "train_seconds": round(seconds, 2),
            "y_pred": y_pred,
        }
    return pipelines, results
