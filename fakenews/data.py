"""Dataset loading, preparation and a tiny synthetic dataset for smoke tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .preprocess import clean_text


def prepare(df: pd.DataFrame, strip_leaks: bool = True) -> pd.DataFrame:
    """Clean text, drop very short rows and exact duplicates."""
    df = df[["text", "label"]].copy()
    df["text"] = df["text"].map(lambda t: clean_text(t, strip_leaks=strip_leaks))
    df = df[df["text"].str.len() >= config.MIN_TEXT_CHARS]
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    return df


def load_isot(data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    """Load the ISOT 'Fake and Real News' dataset (Fake.csv + True.csv)."""
    fake_path, true_path = Path(data_dir) / "Fake.csv", Path(data_dir) / "True.csv"
    missing = [p.name for p in (fake_path, true_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {data_dir}. See data/README.md for download steps."
        )
    fake, true = pd.read_csv(fake_path), pd.read_csv(true_path)
    fake["label"], true["label"] = 1, 0
    df = pd.concat([fake, true], ignore_index=True)
    df["text"] = df["title"].fillna("") + ". " + df["text"].fillna("")
    return prepare(df)


def load_csv(path: Path) -> pd.DataFrame:
    """Load any CSV that has a `text` column and a 0/1 `label` column (1 = fake)."""
    df = pd.read_csv(path)
    if not {"text", "label"} <= set(df.columns):
        raise ValueError("CSV must contain 'text' and 'label' columns.")
    return prepare(df)


def split(
    df: pd.DataFrame, test_size: float = 0.2, seed: int = config.RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split."""
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["label"]
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


_FAKE_WORDS = (
    "shocking secret exposed unbelievable hiding truth miracle banned outrage hoax "
    "bombshell cover-up sheeple insane breaking wake elites they"
).split()
_REAL_WORDS = (
    "government ministry officials said statement report percent committee budget "
    "economy parliament announced according agency policy election court spokesman"
).split()
_NEUTRAL_WORDS = "new after over people country president week year city group".split()


def make_synthetic(n: int = 600, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Small noisy synthetic dataset, only for smoke tests and CI (not real data)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        label = i % 2
        own, other = (_FAKE_WORDS, _REAL_WORDS) if label else (_REAL_WORDS, _FAKE_WORDS)
        words = []
        for _ in range(40):
            r = rng.random()
            pool = own if r < 0.5 else _NEUTRAL_WORDS if r < 0.85 else other
            words.append(str(rng.choice(pool)))
        rows.append({"text": " ".join(words) + f" story {i}.", "label": label})
    return prepare(pd.DataFrame(rows))
