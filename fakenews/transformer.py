"""Fine-tune DistilBERT for fake-news classification.

Requires the optional dependencies in requirements-ml.txt (torch, transformers).
On a CPU this is slow: use --max-samples for a quick run, or train on a free GPU
(Google Colab / Kaggle notebooks).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config
from .evaluate import compute_metrics


def train_transformer(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
    model_name: str = "distilbert-base-uncased",
    epochs: int = 2,
    batch_size: int = 16,
    max_length: int = 256,
    learning_rate: float = 2e-5,
    seed: int = config.RANDOM_STATE,
) -> dict:
    """Fine-tune, evaluate on test_df, save model + tokenizer to output_dir."""
    import numpy as np
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(seed)
    output_dir = Path(output_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label=config.LABELS,
        label2id={v: k for k, v in config.LABELS.items()},
    )

    class TextDataset(torch.utils.data.Dataset):
        def __init__(self, texts, labels):
            self.encodings = tokenizer(list(texts), truncation=True, max_length=max_length)
            self.labels = list(labels)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            item = {key: values[idx] for key, values in self.encodings.items()}
            item["labels"] = int(self.labels[idx])
            return item

    train_ds = TextDataset(train_df["text"], train_df["label"])
    test_ds = TextDataset(test_df["text"], test_df["label"])

    args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=learning_rate,
        weight_decay=0.01,
        logging_steps=50,
        save_strategy="no",
        report_to="none",
        seed=seed,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    trainer.train()

    predictions = trainer.predict(test_ds)
    y_pred = np.argmax(predictions.predictions, axis=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    return {"metrics": compute_metrics(test_df["label"], y_pred), "y_pred": y_pred}
