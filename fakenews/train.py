"""Command-line entry point: train, compare and save models.

Examples
--------
python -m fakenews.train --sample                      # smoke test, no download
python -m fakenews.train --model baselines             # TF-IDF baselines on ISOT
python -m fakenews.train --model transformer --epochs 2
python -m fakenews.train --model all --mlflow
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from . import config
from .baselines import train_and_evaluate
from .data import load_isot, make_synthetic, split
from .evaluate import save_confusion_matrix

log = logging.getLogger("fakenews.train")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train fake-news detection models.")
    p.add_argument("--model", choices=["baselines", "transformer", "all"], default="baselines")
    p.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    p.add_argument("--sample", action="store_true", help="Use a tiny synthetic dataset.")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--max-samples", type=int, default=None, help="Subsample the dataset.")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--mlflow", action="store_true", help="Log runs to a local MLflow store.")
    p.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    p.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    return p.parse_args(argv)


def _log_to_mlflow(run_name: str, params: dict, metrics: dict, artifacts: list[Path]) -> None:
    import mlflow

    mlflow.set_tracking_uri((config.ROOT / "mlruns").as_uri())
    mlflow.set_experiment("fake-news-detection")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for artifact in artifacts:
            mlflow.log_artifact(str(artifact))


def main(argv=None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)

    df = make_synthetic() if args.sample else load_isot(args.data_dir)
    if args.max_samples and len(df) > args.max_samples:
        df = df.sample(args.max_samples, random_state=config.RANDOM_STATE)
    train_df, test_df = split(df, test_size=args.test_size)
    log.info("Train: %d rows | Test: %d rows | Fake ratio: %.2f",
             len(train_df), len(test_df), df["label"].mean())

    summary: dict = {
        "dataset": {
            "n_train": len(train_df),
            "n_test": len(test_df),
            "fake_ratio": round(float(df["label"].mean()), 4),
            "synthetic": bool(args.sample),
        },
        "models": {},
    }
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    if args.model in ("baselines", "all"):
        fitted, results = train_and_evaluate(
            train_df, test_df, min_df=1 if args.sample else 2
        )
        for name, res in results.items():
            cm_path = save_confusion_matrix(
                test_df["label"], res["y_pred"],
                args.reports_dir / f"confusion_matrix_{name}.png", name,
            )
            summary["models"][name] = {**res["metrics"], "train_seconds": res["train_seconds"]}
            if args.mlflow:
                _log_to_mlflow(name, {"model": name}, res["metrics"], [cm_path])
        best = max(results, key=lambda n: results[n]["metrics"]["f1"])
        joblib.dump(fitted[best], args.models_dir / "baseline.joblib")
        summary["best_baseline"] = best
        log.info("Saved best baseline '%s' to %s", best, args.models_dir / "baseline.joblib")

    if args.model in ("transformer", "all"):
        from .transformer import train_transformer

        res = train_transformer(
            train_df, test_df, args.models_dir / "transformer",
            epochs=args.epochs, batch_size=args.batch_size, max_length=args.max_length,
        )
        cm_path = save_confusion_matrix(
            test_df["label"], res["y_pred"],
            args.reports_dir / "confusion_matrix_distilbert.png", "distilbert",
        )
        summary["models"]["distilbert"] = res["metrics"]
        if args.mlflow:
            _log_to_mlflow(
                "distilbert",
                {"epochs": args.epochs, "batch_size": args.batch_size,
                 "max_length": args.max_length},
                res["metrics"], [cm_path],
            )

    (args.reports_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    table = pd.DataFrame(summary["models"]).T.round(4)
    print("\n=== Test-set results (FAKE = positive class) ===")
    print(table.to_string())
    return summary


if __name__ == "__main__":
    main()
