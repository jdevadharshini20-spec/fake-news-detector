# Fake News Detection: from TF-IDF baselines to DistilBERT and a REST API

[![CI](https://github.com/jdevadharshini20-spec/fake-news-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/jdevadharshini20-spec/fake-news-detector/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end NLP project that classifies news articles as **REAL** or **FAKE**. It compares classical
machine-learning baselines (TF-IDF with Logistic Regression, Linear SVM and Naive Bayes) against a
fine-tuned **DistilBERT** transformer, and serves the model through a **FastAPI** service that is
containerised with **Docker** and checked by **GitHub Actions** CI.

## Highlights

- Three TF-IDF baselines and a DistilBERT model, evaluated on the same stratified split
- Handles a known **data-leakage problem** in the ISOT dataset (see [Design decisions](#design-decisions))
- Reproducible CLI: one command trains, evaluates and saves models plus confusion matrices
- REST API with input validation, single and batch prediction, and a health check
- Unit and API tests (pytest), linting (ruff), Dockerfile and a CI workflow
- Optional MLflow experiment tracking

## Architecture

```
 Fake.csv / True.csv
        |
        v
  clean_text()  --- removes URLs and agency datelines (leak fix)
        |
        v
  dedupe + stratified split (80/20)
        |
   +----+---------------------------+
   |                                |
   v                                v
 TF-IDF (1-2 grams)             DistilBERT fine-tuning
 + LogReg / SVM / NB            (Hugging Face Trainer)
   |                                |
   +---------------+----------------+
                   v
     metrics.json + confusion matrices (reports/)
                   |
                   v
     FastAPI  /predict  /predict/batch  /health  -->  Docker
```

## Project structure

```
fakenews/
  config.py        paths and constants
  preprocess.py    text cleaning (leak removal)
  data.py          dataset loading, splitting, synthetic test data
  baselines.py     TF-IDF + LogReg / SVM / Naive Bayes
  transformer.py   DistilBERT fine-tuning
  evaluate.py      metrics and confusion-matrix plots
  train.py         command-line training entry point
  predictor.py     inference wrappers
  api.py           FastAPI application
tests/             pytest suite (preprocessing, models, API)
Dockerfile         container for the API
.github/workflows/ci.yml
```

## Quickstart

```bash
git clone https://github.com/<your-username>/fake-news-detector.git
cd fake-news-detector
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

### 1. Get the data

Follow [`data/README.md`](data/README.md) to download the ISOT dataset into `data/raw/`.

### 2. Train

```bash
python -m fakenews.train --model baselines            # fast, runs in minutes on a laptop
python -m fakenews.train --sample                     # 5-second smoke test, no download needed
```

For DistilBERT (a GPU is strongly recommended, e.g. a free Google Colab or Kaggle notebook):

```bash
pip install -r requirements-ml.txt
python -m fakenews.train --model transformer --epochs 2
python -m fakenews.train --model transformer --max-samples 5000   # quick CPU run
python -m fakenews.train --model all --mlflow                      # everything, tracked in MLflow
```

Outputs: `models/baseline.joblib` (best baseline by F1), `models/transformer/`,
`reports/metrics.json` and `reports/confusion_matrix_*.png`. View MLflow runs with `mlflow ui`.

### 3. Results

> Run the training command on the full dataset and paste your own numbers here
> (they are written to `reports/metrics.json`).

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | | | | |
| TF-IDF + Linear SVM | | | | |
| TF-IDF + Naive Bayes | | | | |
| DistilBERT | | | | |

### 4. Serve the API

```bash
uvicorn fakenews.api:app --reload
# interactive docs: http://localhost:8000/docs
```

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Scientists reveal the shocking secret they are hiding from you..."}'
```

```json
{"label": "FAKE", "confidence": 0.93, "fake_probability": 0.93}
```

Use the DistilBERT model instead with `MODEL_TYPE=transformer uvicorn fakenews.api:app`
(requires `requirements-ml.txt`).

### 5. Docker

```bash
python -m fakenews.train --model baselines     # a trained model must exist in models/
docker build -t fake-news-api .
docker run -p 8000:8000 fake-news-api
```

### 6. Tests and linting

```bash
pytest -q
ruff check .
```

## Design decisions

- **Leakage handling.** In the ISOT dataset most real articles begin with an agency dateline such as
  `WASHINGTON (Reuters) -`, and fake articles do not. A model can score near-perfectly by learning that
  string alone. `preprocess.clean_text` removes these datelines so models learn from writing style
  and content instead.
- **Deduplication before splitting**, so identical articles cannot appear in both train and test sets.
- **Stratified split** keeps the REAL/FAKE ratio identical in both sets. FAKE is the positive class
  for precision and recall.
- **Baselines first.** TF-IDF models are fast, strong and interpretable; they show whether a
  transformer's extra cost is actually justified.
- **Uncalibrated SVM scores.** LinearSVC has no probabilities, so the API squashes its margin with a
  sigmoid. Treat that confidence as a score, not a true probability.

## Limitations

- The dataset covers mostly 2016-2017 US political news, so the model may generalise poorly to other
  topics, regions or time periods.
- The model classifies **writing patterns**, not factual truth. It does not verify claims.
- Even after leak removal, publisher-specific style can still act as a shortcut.

## Future work

- Evaluate on a second dataset to measure out-of-domain performance
- Add model explanations (LIME or SHAP) to the API response
- Calibrate probabilities and add threshold tuning
- Add a small Streamlit front end

## License

MIT. See [LICENSE](LICENSE).
