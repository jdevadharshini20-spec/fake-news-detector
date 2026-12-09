from fakenews.baselines import build_pipelines, train_and_evaluate
from fakenews.data import make_synthetic, prepare, split
from fakenews.evaluate import compute_metrics
from fakenews.predictor import SklearnPredictor


def test_synthetic_data_is_balanced_and_clean():
    df = make_synthetic(200)
    assert set(df["label"]) == {0, 1}
    assert abs(df["label"].mean() - 0.5) < 0.05
    assert not df["text"].duplicated().any()


def test_prepare_drops_short_and_duplicate_rows():
    import pandas as pd

    raw = pd.DataFrame(
        {"text": ["short", "a long enough sentence here ok", "a long enough sentence here ok"],
         "label": [0, 1, 1]}
    )
    assert len(prepare(raw)) == 1


def test_split_is_stratified():
    train_df, test_df = split(make_synthetic(300), test_size=0.2)
    assert abs(train_df["label"].mean() - test_df["label"].mean()) < 0.05


def test_all_baselines_learn_the_synthetic_task():
    train_df, test_df = split(make_synthetic(600))
    _, results = train_and_evaluate(train_df, test_df, min_df=1)
    assert set(results) == {"logistic_regression", "linear_svm", "naive_bayes"}
    for res in results.values():
        assert res["metrics"]["accuracy"] > 0.8


def test_compute_metrics_perfect_and_worst():
    assert compute_metrics([0, 1, 1], [0, 1, 1])["f1"] == 1.0
    assert compute_metrics([0, 1, 1], [1, 0, 0])["accuracy"] == 0.0


def test_predictor_handles_models_without_probabilities():
    train_df, _ = split(make_synthetic(400))
    svm = build_pipelines(min_df=1)["linear_svm"].fit(train_df["text"], train_df["label"])
    out = SklearnPredictor(svm).predict(["shocking secret exposed hoax truth hiding"])[0]
    assert out["label"] in {"FAKE", "REAL"}
    assert 0.5 <= out["confidence"] <= 1.0
