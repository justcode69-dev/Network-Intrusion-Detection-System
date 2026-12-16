import numpy as np
import pandas as pd
import pytest
import xgboost

from nids.evaluate import compute_metrics
from nids.explain import (
    ablation_table,
    drift_table,
    error_table,
    global_table,
    importance,
    per_class_table,
    sample_per_class,
    shap_values,
)
from nids.models import XGBFlowClassifier


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(0)
    y = pd.Series(np.repeat(["BENIGN", "Bot", "DDoS"], 100))
    rate = y.map({"BENIGN": 0, "Bot": 10, "DDoS": 20}) + rng.random(300)
    x = pd.DataFrame({"rate": rate, "noise": rng.random(300)})
    return XGBFlowClassifier(params={"n_estimators": 10, "max_depth": 2}).fit(x, y), x, y


def test_shap_values_add_up_to_the_model_score(fitted):
    model, x, _ = fitted
    booster, data = model.model_.get_booster(), xgboost.DMatrix(x)
    values = shap_values(model, x)
    assert values.shape == (300, 3, 2)
    bias = booster.predict(data, pred_contribs=True)[:, :, -1]
    margin = booster.predict(data, output_margin=True)
    assert np.allclose(values.sum(axis=2) + bias, margin, atol=1e-3)


def test_importance_finds_the_feature_that_matters(fitted):
    imp = importance(*fitted)
    assert list(imp.columns) == ["BENIGN", "Bot", "DDoS"]
    assert global_table(imp).index[0] == "rate"
    assert per_class_table(imp, top=1).loc["Bot", "#1"].startswith("rate")


def test_sample_per_class_keeps_rare_classes_whole():
    y = pd.Series(["BENIGN"] * 50 + ["Bot"] * 3)
    picked = y.loc[sample_per_class(y, 10, seed=0)]
    assert picked.value_counts().to_dict() == {"BENIGN": 10, "Bot": 3}


def test_error_table_counts_only_mistakes():
    y = pd.Series(["Bot"] * 4 + ["BENIGN"] * 6)
    table = error_table(y, np.array(["BENIGN"] * 3 + ["Bot"] + ["BENIGN"] * 6))
    assert table.reset_index().to_dict("records") == [
        {"true": "Bot", "predicted": "BENIGN", "flows": 3, "% of class": 75.0}
    ]


def test_ablation_table_reports_the_change():
    y = ["BENIGN", "BENIGN", "Bot", "Bot"]
    full = compute_metrics(y, y)
    reduced = compute_metrics(y, ["BENIGN", "BENIGN", "Bot", "BENIGN"])
    assert ablation_table(full, reduced).loc["recall: Bot", "change"] == -0.5


def test_drift_table_compares_splits():
    x = {
        s: pd.DataFrame({"bytes": [v, 5.0]}) for s, v in [("train", 100), ("val", 50), ("test", 0)]
    }
    y = {s: pd.Series(["Bot", "BENIGN"]) for s in x}
    assert drift_table(x, y, "Bot", ["bytes"]).loc["bytes"].tolist() == [100, 50, 0, 5]
