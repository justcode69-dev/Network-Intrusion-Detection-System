import joblib
import numpy as np
import pandas as pd
import pytest

from nids.models import XGBFlowClassifier
from nids.train_xgboost import build_variants, smote_targets

CFG = {"params": {"n_estimators": 10, "max_depth": 3}, "smote_min_rows": 60}


@pytest.fixture
def flows():
    rng = np.random.default_rng(0)
    y = pd.Series(["BENIGN"] * 200 + ["DDoS"] * 80 + ["Bot"] * 20)
    centre = y.map({"BENIGN": 0, "DDoS": 100, "Bot": 1000})
    return pd.DataFrame({"rate": centre + rng.random(300), "noise": rng.random(300)}), y


def test_smote_targets_only_small_classes(flows):
    assert smote_targets(flows[1], 60) == {"Bot": 60}


@pytest.mark.parametrize("name", ["none", "sqrt", "balanced", "smote"])
def test_every_variant_learns_and_survives_saving(name, flows, tmp_path):
    x, y = flows
    model = build_variants(y, CFG, seed=0)[f"xgboost_{name}"].fit(x, y)
    assert (model.predict(x) == y).mean() > 0.95
    assert len(model.predict(x)) == len(x)  # no synthetic rows when predicting

    joblib.dump(model, tmp_path / "m.joblib")
    assert (joblib.load(tmp_path / "m.joblib").predict(x) == model.predict(x)).all()


def test_weighting_raises_the_probability_of_a_rare_class():
    x = pd.DataFrame({"same": np.zeros(100)})  # only the class prior can be learned
    y = np.array(["BENIGN"] * 90 + ["Bot"] * 10)
    prob = {
        w: XGBFlowClassifier(w, {"n_estimators": 50}).fit(x, y).predict_proba(x)[0, 1]
        for w in ["none", "sqrt", "balanced"]
    }
    assert prob["none"] < prob["sqrt"] < prob["balanced"]
