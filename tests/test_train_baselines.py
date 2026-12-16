import joblib
import numpy as np
import pandas as pd
import pytest

from nids.models import signed_log
from nids.train_baselines import build_models

CFG = {"logistic_regression": {"max_iter": 200}, "random_forest": {"n_estimators": 10}}


def test_signed_log_keeps_sign_and_order():
    out = signed_log(np.array([-1.0, 0.0, 1.0, 1e9]))
    assert out[0] == -out[2]
    assert out[1] == 0
    assert (np.diff(out) > 0).all()


@pytest.mark.parametrize("name", ["logistic_regression", "random_forest"])
def test_model_learns_and_survives_saving(name, tmp_path):
    rng = np.random.default_rng(0)
    y = np.repeat(["BENIGN", "DDoS"], 100)
    x = pd.DataFrame({"rate": rng.random(200) + (y == "DDoS") * 1e6, "noise": rng.random(200)})
    model = build_models(CFG, seed=0)[name].fit(x, y)
    assert (model.predict(x) == y).mean() > 0.95

    joblib.dump(model, tmp_path / "m.joblib")
    loaded = joblib.load(tmp_path / "m.joblib")
    assert (loaded.predict(x) == model.predict(x)).all()
    assert list(loaded.feature_names_in_) == ["rate", "noise"]
