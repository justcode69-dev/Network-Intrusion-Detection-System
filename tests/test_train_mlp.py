import joblib
import numpy as np
import pandas as pd
import pytest

from nids.mlp import MLPFlowClassifier, build_network
from nids.train_mlp import build_variants

CFG = {"hidden": [16], "epochs": 30, "batch_size": 32, "learning_rate": 0.01}


@pytest.fixture
def flows():
    rng = np.random.default_rng(0)
    y = pd.Series(["BENIGN"] * 200 + ["DDoS"] * 80 + ["Bot"] * 20)
    centre = y.map({"BENIGN": 0, "DDoS": 100, "Bot": 1e6})
    return pd.DataFrame({"rate": centre + rng.random(300), "noise": rng.random(300)}), y


def test_network_has_the_configured_shape():
    sizes = [
        (m.in_features, m.out_features)
        for m in build_network(66, [256, 128], 14, 0.2)
        if hasattr(m, "in_features")
    ]
    assert sizes == [(66, 256), (256, 128), (128, 14)]


@pytest.mark.parametrize("name", ["none", "sqrt", "balanced"])
def test_every_variant_learns_and_survives_saving(name, flows, tmp_path):
    x, y = flows
    model = build_variants(CFG, seed=0)[f"mlp_{name}"].fit(x, y)
    assert (model.predict(x) == y).mean() > 0.95
    assert np.allclose(model.predict_proba(x).sum(axis=1), 1, atol=1e-5)

    losses = model[-1].loss_history_
    assert losses[-1] < losses[0]

    joblib.dump(model, tmp_path / "m.joblib")
    assert (joblib.load(tmp_path / "m.joblib").predict(x) == model.predict(x)).all()


def test_dropout_is_off_when_predicting(flows):
    x, y = flows
    model = build_variants(CFG, seed=0)["mlp_none"].fit(x, y)
    assert np.array_equal(model.predict_proba(x), model.predict_proba(x))


def test_a_last_batch_of_one_row_does_not_crash():
    x = np.random.default_rng(0).random((33, 2))
    y = np.array(["BENIGN"] * 20 + ["Bot"] * 13)
    MLPFlowClassifier(hidden=(4,), epochs=1, batch_size=32).fit(x, y)
