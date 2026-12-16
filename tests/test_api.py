import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from nids.api import app
from nids.clean import META
from nids.models import XGBFlowClassifier
from nids.schema import FEATURES, MAX_FLOWS


def make_flow(**changes) -> dict:
    return {name: 1 for name in FEATURES} | changes


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """API with a tiny model: more than 1000 packets/s is a DDoS."""
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.random((200, len(FEATURES))), columns=FEATURES)
    y = np.repeat(["BENIGN", "DDoS"], 100)
    x["Flow Packets/s"] = np.where(y == "DDoS", 5000.0, 1.0)
    path = tmp_path_factory.mktemp("models") / "tiny.joblib"
    joblib.dump(XGBFlowClassifier(params={"n_estimators": 10}).fit(x, y), path)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("NIDS_MODEL_PATH", str(path))
        with TestClient(app) as test_client:
            yield test_client


def test_health_names_the_model(client):
    assert client.get("/health").json() == {
        "status": "ok",
        "model": "tiny",
        "classes": ["BENIGN", "DDoS"],
    }


def test_predict_keeps_the_order_of_the_flows(client):
    flows = [make_flow(), make_flow(**{"Flow Packets/s": 9000.5}), make_flow()]
    response = client.post("/predict", json={"flows": flows})
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert [p["label"] for p in predictions] == ["BENIGN", "DDoS", "BENIGN"]
    assert [p["is_attack"] for p in predictions] == [False, True, False]
    assert all(0.5 < p["confidence"] <= 1 for p in predictions)


def test_key_order_in_the_request_does_not_matter(client):
    flow = make_flow(**{"Flow Packets/s": 9000})
    reversed_flow = dict(reversed(flow.items()))
    answers = client.post("/predict", json={"flows": [flow, reversed_flow]}).json()["predictions"]
    assert answers[0] == answers[1]


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"Flow Duration": -1}, "Flow Duration"),
        ({"Destination Port": 70000}, "Destination Port"),
        ({"Flow Bytes/s": "fast"}, "Flow Bytes/s"),
        ({"Flow Bytes/s": None}, "Flow Bytes/s"),
        ({"Flow Bytes/s": float("inf")}, "Flow Bytes/s"),
        ({"Flow Bytes/s": float("nan")}, "Flow Bytes/s"),
        ({"Source IP": "10.0.0.1"}, "Source IP"),
    ],
)
def test_bad_values_are_rejected_and_named(client, changes, field):
    body = json.dumps({"flows": [make_flow(**changes)]})  # writes NaN and Infinity literally
    response = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == field


def test_missing_tcp_window_is_valid(client):
    flow = make_flow(Init_Win_bytes_forward=-1, Init_Win_bytes_backward=-1)
    assert client.post("/predict", json={"flows": [flow]}).status_code == 200


def test_missing_features_are_reported_without_flooding_the_answer(client):
    response = client.post("/predict", json={"flows": [{}]})
    assert response.status_code == 422
    assert response.json()["error_count"] == len(FEATURES)
    assert len(response.json()["detail"]) == 20


@pytest.mark.parametrize("count", [0, MAX_FLOWS + 1])
def test_batch_size_is_limited(client, count):
    assert client.post("/predict", json={"flows": [make_flow()] * count}).status_code == 422


def test_startup_fails_on_a_model_with_other_features(tmp_path, monkeypatch):
    x = pd.DataFrame({"a": [0.0, 1.0] * 10})
    path = tmp_path / "other.joblib"
    joblib.dump(XGBFlowClassifier(params={"n_estimators": 1}).fit(x, ["BENIGN", "Bot"] * 10), path)
    monkeypatch.setenv("NIDS_MODEL_PATH", str(path))
    with pytest.raises(RuntimeError, match="other features"), TestClient(app):
        pass


def test_startup_fails_without_a_model(tmp_path, monkeypatch):
    monkeypatch.setenv("NIDS_MODEL_PATH", str(tmp_path / "missing.joblib"))
    with pytest.raises(RuntimeError, match="not found"), TestClient(app):
        pass


def test_schema_has_no_identifiers():
    assert len(FEATURES) == len(set(FEATURES)) == 66
    assert not set(FEATURES) & set(META)
