import io
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from nids import dashboard
from nids.config import ROOT
from nids.models import XGBFlowClassifier
from nids.sample import SAMPLE_PATH, make_sample
from nids.schema import FEATURES


@pytest.fixture(scope="module")
def model():
    """More than 1000 packets/s is a DDoS."""
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.random((200, len(FEATURES))), columns=FEATURES)
    y = np.repeat(["BENIGN", "Bot", "DDoS", "DDoS"], 50)
    x["Flow Packets/s"] = np.repeat([1.0, 1.0, 5000.0, 5000.0], 50)
    x["Destination Port"] = np.repeat([80, 8080, 80, 80], 50)
    return XGBFlowClassifier(params={"n_estimators": 10}).fit(x, y)


def make_flows(*speeds: float) -> pd.DataFrame:
    flows = pd.DataFrame(0.5, index=range(len(speeds)), columns=FEATURES)
    flows["Destination Port"] = 80
    flows["Flow Packets/s"] = speeds
    return flows


def as_csv(df: pd.DataFrame) -> io.BytesIO:
    return io.BytesIO(df.to_csv(index=False).encode())


def test_model_titles():
    assert dashboard.model_title("xgboost_balanced") == "XGBoost (balanced)"
    assert dashboard.model_title("random_forest") == "Random Forest"


def test_models_are_sorted_by_validation_and_not_by_test(tmp_path):
    for name, val, test in [("a", 0.5, 0.9), ("b", 0.7, 0.1)]:
        scores = {"val": {"macro_f1": val}, "test": {"macro_f1": test}}
        (tmp_path / f"{name}.json").write_text(json.dumps(scores))
    assert list(dashboard.load_metrics(tmp_path)) == ["b", "a"]


def test_recall_table_marks_small_classes():
    classes = {"Bot": {"recall": 0.2, "support": 100}, "SQLi": {"recall": 1.0, "support": 5}}
    table = dashboard.recall_table({"per_class": classes})
    assert list(table["Class"]) == ["SQLi (5 rows)", "Bot"]


def test_confusion_table_keeps_true_and_predicted_apart(tmp_path):
    (tmp_path / "m_confusion.csv").write_text("true \\ predicted,A,B\nA,3,1\nB,0,2\n")
    table = dashboard.confusion_table("m", tmp_path)
    a_as_b = table[(table["True class"] == "A") & (table["Predicted class"] == "B")].iloc[0]
    assert (a_as_b["Flows"], a_as_b["Share of true class, %"]) == (1, 25)


def test_classify_and_count(model):
    flows = make_flows(1, 9000, 1, 9000).assign(Label=["BENIGN", "Bot", "Bot", "BENIGN"])
    result = dashboard.classify(model, flows)
    assert list(result["Prediction"]) == ["BENIGN", "DDoS", "BENIGN", "DDoS"]
    assert list(result["Correct"]) == [True, False, False, False]
    assert dashboard.detection_counts(result) == (2, 1, 1)


def test_explanation_names_the_deciding_feature(model):
    reasons = dashboard.explain_flow(model, make_flows(9000), top=3)
    assert len(reasons) == 3
    assert reasons.loc[0, ["Feature", "Value"]].tolist() == ["Flow Packets/s", 9000]
    assert reasons.loc[0, "Contribution"] > 0


def test_read_flows_ignores_other_columns():
    flows = dashboard.read_flows(as_csv(make_flows(1, 2).assign(Label="Bot", note="x")))
    assert list(flows.columns) == [*FEATURES, "Label"]


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("Flow Duration", -1),
        ("Flow Bytes/s", np.inf),
        ("Flow Bytes/s", None),
        ("Flow Bytes/s", "fast"),
        ("Destination Port", 70000),
    ],
)
def test_read_flows_names_the_invalid_cell(column, value):
    flows = make_flows(1, 2, 3).astype(object)
    flows.loc[1, column] = value
    with pytest.raises(ValueError, match=f"'{column}', data row 2"):
        dashboard.read_flows(as_csv(flows))


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"", "not a readable CSV"),
        (b"\x89PNG\r\n\xff\xfe", "not a readable CSV"),
        (b"a,b\n", "no rows"),
        (b"a,b\n1,2\n", "66 of 66 features"),
    ],
)
def test_read_flows_rejects_other_files(content, message):
    with pytest.raises(ValueError, match=message):
        dashboard.read_flows(io.BytesIO(content))


def test_row_limit(monkeypatch):
    monkeypatch.setattr(dashboard, "MAX_ROWS", 2)
    assert len(dashboard.read_flows(as_csv(make_flows(1, 2)))) == 2
    with pytest.raises(ValueError, match="more than 2 rows"):
        dashboard.read_flows(as_csv(make_flows(1, 2, 3)))


def test_sample_is_capped_per_class_and_has_no_addresses():
    df = make_flows(*range(8)).assign(Label=["A"] * 6 + ["B"] * 2, **{"Source IP": "10.0.0.1"})
    sample = make_sample(df, per_class=3, seed=0)
    assert sample["Label"].value_counts().to_dict() == {"A": 3, "B": 2}
    assert "Source IP" not in sample


@pytest.fixture
def app(model, tmp_path, monkeypatch):
    """The real app with a tiny model."""
    joblib.dump(model, tmp_path / "tiny.joblib")
    monkeypatch.setenv("NIDS_MODEL_PATH", str(tmp_path / "tiny.joblib"))
    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()


def upload(app, content: bytes) -> None:
    app.switch_page("app_pages/detect.py").run()
    app.segmented_control(key="source").set_value("Upload a CSV").run()
    app.file_uploader(key="upload").upload("flows.csv", content).run()
    assert not app.exception


def test_results_page_follows_the_chosen_model(app):
    assert not app.exception
    app.selectbox(key="model").select("majority").run()
    assert not app.exception
    assert app.metric[0].value == "0.0%"  # it never finds an attack


def test_detect_page_with_the_sample(app):
    app.switch_page("app_pages/detect.py").run()
    assert not app.exception
    assert app.metric[0].value == str(len(pd.read_csv(SAMPLE_PATH)))
    app.segmented_control(key="view").set_value("Wrong label").run()
    assert not app.dataframe[0].value["Correct"].any()


def test_detect_page_with_an_upload(app):
    upload(app, as_csv(make_flows(1, 9000)).read())
    assert [m.value for m in app.metric] == ["2", "1"]  # without labels no "attacks found"
    assert app.number_input(key="flow").value == 2


def test_detect_page_explains_a_bad_upload(app):
    upload(app, b"a,b\n1,2\n")
    assert "66 of 66 features are missing" in app.error[0].value


def test_detect_page_without_a_model(app, monkeypatch):
    monkeypatch.setenv("NIDS_MODEL_PATH", "missing.joblib")
    app.switch_page("app_pages/detect.py").run()
    assert not app.exception
    assert "Train the model first" in app.error[0].value


def test_drift_page(app):
    app.switch_page("app_pages/drift.py").run()
    assert not app.exception
    assert [m.value for m in app.metric] == ["No", "2 of 7"]
