"""Data behind the Streamlit dashboard. No Streamlit here, so it can be tested on its own."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from nids.clean import NON_NEGATIVE
from nids.evaluate import BENIGN, METRICS_DIR, MIN_SUPPORT
from nids.models import XGBFlowClassifier, shap_values
from nids.schema import FEATURES

MAX_ROWS = 50_000
FAMILIES = {
    "xgboost": "XGBoost",
    "mlp": "PyTorch MLP",
    "random_forest": "Random Forest",
    "logistic_regression": "Logistic Regression",
    "majority": "Always BENIGN",
}


def model_title(name: str) -> str:
    """xgboost_balanced -> XGBoost (balanced)"""
    for prefix, title in FAMILIES.items():
        if name.startswith(prefix):
            variant = name.removeprefix(prefix).strip("_")
            return f"{title} ({variant})" if variant else title
    return name


def load_metrics(folder: Path = METRICS_DIR) -> dict[str, dict]:
    """Metrics of every model, the best on validation first."""
    models = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")}
    return dict(sorted(models.items(), key=lambda m: m[1]["val"]["macro_f1"], reverse=True))


def model_table(metrics: dict[str, dict]) -> pd.DataFrame:
    rows = [
        {
            "Model": model_title(name),
            "Val macro-F1": m["val"]["macro_f1"],
            "Test macro-F1": m["test"]["macro_f1"],
            f"Test macro-F1 ({MIN_SUPPORT}+ rows)": m["test"]["macro_f1_supported"],
            "Attack recall": m["test"]["attack_recall"],
            "False alarm rate": m["test"]["false_alarm_rate"],
        }
        for name, m in metrics.items()
    ]
    return pd.DataFrame(rows)


def recall_table(test_metrics: dict) -> pd.DataFrame:
    """Recall per class. The name shows the row count if it is too small to trust the recall."""
    rows = []
    for label, m in test_metrics["per_class"].items():
        few = f" ({m['support']} rows)" if m["support"] < MIN_SUPPORT else ""
        rows.append({"Class": label + few, "Recall": m["recall"], "Test flows": m["support"]})
    return pd.DataFrame(rows).sort_values("Recall", ascending=False, ignore_index=True)


def confusion_table(model: str, folder: Path = METRICS_DIR) -> pd.DataFrame:
    """One row per (true class, predicted class), with the share of the true class."""
    matrix = pd.read_csv(folder / f"{model}_confusion.csv", index_col=0)
    share = matrix.div(matrix.sum(axis=1), axis=0).fillna(0)
    return pd.DataFrame(
        {
            "Predicted class": np.tile(matrix.columns, len(matrix)),
            "True class": np.repeat(matrix.index, len(matrix.columns)),
            "Share of true class, %": (100 * share.to_numpy().ravel()).round(2),
            "Flows": matrix.to_numpy().ravel(),
        }
    )


def read_flows(file) -> pd.DataFrame:
    """Read an uploaded CSV. Raises ValueError with a message for the user."""
    try:
        df = pd.read_csv(file, nrows=MAX_ROWS + 1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise ValueError("The file is not a readable CSV.") from error
    if df.empty:
        raise ValueError("The file has no rows.")
    if len(df) > MAX_ROWS:
        raise ValueError(f"The file has more than {MAX_ROWS:,} rows. Split it into smaller files.")
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        names = ", ".join(missing[:5])
        raise ValueError(f"{len(missing)} of {len(FEATURES)} features are missing: {names}")

    # The same rules as the API: finite numbers, no impossible values.
    x = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    ok = pd.DataFrame(np.isfinite(x.to_numpy(dtype=float)), columns=FEATURES)
    ok[NON_NEGATIVE] &= (x[NON_NEGATIVE] >= 0).to_numpy()
    ok["Destination Port"] &= x["Destination Port"].between(0, 65535).to_numpy()
    if not ok.to_numpy().all():
        column = ok.columns[~ok.all()][0]
        row = int(np.argmin(ok[column])) + 1
        raise ValueError(f"Invalid value in column '{column}', data row {row}.")
    if "Label" in df.columns:
        x["Label"] = df["Label"].astype(str)
    return x


def classify(model: XGBFlowClassifier, flows: pd.DataFrame) -> pd.DataFrame:
    """Prediction and score per flow, numbered from 1, plus the true label if it is known."""
    probabilities = model.predict_proba(flows[FEATURES])
    result = pd.DataFrame(
        {
            "Flow": np.arange(1, len(flows) + 1),
            "Destination port": flows["Destination Port"].astype(int).to_numpy(),
            "Prediction": model.classes_[probabilities.argmax(axis=1)],
            "Model score": probabilities.max(axis=1).round(4),
        }
    )
    if "Label" in flows.columns:
        result["True label"] = flows["Label"].to_numpy()
        result["Correct"] = result["Prediction"] == result["True label"]
    return result


def detection_counts(result: pd.DataFrame) -> tuple[int, int, int]:
    """(attacks, attacks that were flagged, benign flows that were flagged). Needs labels."""
    attack, flagged = result["True label"] != BENIGN, result["Prediction"] != BENIGN
    return int(attack.sum()), int((attack & flagged).sum()), int((~attack & flagged).sum())


def explain_flow(model: XGBFlowClassifier, flow: pd.DataFrame, top: int = 8) -> pd.DataFrame:
    """The features that moved the score of the predicted class the most, for one flow."""
    x = flow[FEATURES]
    predicted = model.predict_proba(x).argmax(axis=1)[0]
    table = pd.DataFrame(
        {
            "Feature": FEATURES,
            "Value": x.iloc[0].to_numpy(dtype=float),
            "Contribution": shap_values(model, x)[0, predicted].astype(float),
        }
    )
    order = table["Contribution"].abs().sort_values(ascending=False).index[:top]
    return table.loc[order].reset_index(drop=True)
