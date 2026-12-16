"""Metrics shared by every model, and the comparison report built from them."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from nids.config import ROOT
from nids.prepare import to_markdown

BENIGN = "BENIGN"
METRICS_DIR = ROOT / "reports" / "metrics"
# One wrong row moves recall by more than 1 point below this many rows.
MIN_SUPPORT = 100


def compute_metrics(y_true, y_pred) -> dict:
    """Macro scores average over the classes that occur in y_true."""
    y_true, y_pred = np.asarray(y_true, dtype=str), np.asarray(y_pred, dtype=str)
    labels = sorted(set(y_true))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    supported = f1[support >= MIN_SUPPORT]
    is_attack, said_attack = y_true != BENIGN, y_pred != BENIGN
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "macro_f1_supported": float(supported.mean()) if supported.size else None,
        # Attack or not, ignoring which attack
        "attack_recall": float(said_attack[is_attack].mean()),
        "false_alarm_rate": float(said_attack[~is_attack].mean()),
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        },
    }


def save_evaluation(model: str, y: dict, predictions: dict, out: Path = METRICS_DIR) -> dict:
    """Write <model>.json (val and test metrics) and the test confusion matrix."""
    out.mkdir(parents=True, exist_ok=True)
    metrics = {split: compute_metrics(y[split], predictions[split]) for split in predictions}
    (out / f"{model}.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    labels = sorted(set(y["test"]) | set(predictions["test"]))
    matrix = confusion_matrix(y["test"], predictions["test"], labels=labels)
    table = pd.DataFrame(matrix, index=pd.Index(labels, name="true \\ predicted"), columns=labels)
    table.to_csv(out / f"{model}_confusion.csv")
    return metrics


def best_model(metrics_dir: Path = METRICS_DIR) -> str:
    """Name of the model with the highest validation macro-F1."""
    scores = {
        p.stem: json.loads(p.read_text())["val"]["macro_f1"] for p in metrics_dir.glob("*.json")
    }
    return max(scores, key=scores.get)


def build_results(metrics_dir: Path = METRICS_DIR) -> str:
    """Markdown comparison of every model that has a metrics file."""
    models = {p.stem: json.loads(p.read_text()) for p in sorted(metrics_dir.glob("*.json"))}
    summary_keys = [
        "macro_f1",
        "macro_f1_supported",
        "macro_precision",
        "macro_recall",
        "attack_recall",
        "false_alarm_rate",
        "accuracy",
    ]
    parts = [
        "# Model results",
        "Generated from `reports/metrics/*.json`. Compare models on validation. "
        "Test is for the final report only.",
        f"`macro_f1_supported` covers only classes with at least {MIN_SUPPORT} rows in that split.",
    ]
    for split in ["val", "test"]:
        table = pd.DataFrame({m: {k: s[split][k] for k in summary_keys} for m, s in models.items()})
        table = table.T.sort_values("macro_f1", ascending=False).round(4)
        table.index.name = "model"
        parts += [f"## Summary: {split}", to_markdown(table)]
    for metric in ["recall", "precision", "f1"]:
        per_class = {m: s["test"]["per_class"] for m, s in models.items()}
        table = pd.DataFrame(
            {m: {c: v[metric] for c, v in classes.items()} for m, classes in per_class.items()}
        ).round(3)
        support = {c: v["support"] for c, v in next(iter(per_class.values())).items()}
        table.insert(0, "test rows", pd.Series(support))
        table.index.name = "class"
        table = table.sort_values("test rows", ascending=False)
        parts += [f"## Per-class {metric}: test", to_markdown(table)]
    return "\n\n".join(parts) + "\n"
