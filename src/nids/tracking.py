"""MLflow logging. One call logs one finished training run."""

import os
from pathlib import Path

import mlflow
from dotenv import load_dotenv

from nids.config import ROOT

EXPERIMENT = "nids"


def flatten(metrics: dict) -> dict[str, float]:
    """{'val': {'macro_f1': ..}} -> {'val_macro_f1': ..}, plus recall of every class."""
    flat = {}
    for split, values in metrics.items():
        for key, value in values.items():
            if key == "per_class":
                flat |= {f"{split}_recall_{c}": v["recall"] for c, v in value.items()}
            elif value is not None:
                flat[f"{split}_{key}"] = value
    return flat


def log_run(name: str, params: dict, metrics: dict, seconds: float, files: list[Path]) -> str:
    """Log to MLFLOW_TRACKING_URI, or to a local SQLite file. Returns the run id."""
    load_dotenv(ROOT / ".env")
    server = os.environ.get("MLFLOW_TRACKING_URI")
    mlflow.set_tracking_uri(server or f"sqlite:///{ROOT}/mlflow.db")
    if not server and mlflow.get_experiment_by_name(EXPERIMENT) is None:
        # Without this, artifacts would land in whatever folder the command is run from.
        mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(flatten(metrics) | {"fit_seconds": seconds})
        for file in files:
            mlflow.log_artifact(str(file))
    return run.info.run_id
