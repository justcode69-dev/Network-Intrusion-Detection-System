"""Train the baselines: majority class, logistic regression, random forest."""

import time

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from nids.clean import feature_columns
from nids.config import ROOT, data_dir, load_config
from nids.evaluate import METRICS_DIR, build_results, save_evaluation
from nids.models import signed_log
from nids.split import SPLITS
from nids.tracking import log_run


def load_splits() -> tuple[dict, dict]:
    """Return ({split: features}, {split: labels})."""
    frames = {s: pd.read_parquet(data_dir() / "processed" / f"{s}.parquet") for s in SPLITS}
    features = feature_columns(frames["train"])
    return {s: f[features] for s, f in frames.items()}, {s: f["Label"] for s, f in frames.items()}


def build_models(cfg: dict, seed: int) -> dict[str, Pipeline]:
    """No class weights here: step 4 measures what imbalance handling adds."""
    return {
        "majority": make_pipeline(DummyClassifier(strategy="most_frequent")),
        "logistic_regression": make_pipeline(
            FunctionTransformer(signed_log, feature_names_out="one-to-one"),
            StandardScaler(),
            LogisticRegression(**cfg["logistic_regression"], random_state=seed),
        ),
        "random_forest": make_pipeline(
            RandomForestClassifier(**cfg["random_forest"], n_jobs=-1, random_state=seed)
        ),
    }


def train_and_save(name: str, model, x: dict, y: dict, params: dict) -> dict:
    """Fit, evaluate on val and test, save the model and log the run to MLflow."""
    start = time.perf_counter()
    model.fit(x["train"], y["train"])
    seconds = time.perf_counter() - start
    metrics = save_evaluation(name, y, {s: model.predict(x[s]) for s in ["val", "test"]})

    model_path = ROOT / "models" / f"{name}.joblib"
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump(model, model_path, compress=3)
    files = [model_path, METRICS_DIR / f"{name}.json", METRICS_DIR / f"{name}_confusion.csv"]
    log_run(name, {"model": name, **params}, metrics, seconds, files)
    print(f"{name}: fit {seconds:.0f}s, val macro-F1 {metrics['val']['macro_f1']:.4f}", flush=True)
    return metrics


def write_results() -> str:
    report = build_results()
    (ROOT / "reports" / "results.md").write_text(report, encoding="utf-8")
    return report


def main() -> None:
    cfg = load_config()
    x, y = load_splits()
    for name, model in build_models(cfg["baselines"], cfg["seed"]).items():
        train_and_save(name, model, x, y, cfg["baselines"].get(name, {}))
    print(write_results())


if __name__ == "__main__":
    main()
