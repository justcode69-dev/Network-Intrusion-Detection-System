import mlflow

from nids.tracking import flatten, log_run

METRICS = {
    "val": {
        "macro_f1": 0.5,
        "macro_f1_supported": None,
        "per_class": {"Bot": {"recall": 0.25, "precision": 1.0}},
    }
}


def test_flatten_prefixes_the_split_and_skips_missing_values():
    assert flatten(METRICS) == {"val_macro_f1": 0.5, "val_recall_Bot": 0.25}


def test_log_run_stores_params_metrics_and_files(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.chdir(tmp_path)  # artifacts go to ./mlruns
    artifact = tmp_path / "report.json"
    artifact.write_text("{}")

    run_id = log_run("demo", {"max_depth": 6}, METRICS, 1.5, [artifact])
    run = mlflow.get_run(run_id)
    assert run.data.params == {"max_depth": "6"}
    assert run.data.metrics["val_macro_f1"] == 0.5
    assert run.data.metrics["fit_seconds"] == 1.5
    assert [f.path for f in mlflow.MlflowClient().list_artifacts(run_id)] == ["report.json"]
