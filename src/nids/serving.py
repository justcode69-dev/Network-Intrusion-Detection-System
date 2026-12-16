"""Load the trained model for the API and the dashboard."""

import os
from pathlib import Path

import joblib
from dotenv import load_dotenv

from nids.config import ROOT, load_config
from nids.schema import FEATURES


def model_path() -> Path:
    """NIDS_MODEL_PATH from the environment or .env, else the model named in config.yaml."""
    load_dotenv(ROOT / ".env")
    default = ROOT / "models" / f"{load_config()['serving']['model']}.joblib"
    return Path(os.environ.get("NIDS_MODEL_PATH") or default)


def load_model(path: Path):
    """Load a model file. Only load files you trained: joblib can run code from the file."""
    if not path.exists():
        raise RuntimeError(f"{path} not found. Train it first: python -m nids.train_xgboost")
    model = joblib.load(path)
    expected = model.model_.get_booster().feature_names
    if expected != FEATURES:
        raise RuntimeError(f"{path} was trained on other features than the API schema")
    return model
