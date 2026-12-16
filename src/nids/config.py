"""Load configs/config.yaml and resolve the data directory."""

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path | None = None) -> dict:
    with open(path or ROOT / "configs" / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_dir() -> Path:
    """NIDS_DATA_DIR from the environment or .env, else <repo>/data."""
    load_dotenv(ROOT / ".env")
    return Path(os.environ.get("NIDS_DATA_DIR") or ROOT / "data")
