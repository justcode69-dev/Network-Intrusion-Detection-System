from nids.config import data_dir, load_config


def test_config_has_required_values():
    cfg = load_config()
    assert len(cfg["dataset"]["sha256"]) == 64
    assert cfg["dataset"]["url"].startswith("https://")
    assert cfg["subset"]["default_cap"] > 0


def test_data_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("NIDS_DATA_DIR", str(tmp_path))
    assert data_dir() == tmp_path
