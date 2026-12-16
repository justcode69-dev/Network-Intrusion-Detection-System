import sys

import numpy as np
import pandas as pd
import pytest

from nids import drift
from nids.schema import FEATURES

CFG = {"min_rows": 200, "ks_threshold": 0.2, "feature_share": 0.2}


def make_traffic(seed: int, small_port_shift: float = 0.0) -> pd.DataFrame:
    """20,000 web flows and 300 flows on port 8080, which can change its behaviour."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.random((20_300, len(FEATURES))), columns=FEATURES)
    df[drift.PORT] = [80] * 20_000 + [8080] * 300
    behaviour = [f for f in FEATURES if f != drift.PORT]
    df.loc[df[drift.PORT] == 8080, behaviour] += small_port_shift
    return df


def test_same_behaviour_is_not_drift():
    table = drift.check_drift(make_traffic(0), make_traffic(1), CFG)
    assert list(table.index) == ["all traffic", "port 80", "port 8080"]
    assert (table["drift"] == "no").all()


def test_change_on_a_small_port_is_found_only_by_the_port_check():
    table = drift.check_drift(make_traffic(0), make_traffic(1, small_port_shift=1.0), CFG)
    assert table["drift"].to_dict() == {"all traffic": "no", "port 80": "no", "port 8080": "YES"}


def test_ports_with_few_rows_are_skipped():
    table = drift.check_drift(make_traffic(0), make_traffic(1), CFG | {"min_rows": 301})
    assert "port 8080" not in table.index


def test_command_writes_a_report_and_can_fail(tmp_path, monkeypatch):
    make_traffic(0).to_parquet(tmp_path / "old.parquet")
    make_traffic(1, small_port_shift=1.0).to_csv(tmp_path / "new.csv", index=False)
    args = ["drift", "--reference", str(tmp_path / "old.parquet")]
    args += ["--current", str(tmp_path / "new.csv"), "--output", str(tmp_path / "drift.md")]
    monkeypatch.setattr(sys, "argv", args)
    drift.main()
    assert "**Drift found in:** port 8080" in (tmp_path / "drift.md").read_text()

    monkeypatch.setattr(sys, "argv", [*args, "--fail-on-drift"])
    with pytest.raises(SystemExit) as error:
        drift.main()
    assert error.value.code == 1


def test_missing_features_are_named(tmp_path):
    pd.DataFrame({drift.PORT: [80]}).to_parquet(tmp_path / "bad.parquet")
    with pytest.raises(ValueError, match="lacks 65 features"):
        drift.read_flows(tmp_path / "bad.parquet")
