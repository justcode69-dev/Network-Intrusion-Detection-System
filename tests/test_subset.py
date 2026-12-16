import zipfile

import numpy as np
import pytest

from nids.subset import build_subset

CFG = {"default_cap": 10, "caps": {"BENIGN": 20}, "chunk_rows": 7}
HEADER = "Flow ID, Source IP, Destination IP, Timestamp,Flow Bytes/s, Label\n"


def row(i: int, label: str, rate: str = "1.5") -> str:
    return f"id{i},10.0.0.1,10.0.0.2,3/7/2017 8:55,{rate},{label}\n"


@pytest.fixture
def zip_path(tmp_path):
    """Two CSVs with the real file's quirks: padded headers, blank rows, cp1252, Infinity."""
    monday = HEADER + "".join(row(i, "BENIGN") for i in range(50))
    thursday = (
        HEADER
        + "".join(row(i, "DoS Hulk") for i in range(15))
        + ",,,,,\n" * 5
        + "\n" * 2
        + "".join(row(i, "Web Attack \x96 XSS", "Infinity") for i in range(100, 103))
    )
    path = tmp_path / "flows.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("TrafficLabelling /monday.csv", monday.encode("latin-1"))
        z.writestr("TrafficLabelling /thursday.csv", thursday.encode("latin-1"))
    return path


def test_caps_big_classes_and_keeps_rare_ones(zip_path):
    df, summary = build_subset(zip_path, CFG, seed=42)
    assert df["Label"].value_counts().to_dict() == {
        "BENIGN": 20,
        "DoS Hulk": 10,
        "Web Attack - XSS": 3,
    }
    assert summary.loc["BENIGN", "full_rows"] == 50


def test_rows_after_blank_lines_stay_aligned(zip_path):
    df, _ = build_subset(zip_path, CFG, seed=42)
    web = df[df["Label"] == "Web Attack - XSS"]
    assert web["Flow ID"].tolist() == ["id100", "id101", "id102"]
    assert np.isinf(web["Flow Bytes/s"]).all()  # cleaning is a later step


def test_same_seed_gives_same_subset(zip_path):
    first, _ = build_subset(zip_path, CFG, seed=42)
    second, _ = build_subset(zip_path, CFG, seed=42)
    other, _ = build_subset(zip_path, CFG, seed=7)
    assert first.equals(second)
    assert not first.equals(other)
