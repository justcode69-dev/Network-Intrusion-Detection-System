import pandas as pd

from nids.prepare import class_table, to_markdown
from nids.split import assign_splits, check_leakage, session_id


def make_flows(label: str, minutes: int, per_minute: int, start: str) -> pd.DataFrame:
    times = pd.date_range(start, periods=minutes, freq="min").repeat(per_minute)
    return pd.DataFrame(
        {
            "Timestamp": times,
            "Flow ID": [f"{label}-{i}" for i in range(len(times))],
            "Label": label,
            "source_file": "day.csv",
            "x": [float(i) for i in range(len(times))],
        }
    )


def test_each_class_is_split_in_time_order():
    df = pd.concat(
        [
            make_flows("BENIGN", 100, 3, "2017-07-05 09:00"),
            make_flows("DoS Hulk", 10, 5, "2017-07-05 10:00"),
        ],
        ignore_index=True,
    )
    df["split"] = assign_splits(df, 0.6, 0.2)
    assert df[df["Label"] == "DoS Hulk"]["split"].value_counts().to_dict() == {
        "train": 30,
        "val": 10,
        "test": 10,
    }
    for _, group in df.groupby("Label"):
        times = group.groupby("split")["Timestamp"]
        assert times.max()["train"] < times.min()["val"]
        assert times.max()["val"] < times.min()["test"]


def test_sessions_stay_in_one_split():
    df = make_flows("BENIGN", 100, 1, "2017-07-05 09:00")
    df.loc[58:62, "Flow ID"] = "long-session"  # crosses the 60% cut
    df.loc[62, "Label"] = "Bot"  # mixed labels must not break the session
    df["split"] = assign_splits(df, 0.6, 0.2)
    assert df["split"].notna().all()
    assert df.loc[58:62, "split"].nunique() == 1
    assert check_leakage(df, ["x"]) == {"shared_sessions": 0, "shared_rows": 0}


def test_reused_port_after_a_long_gap_is_a_new_session():
    df = make_flows("DDoS", 20, 1, "2017-07-07 15:56").iloc[[10, 0, 4]]
    df["Flow ID"] = "same-5-tuple"
    sessions = session_id(df)  # minutes 10, 0, 4
    assert sessions[0] == sessions[4]
    assert sessions[10] != sessions[4]


def test_tiny_class_gets_test_rows_before_val_rows():
    df = make_flows("Infiltration", 2, 1, "2017-07-06 14:19")
    df["Flow ID"] = ["a", "b"]
    assert assign_splits(df, 0.6, 0.2).tolist() == ["train", "test"]


def test_check_leakage_detects_a_random_split():
    df = make_flows("BENIGN", 4, 1, "2017-07-05 09:00")
    df["Flow ID"] = "same"
    df["x"] = 1.0
    df["split"] = ["train", "test", "train", "test"]
    assert check_leakage(df, ["x"]) == {"shared_sessions": 1, "shared_rows": 1}


def test_class_table_renders_as_markdown():
    df = make_flows("BENIGN", 10, 1, "2017-07-05 09:00")
    df["split"] = assign_splits(df, 0.6, 0.2)
    text = to_markdown(class_table(df))
    assert text.splitlines()[0] == "| Label | train | val | test | total | share_% | sessions |"
    assert "| BENIGN | 6 | 2 | 2 | 10 | 100.0 | 10 |" in text
