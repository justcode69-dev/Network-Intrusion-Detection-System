import numpy as np
import pandas as pd
import pytest

from nids.clean import CONSTANT, COPIES, META, NON_NEGATIVE, clean, feature_columns, parse_timestamp


def make_raw(n: int) -> pd.DataFrame:
    """n valid, distinct flows with every column the cleaner expects."""
    df = pd.DataFrame({c: np.zeros(n) for c in [*CONSTANT, *COPIES, *COPIES.values()]})
    for column in [*NON_NEGATIVE, "Flow Bytes/s", "Init_Win_bytes_forward"]:
        df[column] = np.arange(n, dtype=float)
    df["Fwd Header Length.1"] = df["Fwd Header Length"]
    for column in META:
        df[column] = "x"
    df["source_row"] = range(n)
    df["Timestamp"] = "3/7/2017 9:00"
    df["Label"] = "BENIGN"
    return df


def test_parse_timestamp_restores_afternoon_and_day_first():
    parsed = parse_timestamp(pd.Series(["5/7/2017 8:42", "5/7/2017 5:08", "03/07/2017 12:30:05"]))
    assert parsed.tolist() == [
        pd.Timestamp("2017-07-05 08:42"),
        pd.Timestamp("2017-07-05 17:08"),
        pd.Timestamp("2017-07-03 12:30:05"),
    ]


def test_clean_removes_each_kind_of_bad_row():
    raw = make_raw(7)
    raw.loc[0, "Label"] = "Heartbleed"
    raw.loc[1, "Flow Bytes/s"] = np.inf
    raw.loc[2, "Flow Bytes/s"] = np.nan
    raw.loc[3, "Flow Duration"] = -1
    raw.loc[4, "Init_Win_bytes_forward"] = -1  # valid: no TCP window
    features = feature_columns(raw)
    raw.loc[6, features] = raw.loc[5, features]

    df, removed = clean(raw, ["Heartbleed"])
    assert df["source_row"].tolist() == [4, 5]
    assert removed.loc["BENIGN"].to_dict() == {
        "excluded": 0,
        "nan_or_inf": 2,
        "negative": 1,
        "duplicate": 1,
        "kept": 2,
    }


def test_same_features_with_different_labels_are_both_kept():
    raw = make_raw(2)
    features = feature_columns(raw)
    raw.loc[1, features] = raw.loc[0, features]
    raw.loc[1, "Label"] = "DoS Hulk"
    assert len(clean(raw, [])[0]) == 2


def test_identifiers_are_not_features():
    df, _ = clean(make_raw(3), [])
    features = feature_columns(df)
    assert not set(features) & {"Flow ID", "Source IP", "Destination IP", "Source Port", "Label"}
    assert not set(features) & {*CONSTANT, *COPIES}


def test_clean_fails_if_a_dropped_column_carries_information():
    raw = make_raw(3)
    raw.loc[0, "SYN Flag Count"] = 1
    with pytest.raises(ValueError, match="SYN Flag Count"):
        clean(raw, [])
