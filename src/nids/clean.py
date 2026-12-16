"""Clean the CIC-IDS2017 subset: timestamps, invalid rows, duplicates, useless columns."""

import numpy as np
import pandas as pd

# Kept for splitting and error analysis, never used as model inputs. IPs and source ports
# identify the lab machines, so a model would memorise them instead of learning behaviour.
META = [
    "source_file",
    "source_row",
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Timestamp",
    "Label",
]

CONSTANT = [
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
]

# column -> the identical column that is kept
COPIES = {
    "Fwd Header Length.1": "Fwd Header Length",
    "Subflow Fwd Packets": "Total Fwd Packets",
    "Subflow Bwd Packets": "Total Backward Packets",
    "SYN Flag Count": "Fwd PSH Flags",
    "CWE Flag Count": "Fwd URG Flags",
}

# Negative values here are extractor bugs. Init_Win_bytes_* = -1 means "no TCP window"
# and is valid, so those columns are not listed.
NON_NEGATIVE = ["Flow Duration", "Fwd Header Length", "Bwd Header Length", "min_seg_size_forward"]


def parse_timestamp(text: pd.Series) -> pd.Series:
    """Day-first times on a 12-hour clock without AM/PM.

    Capture ran from about 08:40 to 17:10, so an hour of 1-7 can only be afternoon.
    """
    time = pd.to_datetime(text, format="mixed", dayfirst=True)
    return time + pd.to_timedelta(np.where(time.dt.hour < 8, 12, 0), unit="h")


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META]


def clean(df: pd.DataFrame, exclude_labels: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean data, rows removed per class and reason)."""
    for column, kept in COPIES.items():
        if not df[column].equals(df[kept]):
            raise ValueError(f"{column} is no longer identical to {kept}")
    for column in CONSTANT:
        if df[column].nunique() > 1:
            raise ValueError(f"{column} is no longer constant")

    df = df.drop(columns=CONSTANT + list(COPIES))
    df["Timestamp"] = parse_timestamp(df["Timestamp"])
    features = feature_columns(df)
    removed = {}

    def drop(reason: str, bad: pd.Series) -> None:
        nonlocal df
        removed[reason] = df.loc[bad, "Label"].value_counts()
        df = df[~bad]

    drop("excluded", df["Label"].isin(exclude_labels))
    drop("nan_or_inf", ~np.isfinite(df[features]).all(axis=1))
    drop("negative", (df[NON_NEGATIVE] < 0).any(axis=1))
    df = df.sort_values(["Timestamp", "source_file", "source_row"])  # keep the earliest copy
    drop("duplicate", df.duplicated(subset=features + ["Label"]))

    removed["kept"] = df["Label"].value_counts()
    return df.reset_index(drop=True), pd.DataFrame(removed).fillna(0).astype(int)
