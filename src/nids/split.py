"""Leakage-safe train/val/test split: chronological within each class, sessions kept whole."""

import pandas as pd

SPLITS = ["train", "val", "test"]

# Attack tools reuse a source port after 10+ minutes, so the 5-tuple (Flow ID) alone would
# merge separate connections. The extractor cuts flows at about 2 minutes, so pieces of one
# connection start close together. 5 minutes leaves room for rows the subset left out.
SESSION_GAP = pd.Timedelta(minutes=5)


def session_id(df: pd.DataFrame) -> pd.Series:
    """Number the sessions: same Flow ID, with no gap longer than SESSION_GAP."""
    ordered = df[["Flow ID", "Timestamp"]].sort_values(["Flow ID", "Timestamp"])
    new_id = ordered["Flow ID"] != ordered["Flow ID"].shift()
    long_gap = ordered["Timestamp"].diff() > SESSION_GAP
    return (new_id | long_gap).cumsum().reindex(df.index)


def assign_splits(df: pd.DataFrame, train: float, val: float) -> pd.Series:
    """Return the split name of every row.

    Each session is placed by its first minute, and each minute of a class goes to one split.
    So neither a connection nor a one-minute burst of an attack is on both sides of a cut.
    df needs a unique index.
    """
    work = pd.DataFrame(
        {
            "session": session_id(df),
            "minute": df["Timestamp"].dt.floor("min"),
            "label": df["Label"],
            "file": df["source_file"],
        }
    )
    # A few sessions mix BENIGN and attack flows: place them with the attack class.
    work["is_benign"] = work["label"] == "BENIGN"
    first = work.sort_values(["is_benign", "minute"], kind="stable").groupby("session").first()
    sessions = first[["label", "file"]].copy()
    sessions["minute"] = work.groupby("session")["minute"].min()
    sessions["rows"] = work.groupby("session").size()

    stratum = ["label", "file"]
    blocks = sessions.groupby(stratum + ["minute"])["rows"].sum().reset_index()
    grouped = blocks.groupby(stratum)["rows"]
    middle = (grouped.cumsum() - blocks["rows"] / 2) / grouped.transform("sum")
    blocks["split"] = "test"
    blocks.loc[middle < train + val, "split"] = "val"
    blocks.loc[middle < train, "split"] = "train"

    # Tiny classes can end up without test rows. Testing matters more than validation there.
    has_test = blocks["split"].eq("test").groupby([blocks[c] for c in stratum]).transform("any")
    blocks.loc[~has_test & (blocks["split"] == "val"), "split"] = "test"

    placed = sessions.reset_index().merge(blocks.drop(columns="rows"), on=stratum + ["minute"])
    return work["session"].map(placed.set_index("session")["split"])


def check_leakage(df: pd.DataFrame, features: list[str]) -> dict[str, int]:
    """Count sessions and exact (features, label) rows that occur in more than one split."""
    rows = pd.util.hash_pandas_object(df[features + ["Label"]], index=False)
    return {
        "shared_sessions": int((df["split"].groupby(session_id(df)).nunique() > 1).sum()),
        "shared_rows": int((df["split"].groupby(rows).nunique() > 1).sum()),
    }
