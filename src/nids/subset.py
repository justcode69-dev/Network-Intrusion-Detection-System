"""Build a class-capped subset of CIC-IDS2017 without loading the full data into RAM.

Pass 1 reads only the labels and picks rows. Pass 2 reads the CSVs in chunks and keeps
the picked rows. The CSVs are read straight from the zip, so nothing is extracted.
"""

import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from nids.config import ROOT, data_dir, load_config

ENCODING = "cp1252"  # the web-attack labels contain a Windows-1252 dash
TEXT_COLUMNS = ["Flow ID", "Source IP", "Destination IP", "Timestamp", "Label"]


def clean_label(labels: pd.Series) -> pd.Series:
    """'Web Attack <bad dash> XSS' -> 'Web Attack - XSS'."""
    return labels.str.strip().str.replace(r"\s*[^\x00-\x7F]+\s*", " - ", regex=True)


def csv_members(archive: zipfile.ZipFile) -> list[str]:
    return sorted(n for n in archive.namelist() if n.lower().endswith(".csv"))


def read_labels(archive: zipfile.ZipFile) -> pd.DataFrame:
    """One row per labelled flow: member, row_index, Label. Blank rows are dropped."""
    parts = []
    for member in csv_members(archive):
        with archive.open(member) as f:
            # skip_blank_lines=False keeps row_index identical in both passes.
            labels = pd.read_csv(
                f,
                usecols=lambda c: c.strip() == "Label",
                encoding=ENCODING,
                skip_blank_lines=False,
                dtype=str,
            ).iloc[:, 0]
        part = pd.DataFrame({"member": member, "row_index": labels.index, "Label": labels})
        print(f"{PurePosixPath(member).name}: {len(part)} rows, {labels.isna().sum()} blank")
        parts.append(part.dropna(subset=["Label"]))
    index = pd.concat(parts, ignore_index=True)
    index["Label"] = clean_label(index["Label"])
    return index


def pick_rows(index: pd.DataFrame, caps: dict, default_cap: int, seed: int) -> pd.DataFrame:
    """Uniformly sample each class down to its cap. Classes below the cap are kept whole."""
    picked = [
        group.sample(n=min(len(group), caps.get(label, default_cap)), random_state=seed)
        for label, group in index.groupby("Label")
    ]
    return pd.concat(picked).sort_values(["member", "row_index"])


def read_rows(archive: zipfile.ZipFile, picked: pd.DataFrame, chunk_rows: int) -> pd.DataFrame:
    parts = []
    for member, group in picked.groupby("member"):
        wanted = group["row_index"].to_numpy()
        with archive.open(member) as f:
            chunks = pd.read_csv(
                f,
                encoding=ENCODING,
                skip_blank_lines=False,
                chunksize=chunk_rows,
                dtype={c: str for name in TEXT_COLUMNS for c in (name, f" {name}")},
            )
            for chunk in chunks:
                part = chunk[np.isin(chunk.index, wanted)].copy()
                part.columns = part.columns.str.strip()
                part.insert(0, "source_file", PurePosixPath(member).name)
                part.insert(1, "source_row", part.index)
                parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    df["Label"] = clean_label(df["Label"])
    return df


def build_subset(zip_path: Path, cfg: dict, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (subset, summary of full vs subset rows per class)."""
    with zipfile.ZipFile(zip_path) as archive:
        index = read_labels(archive)
        picked = pick_rows(index, cfg["caps"], cfg["default_cap"], seed)
        df = read_rows(archive, picked, cfg["chunk_rows"])
    if len(df) != len(picked):
        raise RuntimeError(f"Picked {len(picked)} rows but read {len(df)}")
    summary = pd.DataFrame(
        {"full_rows": index["Label"].value_counts(), "subset_rows": df["Label"].value_counts()}
    ).sort_values("full_rows", ascending=False)
    return df, summary


def main() -> None:
    cfg = load_config()
    zip_path = data_dir() / "raw" / cfg["dataset"]["filename"]
    if not zip_path.exists():
        raise SystemExit(f"{zip_path} not found. Run: python -m nids.download")

    df, summary = build_subset(zip_path, cfg["subset"], cfg["seed"])

    out = data_dir() / "interim" / "subset.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    report = ROOT / "reports" / "subset_summary.csv"
    report.parent.mkdir(exist_ok=True)
    summary.to_csv(report)

    print(summary.to_string())
    print(f"Total: {summary['full_rows'].sum()} -> {len(df)} rows, {df.shape[1]} columns")
    print(f"Saved {out} ({out.stat().st_size / 1e6:.0f} MB) and {report}")


if __name__ == "__main__":
    main()
