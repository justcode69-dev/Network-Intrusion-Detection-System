"""Write a small labelled CSV of test flows, so the dashboard can be tried without the dataset."""

import pandas as pd

from nids.config import ROOT, data_dir, load_config
from nids.schema import FEATURES

SAMPLE_PATH = ROOT / "examples" / "sample_flows.csv"


def make_sample(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """Up to `per_class` flows of every class, in random order. Not a realistic traffic mix."""
    parts = [g.sample(min(len(g), per_class), random_state=seed) for _, g in df.groupby("Label")]
    return pd.concat(parts).sample(frac=1, random_state=seed)[[*FEATURES, "Label"]]


def main() -> None:
    cfg = load_config()
    test = pd.read_parquet(data_dir() / "processed" / "test.parquet")
    sample = make_sample(test, cfg["dashboard"]["sample_rows_per_class"], cfg["seed"])
    sample.to_csv(SAMPLE_PATH, index=False)
    print(f"{len(sample)} flows written to {SAMPLE_PATH}")


if __name__ == "__main__":
    main()
