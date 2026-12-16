"""Train XGBoost with four ways of handling class imbalance. All else stays equal."""

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline as make_resampling_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from nids.config import load_config
from nids.models import WEIGHT_POWER, XGBFlowClassifier, signed_log
from nids.train_baselines import load_splits, train_and_save, write_results


def smote_targets(y: pd.Series, min_rows: int) -> dict[str, int]:
    """Raise every class below min_rows to min_rows."""
    counts = y.value_counts()
    return {label: min_rows for label in counts[counts < min_rows].index}


def build_variants(y_train: pd.Series, cfg: dict, seed: int) -> dict:
    params = cfg["params"] | {"n_jobs": -1, "random_state": seed}
    variants = {f"xgboost_{w}": XGBFlowClassifier(w, params) for w in WEIGHT_POWER}
    # SMOTE interpolates between nearest neighbours, so it needs features on one scale.
    # The pipeline resamples only in fit(), never when predicting.
    variants["xgboost_smote"] = make_resampling_pipeline(
        FunctionTransformer(signed_log, feature_names_out="one-to-one"),
        StandardScaler(),
        SMOTE(sampling_strategy=smote_targets(y_train, cfg["smote_min_rows"]), random_state=seed),
        XGBFlowClassifier("none", params),
    )
    return variants


def main() -> None:
    cfg = load_config()
    x, y = load_splits()
    for name, model in build_variants(y["train"], cfg["xgboost"], cfg["seed"]).items():
        params = cfg["xgboost"]["params"] | {"imbalance": name.removeprefix("xgboost_")}
        if name == "xgboost_smote":
            params["smote_min_rows"] = cfg["xgboost"]["smote_min_rows"]
        train_and_save(name, model, x, y, params)
    print(write_results())


if __name__ == "__main__":
    main()
