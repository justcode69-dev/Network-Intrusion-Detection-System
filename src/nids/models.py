"""Model parts that end up inside the saved .joblib files.

A class defined in a script run with `python -m` is pickled as `__main__.<name>`, and then no
other program can load the file. So these live here and not in the training scripts.
"""

import numpy as np
import pandas as pd
import xgboost
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

# exponent applied to the "balanced" weight: 0 = no weights, 1 = fully balanced
WEIGHT_POWER = {"none": 0.0, "sqrt": 0.5, "balanced": 1.0}


def signed_log(x):
    """Compress flow features that span many orders of magnitude. Keeps the -1 sentinel."""
    return np.sign(x) * np.log1p(np.abs(x))


class XGBFlowClassifier(ClassifierMixin, BaseEstimator):
    """XGBClassifier that accepts text labels and can weight the classes."""

    def __init__(self, weighting: str = "none", params: dict | None = None):
        self.weighting = weighting
        self.params = params

    def fit(self, x, y):
        self.encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.encoder_.classes_
        weights = compute_sample_weight("balanced", y) ** WEIGHT_POWER[self.weighting]
        self.model_ = XGBClassifier(**(self.params or {}))
        self.model_.fit(x, self.encoder_.transform(y), sample_weight=weights)
        return self

    def predict_proba(self, x):
        return self.model_.predict_proba(x)

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(axis=1)]


def shap_values(model: XGBFlowClassifier, x: pd.DataFrame) -> np.ndarray:
    """Exact TreeSHAP from XGBoost itself, as log-odds: (rows, classes, features)."""
    data = xgboost.DMatrix(x)
    return model.model_.get_booster().predict(data, pred_contribs=True)[:, :, :-1]  # drop the bias
