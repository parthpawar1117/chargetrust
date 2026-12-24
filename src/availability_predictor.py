"""Model A: probability that a station is working when the driver arrives."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

from src.feature_engineering import FEATURES


class AvailabilityModel:
    """Gradient-boosted classifier, calibrated with isotonic regression on the validation set."""

    def __init__(self, seed: int = 0):
        self.clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                  l2_regularization=1.0, random_state=seed)
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")

    def fit(self, X, y, X_val, y_val):
        self.clf.fit(X[FEATURES], y)
        self.iso.fit(self.clf.predict_proba(X_val[FEATURES])[:, 1], y_val)
        return self

    def predict_raw(self, X):
        return self.clf.predict_proba(X[FEATURES])[:, 1]

    def predict_proba(self, X):
        return np.clip(self.iso.predict(self.predict_raw(X)), 0.0, 1.0)
