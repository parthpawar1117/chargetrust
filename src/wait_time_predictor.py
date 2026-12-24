"""Model B: minutes a driver waits for a free port, given the station is working.

The gradient-boosted model is used only if it beats every baseline on validation
RMSE; otherwise the best baseline is used and that choice is recorded. RMSE, not
MAE, decides because the ranker needs the expected (mean) wait, and RMSE is
minimised by the mean while MAE is minimised by the median (mostly zero here).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from src.feature_engineering import FEATURES


class WaitModel:
    def __init__(self, seed: int = 0):
        self.reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                 l2_regularization=1.0, random_state=seed)
        self.chosen = "gbm"
        self.val_mae, self.val_rmse = {}, {}

    def fit(self, X, y, X_val, y_val, baselines_val: dict | None = None):
        self.reg.fit(X[FEATURES], y)
        cands = {"gbm": self._gbm(X_val), **{k: np.asarray(v, float) for k, v in (baselines_val or {}).items()}}
        y = np.asarray(y_val, float)
        self.val_mae = {k: float(np.mean(np.abs(p - y))) for k, p in cands.items()}
        self.val_rmse = {k: float(np.sqrt(np.mean((p - y) ** 2))) for k, p in cands.items()}
        self.chosen = min(self.val_rmse, key=self.val_rmse.get)
        return self

    def _gbm(self, X):
        return np.clip(self.reg.predict(X[FEATURES]), 0.0, None)

    def predict(self, X, baselines: dict | None = None):
        if self.chosen == "gbm":
            return self._gbm(X)
        return np.clip(np.asarray(baselines[self.chosen], float), 0.0, None)
