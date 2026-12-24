"""Upper bound on the wait: "90% of the time you wait at most X minutes".

Quantile gradient boosting at q=0.9, then split-conformal adjustment on the validation set
so that validation coverage is exactly the target. Test coverage is reported, not assumed.
Run:  python -m src.wait_bound
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.config import MODELS, REPORTS
from src.feature_engineering import FEATURES


def coverage(y, upper) -> float:
    return float(np.mean(np.asarray(y) <= np.asarray(upper)))


class WaitBound:
    def __init__(self, features=FEATURES, q: float = 0.9):
        self.features, self.q, self.offset = list(features), q, 0.0
        self.m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=300, learning_rate=0.05,
                                               random_state=0)

    def fit(self, X, y, Xv, yv):
        self.m.fit(X[self.features], y)
        resid = np.asarray(yv) - self.m.predict(Xv[self.features])
        n = len(resid)
        self.offset = float(np.quantile(resid, min(1.0, np.ceil((n + 1) * self.q) / n)))
        return self

    def predict(self, X):
        return np.clip(self.m.predict(X[self.features]) + self.offset, 0, None)


def main():
    from src.train import build_sets
    sets = build_sets()
    tr, va, te = (sets[k][sets[k].y_up == 1] for k in ("train", "val", "test"))
    wb = WaitBound().fit(tr, tr.y_wait, va, va.y_wait)
    up = wb.predict(te)
    res = {"target": 0.9, "val_coverage": round(coverage(va.y_wait, wb.predict(va)), 4),
           "test_coverage": round(coverage(te.y_wait, up), 4), "conformal_offset_min": round(wb.offset, 2),
           "test_mean_bound_min": round(float(up.mean()), 2), "test_median_bound_min": round(float(np.median(up)), 2),
           "by_scenario_test_coverage": {sc: round(coverage(g.y_wait, wb.predict(g)), 4) for sc, g in te.groupby("scenario")},
           "n_test": int(len(te))}
    print(res)
    joblib.dump(wb, MODELS / "wait_bound_model.pkl")
    (REPORTS / "wait_bound.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    from src.wait_bound import main as _main   # pickle the class under src.wait_bound, not __main__
    _main()
