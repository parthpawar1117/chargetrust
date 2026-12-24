import numpy as np
import pandas as pd
import pytest

from src.queueing_baseline import erlang_c_wait
from src.availability_predictor import AvailabilityModel
from src.wait_time_predictor import WaitModel
from src.feature_engineering import FEATURES


def test_erlang_c_matches_mm1():
    lam, mu = 0.5, 1.0
    assert erlang_c_wait(lam, mu, 1) == pytest.approx((lam / mu) / (mu - lam))


def test_erlang_c_matches_mm2_textbook():
    assert erlang_c_wait(1.0, 1.0, 2) == pytest.approx(1 / 3)


def test_erlang_c_not_applicable_when_overloaded():
    assert erlang_c_wait(2.0, 1.0, 2) is None
    assert erlang_c_wait(0.0, 1.0, 2) == 0.0


def _frame(n, seed):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.random((n, len(FEATURES))), columns=FEATURES)
    X["rep_offline"] = (rng.random(n) < 0.3).astype(int)
    X["mins_since_start"] = rng.uniform(0, 2880, n)
    logit = 2.0 - 4 * X.rep_offline - X.mins_since_start / 600
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    w = np.where(y == 1, 30 * X.busy_share + rng.normal(0, 2, n).clip(-5, 5), np.nan)
    return X, y, np.clip(w, 0, None)


def test_availability_model_learns_and_outputs_probabilities():
    X, y, _ = _frame(6000, 1); Xv, yv, _ = _frame(2000, 2); Xt, yt, _ = _frame(2000, 3)
    m = AvailabilityModel().fit(X, y, Xv, yv)
    p = m.predict_proba(Xt)
    assert ((p >= 0) & (p <= 1)).all()
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(yt, p) > 0.75


def test_wait_model_falls_back_when_it_loses():
    X, y, w = _frame(4000, 4); Xv, yv, wv = _frame(1500, 5)
    up, upv = y == 1, yv == 1
    m = WaitModel().fit(X[up], w[up], Xv[upv], wv[upv],
                        baselines_val={"oracle_like": wv[upv] + 0.0})   # unbeatable baseline
    assert m.chosen == "oracle_like"
    m2 = WaitModel().fit(X[up], w[up], Xv[upv], wv[upv],
                         baselines_val={"zero": np.zeros(upv.sum())})
    assert m2.chosen == "gbm"
    assert (m2.predict(Xv) >= 0).all()


def test_erlang_c_respects_utilisation_cap():
    assert erlang_c_wait(0.95, 1.0, 1) is not None          # valid steady state
    assert erlang_c_wait(0.95, 1.0, 1, rho_max=0.9) is None  # but outside the trusted range
