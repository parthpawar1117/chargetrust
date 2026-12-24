import numpy as np
import pandas as pd

from src.wait_bound import WaitBound, coverage


def test_conformal_offset_hits_target_on_calibration_data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.uniform(0, 10, 3000)})
    y = np.where(rng.random(3000) < 0.8, 0.0, X.a * rng.exponential(3, 3000))
    m = WaitBound(features=["a"], q=0.9).fit(X[:2000], y[:2000], X[2000:], y[2000:])
    assert abs(coverage(y[2000:], m.predict(X[2000:])) - 0.9) < 0.02
    assert (m.predict(X) >= 0).all()
