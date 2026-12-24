import numpy as np
import pandas as pd
import pytest

from src.simulator import simulate_network
from src.feature_engineering import build_world, station_history
from src.recommendation_engine import Recommender
from src.evaluation import make_requests, run_request, summarise, oracle_minutes

STATIONS = pd.DataFrame({"station_id": ["S0", "S1", "S2"], "display_name": ["Near", "Mid", "Far"],
                         "lat": [18.500, 18.520, 18.560], "lon": [73.800, 73.800, 73.800], "sim_ports": [2, 2, 2]})


class StubAvail:
    def predict_proba(self, X): return np.ones(len(X))


class StubWait:
    chosen = "gbm"
    def predict(self, X, baselines=None): return np.zeros(len(X))


@pytest.fixture(scope="module")
def setup():
    snaps, sess, params = simulate_network(STATIONS, "C_high", days=30)
    w = build_world(snaps, sess, params)
    return w, Recommender(w, station_history(w, sess), STATIONS, StubAvail(), StubWait())


def test_requests_are_reproducible_and_in_test_window(setup):
    w, _ = setup
    a, b = make_requests(STATIONS, 50, seed=3), make_requests(STATIONS, 50, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert a.t0.min() >= 25.5 * 1440 and a.t0.max() <= 30 * 1440 - 240


def test_outcome_matches_world(setup):
    w, r = setup
    req = make_requests(STATIONS, 40, seed=4)
    for q in req.itertuples():
        out = run_request(w, r, q, ["nearest"])["nearest"]
        first = r.score(q.lat, q.lon, q.t0)
        row = first.set_index("station_id").loc[out["first_choice"]]
        i = list(STATIONS.station_id).index(out["first_choice"])
        i1 = w.idx(q.t0 + row.travel_min)
        if w.up[i, i1]:
            assert out["attempts"] == 1 and not out["failed_any"]
            assert out["minutes"] == pytest.approx(row.travel_min + w.vw[i, i1])
        else:
            assert out["failed_any"] and (out["attempts"] > 1 or out["minutes"] == 180)


def test_oracle_is_a_lower_bound_for_single_trips(setup):
    w, r = setup
    req = make_requests(STATIONS, 30, seed=5)
    for q in req.itertuples():
        out = run_request(w, r, q, ["nearest"])["nearest"]
        if out["attempts"] == 1 and not out["failed_any"]:
            assert oracle_minutes(w, r, q) <= out["minutes"] + 1e-9


def test_summary_metrics():
    rows = pd.DataFrame({"scenario": "X", "strategy": ["a"] * 4 + ["b"] * 4, "request": list(range(4)) * 2,
                         "minutes": [10, 20, 30, 40, 5, 5, 5, 5], "failed_any": [1, 0, 0, 0, 0, 0, 0, 0],
                         "attempts": [2, 1, 1, 1, 1, 1, 1, 1], "oracle": [5] * 8, "predicted": [np.nan] * 8})
    s = summarise(rows)["X"]
    assert s["a"]["mean_minutes"] == 25 and s["b"]["mean_minutes"] == 5
    assert s["a"]["failed_arrival_rate"] == 0.25 and s["a"]["mean_regret"] == 20
