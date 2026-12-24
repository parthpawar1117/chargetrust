import numpy as np
import pandas as pd
import pytest

from src.simulator import simulate_network
from src.feature_engineering import build_world, station_history
from src.recommendation_engine import Recommender, haversine_km, travel_minutes

STATIONS = pd.DataFrame({"station_id": ["S0", "S1", "S2"], "display_name": ["Near", "Mid", "Far"],
                         "lat": [18.500, 18.520, 18.560], "lon": [73.800, 73.800, 73.800], "sim_ports": [2, 2, 2]})


class StubAvail:
    def __init__(self, p): self.p = np.asarray(p, float)
    def predict_proba(self, X): return self.p[: len(X)]


class StubWait:
    chosen = "gbm"
    def __init__(self, w): self.w = np.asarray(w, float)
    def predict(self, X, baselines=None): return self.w[: len(X)]


@pytest.fixture(scope="module")
def world():
    snaps, sess, params = simulate_network(STATIONS, "A_normal", days=30)
    w = build_world(snaps, sess, params)
    return w, station_history(w, sess)


def rec(world, p, wt):
    w, h = world
    return Recommender(w, h, STATIONS, StubAvail(p), StubWait(wt))


def test_haversine_and_travel():
    assert haversine_km(18.5, 73.8, 18.5, 73.8) == 0
    assert haversine_km(18.5, 73.8, 18.6, 73.8) == pytest.approx(11.12, abs=0.05)
    assert travel_minutes(10, 3 * 60) < travel_minutes(10, 18 * 60)       # peak is slower


def test_all_reliable_and_no_wait_means_nearest(world):
    r = rec(world, [1, 1, 1], [0, 0, 0])
    best = r.score(18.499, 73.8, 26 * 1440).iloc[0]
    assert best.station_id == "S0"


def test_dead_nearest_is_avoided(world):
    r = rec(world, [0.05, 0.95, 0.95], [0, 0, 0])
    assert r.score(18.499, 73.8, 26 * 1440).iloc[0].station_id == "S1"


def test_long_queue_beats_distance_when_cheaper(world):
    r = rec(world, [1, 1, 1], [60, 0, 0])
    assert r.score(18.499, 73.8, 26 * 1440).iloc[0].station_id == "S1"


def test_excluded_never_chosen(world):
    r = rec(world, [1, 1, 1], [0, 0, 0])
    s = r.score(18.499, 73.8, 26 * 1440, exclude={"S0"})
    assert "S0" not in set(s.station_id)


def test_expected_minutes_formula(world):
    r = rec(world, [0.5, 1, 1], [10, 0, 0])
    s = r.score(18.499, 73.8, 26 * 1440).set_index("station_id")
    row = s.loc["S0"]
    assert row.expected_min == pytest.approx(row.travel_min + 0.5 * 10 + 0.5 * row.fallback_min, rel=1e-6)


def test_strategies_follow_their_rules(world):
    r = rec(world, [1, 1, 1], [0, 0, 0])
    s = r.score(18.499, 73.8, 26 * 1440)
    s.loc[s.station_id == "S0", "reported"] = "offline"
    assert r.choose("nearest", s) == "S0"
    assert r.choose("nearest_available", s) == "S1"
    assert r.choose("chargetrust", s) == s.iloc[0].station_id


def test_explanation_names_both_stations(world):
    r = rec(world, [0.5, 0.95, 0.95], [60, 0, 0])
    s = r.score(18.499, 73.8, 26 * 1440)
    text = r.explain(s)
    assert s.iloc[0].station_id == "S1"
    assert "Mid" in text and "Near" in text and "longer predicted wait" in text
    assert "guarantee" not in text.lower() or "not a guarantee" in text.lower()


def test_three_categories(world):
    r = rec(world, [0.6, 0.99, 0.9], [0, 20, 0])
    cats = r.categories(r.score(18.499, 73.8, 26 * 1440))
    assert set(cats) == {"best_overall", "fastest_alternative", "most_reliable_alternative"}
    assert cats["best_overall"] not in (cats["fastest_alternative"], cats["most_reliable_alternative"])


def test_optional_wait_bound_column_does_not_change_ranking(world):
    class Bound:
        def predict(self, X): return np.full(len(X), 12.0)
    r = rec(world, [0.9, 0.9, 0.9], [0, 5, 10])
    before = r.score(18.5, 73.8, 27 * 1440).station_id.tolist()
    r.wb = Bound()
    s = r.score(18.5, 73.8, 27 * 1440)
    assert s.station_id.tolist() == before and (s.wait_p90 == 12.0).all()
