import numpy as np
import pandas as pd
import pytest

from src.road import RoadKm
from src.recommendation_engine import Recommender, haversine_km
from tests.test_recommendation import STATIONS, StubAvail, StubWait
from src.simulator import simulate_network
from src.feature_engineering import build_world, station_history


class FakeOSRM:
    """Road km = 1.5 x straight line, so results are easy to check."""
    calls = 0

    def __call__(self, coords, sources, destinations):
        FakeOSRM.calls += 1
        c = np.array(coords)
        out = []
        for s in sources:
            out.append([1000 * 1.5 * float(haversine_km(c[s, 1], c[s, 0], c[d, 1], c[d, 0])) for d in destinations])
        return out


def test_matrix_and_origins_are_cached(tmp_path):
    r = RoadKm(STATIONS, cache=tmp_path / "road.json", fetch=FakeOSRM())
    straight = haversine_km(STATIONS.lat[0], STATIONS.lon[0], STATIONS.lat[1], STATIONS.lon[1])
    assert r.matrix[0, 1] == pytest.approx(1.5 * straight, abs=1e-3)
    r.prefetch([(18.49, 73.79), (18.51, 73.81)])
    n = FakeOSRM.calls
    km = r.from_point(18.49, 73.79)
    assert FakeOSRM.calls == n and km.shape == (len(STATIONS),)
    r2 = RoadKm(STATIONS, cache=tmp_path / "road.json", fetch=None)        # offline, from cache
    assert np.allclose(r2.from_point(18.49, 73.79), km)
    assert r2.from_point(18.0, 73.0) is None                              # unknown point, no network


def test_station_point_uses_matrix_row(tmp_path):
    r = RoadKm(STATIONS, cache=tmp_path / "road.json", fetch=FakeOSRM())
    assert np.allclose(r.from_point(STATIONS.lat[2], STATIONS.lon[2]), r.matrix[2])


def test_recommender_uses_road_km_without_extra_factor(tmp_path):
    snaps, sess, params = simulate_network(STATIONS, "A_normal", days=30)
    w = build_world(snaps, sess, params)
    road = RoadKm(STATIONS, cache=tmp_path / "road.json", fetch=FakeOSRM())
    rec = Recommender(w, station_history(w, sess), STATIONS, StubAvail([0.9] * 3), StubWait([0, 0, 0]), road=road)
    s = rec.score(18.49, 73.79, 27 * 1440 + 14 * 60).set_index("station_id")
    exp = road.from_point(18.49, 73.79)
    assert s.loc[STATIONS.station_id[0], "km"] == pytest.approx(exp[0])
    assert s.loc[STATIONS.station_id[0], "travel_min"] == pytest.approx(exp[0] / 24 * 60, abs=1e-6)
    assert (s.distance_source == "road (OSRM)").all()
