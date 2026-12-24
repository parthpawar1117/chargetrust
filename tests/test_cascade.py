import numpy as np
import pandas as pd

from src.cascade import knock_out
from src.evaluation import run_request
from tests.test_evaluation import STATIONS, StubAvail, StubWait  # noqa: F401
from src.simulator import simulate_network
from src.feature_engineering import build_world, station_history
from src.recommendation_engine import Recommender


def _world():
    snaps, sess, params = simulate_network(STATIONS, "A_normal", days=30)
    return build_world(snaps, sess, params), sess


def test_knock_out_copies_and_hides_from_feed():
    w, _ = _world()
    t0 = 27 * 1440
    w2 = knock_out(w, "S1", t0, hours=3)
    i, a, b = 1, w.idx(t0), w.idx(t0 + 180)
    assert not w2.up[i, a:b].any()
    assert (w2.up[[0, 2]] == w.up[[0, 2]]).all()           # other stations untouched
    assert (w2.reported == w.reported).all()                # the feed has not noticed yet
    assert w.up is not w2.up                                 # original world unchanged


def test_path_records_every_stop_and_reroutes():
    w, sess = _world()
    rec = Recommender(w, station_history(w, sess), STATIONS, StubAvail(), StubWait())
    q = pd.Series({"lat": 18.499, "lon": 73.800, "t0": 27 * 1440.0})
    base = run_request(w, rec, q, ["chargetrust"])["chargetrust"]
    first = base["path"][0]["station_id"]
    w2 = knock_out(w, first, q.t0, hours=4)
    rec2 = Recommender(w2, station_history(w2, sess), STATIONS, StubAvail(), StubWait())
    out = run_request(w2, rec2, q, ["chargetrust"])["chargetrust"]
    assert out["path"][0]["station_id"] == first and out["path"][0]["working"] is False
    assert len(out["path"]) >= 2 and out["path"][1]["station_id"] != first
    assert out["minutes"] >= base["minutes"]
    assert all(p["arrive_min"] >= 0 for p in out["path"])
