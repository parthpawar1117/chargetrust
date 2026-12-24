import numpy as np
import pandas as pd
import pytest

from src.simulator import StationParams, simulate_station, simulate_network


def _params(**kw):
    base = dict(station_id="S1", ports=2, arrivals_per_day=14.0, downtime=0.30,
                mttr_h=4.0, detect_delay_h=3.0, feed_broken=False)
    base.update(kw)
    return StationParams(**base)


def test_same_seed_same_world():
    a, sa = simulate_station(_params(), days=10, seed=7)
    b, sb = simulate_station(_params(), days=10, seed=7)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(sa, sb)


def test_different_seed_different_world():
    a, _ = simulate_station(_params(), days=10, seed=7)
    b, _ = simulate_station(_params(), days=10, seed=8)
    assert not a["up"].equals(b["up"])


def test_downtime_matches_target():
    snaps, _ = simulate_station(_params(downtime=0.35, mttr_h=3.0), days=400, seed=1)
    assert abs((1 - snaps["up"].mean()) - 0.35) < 0.06


def test_no_service_during_outage():
    snaps, _ = simulate_station(_params(downtime=0.5), days=20, seed=3)
    down = snaps[~snaps["up"]]
    assert len(down) > 0
    assert (down["busy"] == 0).all() and (down["qlen"] == 0).all()
    assert down["virtual_wait"].isna().all()


def test_queue_forms_when_demand_exceeds_capacity():
    snaps, sess = simulate_station(_params(ports=1, arrivals_per_day=60, downtime=0.02), days=5, seed=4)
    up = snaps[snaps["up"]]
    assert up["qlen"].max() >= 2
    assert up["virtual_wait"].max() > 30
    served = sess[sess["outcome"] == "served"]
    assert (served["start"] >= served["arrival"]).all()
    assert served["wait"].max() > 0


def test_busy_never_exceeds_ports_and_wait_nonnegative():
    snaps, _ = simulate_station(_params(ports=3, arrivals_per_day=80), days=5, seed=5)
    assert snaps["busy"].max() <= 3
    assert (snaps["virtual_wait"].dropna() >= 0).all()


def test_stale_feed_reports_available_right_after_failure():
    snaps, _ = simulate_station(_params(downtime=0.5, detect_delay_h=6.0), days=30, seed=6)
    down = snaps[~snaps["up"]]
    # some outages are not yet reflected in the operator feed
    assert (down["reported"] != "offline").mean() > 0.2
    # but the feed eventually catches up
    assert (down["reported"] == "offline").mean() > 0.2


def test_broken_feed_never_reports_offline():
    snaps, _ = simulate_station(_params(downtime=0.5, feed_broken=True), days=20, seed=6)
    assert (snaps["reported"] != "offline").all()


def test_network_has_every_station_and_scenario_label():
    st = pd.DataFrame({"station_id": ["S0", "S1"], "lat": [18.5, 18.6], "lon": [73.8, 73.9], "sim_ports": [2, 4]})
    snaps, sess, params = simulate_network(st, "A_normal", days=3)
    assert set(snaps["station_id"]) == {"S0", "S1"}
    assert (snaps["scenario"] == "A_normal").all()
    assert (snaps["data_origin"] == "simulated").all()
    assert len(params) == 2


def test_longer_sessions_mean_longer_queues():
    p = _params(ports=1, arrivals_per_day=20, downtime=0.02)
    short, _ = simulate_station(p, days=20, seed=9, duration_scale=0.6)
    long_, _ = simulate_station(p, days=20, seed=9, duration_scale=1.6)
    assert long_["virtual_wait"].mean() > short["virtual_wait"].mean()


def test_feed_and_repair_assumptions_can_be_overridden():
    from src.simulator import simulate_network
    st = pd.DataFrame({"station_id": ["a", "b", "c"], "lat": [18.5, 18.51, 18.52], "lon": [73.8] * 3, "sim_ports": [2] * 3})
    _, _, p = simulate_network(st, "B_moderate", days=2, overrides={"feed_broken_p": 1.0, "detect_delay_h": 0.5, "mttr_h": 1.0})
    assert p.feed_broken.all() and (p.detect_delay_h == 0.5).all()
    _, _, d = simulate_network(st, "B_moderate", days=2)
    assert (d.detect_delay_h == 2.5).all()
