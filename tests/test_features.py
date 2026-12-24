import numpy as np
import pandas as pd
import pytest

from src.simulator import simulate_network
from src.feature_engineering import (FEATURES, build_world, make_features, sample_examples,
                                     station_history, HIST_END_DAY)

STATIONS = pd.DataFrame({"station_id": [f"S{i}" for i in range(4)], "lat": [18.5, 18.52, 18.55, 18.6],
                         "lon": [73.8, 73.82, 73.85, 73.9], "sim_ports": [2, 1, 3, 2]})


@pytest.fixture(scope="module")
def world():
    snaps, sess, params = simulate_network(STATIONS, "B_moderate", days=30)
    return build_world(snaps, sess, params), sess


def test_history_ignores_the_future(world):
    w, sess = world
    h1 = station_history(w, sess)
    future = sess.arrival >= HIST_END_DAY * 1440
    tampered = sess.copy()
    tampered.loc[future, "wait"] = 999.0
    rep_backup = w.reported.copy()
    w.reported[:, int(HIST_END_DAY * 144):] = 2         # every later snapshot "offline"
    h2 = station_history(w, tampered)
    w.reported[:] = rep_backup
    for k in ("offline_share", "starts_per_day", "wait_hour", "load_hour"):
        np.testing.assert_allclose(h1[k], h2[k])


def test_features_use_only_data_up_to_t0(world):
    w, sess = world
    h = station_history(w, sess)
    st, t0, hz = np.array([0, 1, 2]), np.full(3, 15 * 1440.0 + 3), np.array([20.0, 30.0, 10.0])
    f1 = make_features(w, h, st, t0, hz)
    backup = (w.reported.copy(), w.reported_busy.copy(), w.last_start.copy(), [s.copy() for s in w.starts])
    cut = int(t0.min() // 10) + 1
    w.reported[:, cut:] = 2; w.reported_busy[:, cut:] = 0; w.last_start[:, cut:] = 0
    w.starts = [np.append(s, [t0.max() + 5]) for s in w.starts]
    f2 = make_features(w, h, st, t0, hz)
    w.reported, w.reported_busy, w.last_start, w.starts = backup
    pd.testing.assert_frame_equal(f1, f2)


def test_examples_stay_in_window_and_have_valid_targets(world):
    w, sess = world
    h = station_history(w, sess)
    ex = sample_examples(w, h, "test", 500, seed=1)
    assert ex.t0.min() >= 25.5 * 1440 and (ex.t0 + ex.horizon).max() <= 30 * 1440
    assert set(FEATURES) <= set(ex.columns)
    assert ex[FEATURES].notna().all().all()
    assert ex.y_up.isin([0, 1]).all()
    assert ex.loc[ex.y_up == 1, "y_wait"].notna().all() and ex.loc[ex.y_up == 0, "y_wait"].isna().all()
