import numpy as np
import pandas as pd
import pytest

from src.national.corridor import densify, corridor_stations, gaps, risky_stretches

# straight north-south line ~111 km long (1 degree latitude)
LINE = [(73.0, 18.0), (73.0, 19.0)]


def test_densify_spacing_and_length():
    pts = densify(LINE, step_km=1.0)
    assert pts.km.iloc[-1] == pytest.approx(111.2, abs=0.5)
    assert np.diff(pts.km).max() <= 1.01


def test_corridor_stations_buffer_and_order():
    st = pd.DataFrame({"station_id": ["a", "b", "c"], "lat": [18.5, 18.1, 18.5], "lon": [73.01, 73.0, 73.3]})
    c = corridor_stations(st, densify(LINE), buffer_km=5)
    assert c.station_id.tolist() == ["b", "a"]               # c is ~32 km off the route
    assert c.along_km.is_monotonic_increasing and (c.offset_km <= 5).all()


def test_gaps_include_start_and_end():
    g = gaps(np.array([10.0, 50.0]), total_km=111.0)
    assert g.length_km.tolist() == [10.0, 40.0, 61.0]
    assert g.iloc[g.length_km.idxmax()].start_km == 50.0


def test_risky_stretches_need_min_length():
    pts = densify(LINE, step_km=1.0)
    st = pd.DataFrame({"station_id": ["a", "b"], "lat": [18.05, 18.10], "lon": [73.0, 73.0]})
    r = risky_stretches(st, pts, buffer_km=5, min_backups=1, min_len_km=20)
    assert len(r) == 1 and r.iloc[0].start_km > 10 and r.iloc[0].end_km == pytest.approx(pts.km.iloc[-1], abs=1)
