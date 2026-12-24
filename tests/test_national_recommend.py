import numpy as np
import pandas as pd

from src.national.local_world import build_local, sim_frame


ST = pd.DataFrame({"station_id": [f"IN-{i:06d}" for i in range(1, 8)],
                   "name": ["A", None, "C", "D", None, "F", "G"],
                   "operator": ["Tata Power", "Statiq", None, None, "Ather", None, None],
                   "lat": [28.60, 28.61, 28.62, 28.63, 28.64, 19.07, 12.97],
                   "lon": [77.20, 77.21, 77.22, 77.23, 77.24, 72.87, 77.59],
                   "num_connectors": [4, np.nan, 2, 40, 1, 2, 2],
                   "connectors": ["CCS2", "", "Type 2 AC", "", "", "CCS2", ""]})


def test_sim_frame_labels_and_ports():
    f = sim_frame(ST)
    assert f.sim_ports.tolist() == [4, 2, 2, 10, 1, 2, 2]          # missing -> 2 (assumed), capped at 10
    assert f.ports_assumed.tolist() == [False, True, False, False, False, False, False]
    assert f.display_name.iloc[1] == "Statiq charger IN-000002" and f.display_name.iloc[0] == "A"


def test_build_local_uses_only_nearby_real_stations():
    loc = build_local(ST, 28.60, 77.20, scenario="B_moderate", n=10, radius_km=50)
    assert set(loc.stations.station_id) == {f"IN-{i:06d}" for i in range(1, 6)}   # Mumbai/Bengaluru excluded
    assert loc.world.up.shape[0] == 5
    assert loc.data_category == "C: simulated operations on A: real locations"


def test_build_local_reports_too_few_stations():
    loc = build_local(ST, 19.07, 72.87, n=10, radius_km=20)
    assert loc is None or len(loc.stations) >= 2
