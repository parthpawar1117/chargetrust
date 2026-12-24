import pandas as pd
import pytest

from src.national.gaps import nearest_neighbour_km, city_gaps


ST = pd.DataFrame({"station_id": list("abcde"), "state": ["S"] * 5, "city": ["X", "X", "X", "Y", "Y"],
                   "lat": [18.50, 18.501, 18.60, 19.0, 19.5], "lon": [73.8, 73.8, 73.8, 73.0, 73.0]})


def test_nearest_neighbour():
    nn = nearest_neighbour_km(ST)
    assert nn[0] == pytest.approx(0.11, abs=0.02) and nn[2] == pytest.approx(11.0, abs=0.3)


def test_city_gaps_flags_isolated_stations():
    g = city_gaps(ST, backup_km=5, min_stations=2).set_index("city")
    assert g.loc["X", "isolated_share"] == pytest.approx(1 / 3, abs=1e-3)
    assert g.loc["Y", "isolated_share"] == 1.0
    assert g.index[0] == "Y"                                    # worst coverage first
