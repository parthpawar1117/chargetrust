"""Infrastructure gap intelligence from mapped stations (Category A).

"Isolated" = no other mapped station within backup_km, so a driver has no nearby fallback
if it fails. Sparse mapping is not proof that chargers are absent.
Run:  python -m src.national.gaps
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from src.config import DATA, REPORTS

EARTH_KM = 6371.0


def nearest_neighbour_km(st: pd.DataFrame) -> np.ndarray:
    if len(st) < 2:
        return np.full(len(st), np.nan)
    xy = np.radians(st[["lat", "lon"]].to_numpy())
    d, _ = BallTree(xy, metric="haversine").query(xy, k=2)
    return d[:, 1] * EARTH_KM


def city_gaps(st: pd.DataFrame, backup_km: float = 5.0, min_stations: int = 5) -> pd.DataFrame:
    st = st.assign(nn_km=nearest_neighbour_km(st))       # neighbours searched nationally, not only in-city
    g = st[st.city.notna()].groupby(["state", "city"]).agg(
        stations=("station_id", "size"), median_nn_km=("nn_km", "median"),
        isolated=("nn_km", lambda s: int((s > backup_km).sum()))).reset_index()
    g = g[g.stations >= min_stations].copy()
    g["isolated_share"] = (g.isolated / g.stations).round(3)
    g["median_nn_km"] = g.median_nn_km.round(2)
    return g.sort_values(["isolated_share", "median_nn_km"], ascending=False).reset_index(drop=True)


def main():
    st = pd.read_csv(DATA / "processed" / "india_stations.csv")
    g = city_gaps(st)
    REPORTS.mkdir(exist_ok=True)
    g.to_csv(REPORTS / "city_gaps.csv", index=False)
    nn = nearest_neighbour_km(st)
    print(f"{len(g)} cities with >=5 stations; nationally {np.mean(nn > 5):.1%} of stations have no other within 5 km")


if __name__ == "__main__":
    main()
