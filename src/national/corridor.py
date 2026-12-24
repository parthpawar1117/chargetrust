"""Highway corridor intelligence on real mapped stations (Category A).

Run:  python -m src.national.corridor        (fetches and caches route lines once)

Route geometry comes from the public OSRM demo router (OpenStreetMap road data) and is
cached in data/raw/routes/. A gap means no station is MAPPED in OSM near that stretch;
it is not proof that no charger exists there.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import requests
from sklearn.neighbors import BallTree

from src.config import DATA, REPORTS

EARTH_KM = 6371.0
ROUTES = DATA / "raw" / "routes"
OSRM = "https://router.project-osrm.org/route/v1/driving/{a};{b}?overview=full&geometries=geojson"
CORRIDORS = {  # name: (origin lon,lat, destination lon,lat), city centres
    "Pune → Mumbai": ((73.8567, 18.5204), (72.8777, 19.0760)),
    "Pune → Bengaluru": ((73.8567, 18.5204), (77.5946, 12.9716)),
    "Pune → Nashik": ((73.8567, 18.5204), (73.7898, 19.9975)),
    "Mumbai → Ahmedabad": ((72.8777, 19.0760), (72.5714, 23.0225)),
}


def _hav(lat1, lon1, lat2, lon2):
    la1, la2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def densify(coords, step_km: float = 1.0) -> pd.DataFrame:
    """coords: [(lon, lat), ...] -> points no more than step_km apart with cumulative km."""
    lon, lat = np.array([c[0] for c in coords]), np.array([c[1] for c in coords])
    out_lat, out_lon, out_km, total = [lat[0]], [lon[0]], [0.0], 0.0
    for i in range(1, len(lat)):
        d = float(_hav(lat[i - 1], lon[i - 1], lat[i], lon[i]))
        k = max(1, int(np.ceil(d / step_km)))
        for j in range(1, k + 1):
            f = j / k
            out_lat.append(lat[i - 1] + f * (lat[i] - lat[i - 1]))
            out_lon.append(lon[i - 1] + f * (lon[i] - lon[i - 1]))
            out_km.append(total + f * d)
        total += d
    return pd.DataFrame({"lat": out_lat, "lon": out_lon, "km": np.round(out_km, 3)})


def _tree(pts):
    return BallTree(np.radians(pts[["lat", "lon"]].to_numpy()), metric="haversine")


def corridor_stations(st: pd.DataFrame, pts: pd.DataFrame, buffer_km: float = 5.0) -> pd.DataFrame:
    d, i = _tree(pts).query(np.radians(st[["lat", "lon"]].to_numpy()), k=1)
    off = d[:, 0] * EARTH_KM
    out = st.assign(offset_km=off.round(2), along_km=pts.km.to_numpy()[i[:, 0]].round(1))
    return out[out.offset_km <= buffer_km].sort_values("along_km").reset_index(drop=True)


def gaps(along_km: np.ndarray, total_km: float) -> pd.DataFrame:
    edges = np.concatenate([[0.0], np.sort(along_km), [total_km]])
    return pd.DataFrame({"start_km": edges[:-1], "end_km": edges[1:], "length_km": np.round(np.diff(edges), 1)})


def backups_along(st: pd.DataFrame, pts: pd.DataFrame, buffer_km: float = 5.0) -> np.ndarray:
    if st.empty:
        return np.zeros(len(pts), int)
    t = _tree(st)
    return np.array([len(x) for x in t.query_radius(np.radians(pts[["lat", "lon"]].to_numpy()), r=buffer_km / EARTH_KM)])


def risky_stretches(st, pts, buffer_km=5.0, min_backups=1, min_len_km=20.0) -> pd.DataFrame:
    """Contiguous stretches where fewer than min_backups mapped stations are within buffer_km."""
    low = backups_along(st, pts, buffer_km) < min_backups
    rows, start = [], None
    for k, flag in enumerate(np.append(low, False)):
        if flag and start is None:
            start = k
        elif not flag and start is not None:
            a, b = float(pts.km.iloc[start]), float(pts.km.iloc[k - 1])
            if b - a >= min_len_km:
                rows.append({"start_km": round(a, 1), "end_km": round(b, 1), "length_km": round(b - a, 1)})
            start = None
    return pd.DataFrame(rows, columns=["start_km", "end_km", "length_km"])


def fetch_route(name: str) -> dict:
    ROUTES.mkdir(parents=True, exist_ok=True)
    f = ROUTES / (name.replace(" → ", "_to_").replace(" ", "_").lower() + ".json")
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    (a, b) = CORRIDORS[name]
    r = requests.get(OSRM.format(a=f"{a[0]},{a[1]}", b=f"{b[0]},{b[1]}"), timeout=60,
                     headers={"User-Agent": "chargetrust-student-prototype"})
    r.raise_for_status()
    route = r.json()["routes"][0]
    out = {"name": name, "source": "OSRM demo server (router.project-osrm.org), OpenStreetMap road data",
           "distance_km": round(route["distance"] / 1000, 1), "duration_min": round(route["duration"] / 60, 1),
           "coordinates": route["geometry"]["coordinates"]}
    f.write_text(json.dumps(out), encoding="utf-8")
    return out


def analyse(st: pd.DataFrame, route: dict, buffer_km: float = 5.0) -> dict:
    pts = densify(route["coordinates"], step_km=1.0)
    cs = corridor_stations(st, pts, buffer_km)
    g = gaps(cs.along_km.to_numpy(), float(pts.km.iloc[-1]))
    risky = risky_stretches(st, pts, buffer_km)
    return {"name": route["name"], "route_km": round(float(pts.km.iloc[-1]), 1), "stations_within_buffer": int(len(cs)),
            "buffer_km": buffer_km, "longest_gap_km": float(g.length_km.max()),
            "gaps_over_50km": int((g.length_km > 50).sum()),
            "risky_km": round(float(risky.length_km.sum()), 1) if len(risky) else 0.0,
            "risky_stretches": risky.to_dict("records"), "points": pts, "stations": cs, "gaps": g}


def main():
    st = pd.read_csv(DATA / "processed" / "india_stations.csv")
    rows = []
    for name in CORRIDORS:
        a = analyse(st, fetch_route(name))
        rows.append({k: v for k, v in a.items() if k not in ("points", "stations", "gaps")})
        print(rows[-1])
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "corridors.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
