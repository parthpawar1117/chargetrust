"""Real road distances from the OSRM router on OpenStreetMap roads (Category A).

Station-to-station matrix and request origins are fetched once and cached in
data/raw/routes/, so the app and the benchmark run offline afterwards. Unknown points
return None and the caller falls back to straight-line x 1.35 (labelled).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

OSRM_TABLE = "https://router.project-osrm.org/table/v1/driving/{coords}"
UA = {"User-Agent": "chargetrust-student-prototype"}


def osrm_table(coords, sources, destinations):
    """coords [(lon, lat)], returns metres [len(sources) x len(destinations)] (None where unroutable)."""
    url = OSRM_TABLE.format(coords=";".join(f"{lo:.6f},{la:.6f}" for lo, la in coords))
    params = {"annotations": "distance", "sources": ";".join(map(str, sources)),
              "destinations": ";".join(map(str, destinations))}
    for attempt in range(4):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=60)
            r.raise_for_status()
            return r.json()["distances"]
        except Exception:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def _key(lat, lon):
    return f"{lat:.5f},{lon:.5f}"


class RoadKm:
    source = "road (OSRM)"

    def __init__(self, stations: pd.DataFrame, cache: Path, fetch=osrm_table, batch: int = 40):
        self.st = stations.reset_index(drop=True)
        self.cache, self.fetch, self.batch = Path(cache), fetch, batch
        self.ll = list(zip(self.st.lat.astype(float), self.st.lon.astype(float)))
        self.coords = [(lo, la) for la, lo in self.ll]
        data = json.loads(self.cache.read_text(encoding="utf-8")) if self.cache.exists() else {}
        if data.get("stations") == list(self.st.station_id):
            self.matrix = np.array(data["matrix"], float)
            self.origins = {k: np.array(v, float) for k, v in data.get("origins", {}).items()}
        else:
            if fetch is None:
                raise FileNotFoundError(f"no road cache for these stations at {self.cache}")
            n = len(self.coords)
            self.matrix = self._clean(self.fetch(self.coords, list(range(n)), list(range(n))), self.ll, self.ll)
            self.origins = {}
            self._save()

    def _clean(self, metres, src_ll, dst_ll):
        m = np.array([[np.nan if v is None else v / 1000.0 for v in row] for row in metres], float)
        if np.isnan(m).any():   # unroutable pairs: straight line x 1.35, never left empty
            from src.recommendation_engine import haversine_km
            s, d = np.array(src_ll), np.array(dst_ll)
            hv = haversine_km(s[:, None, 0], s[:, None, 1], d[None, :, 0], d[None, :, 1]) * 1.35
            m = np.where(np.isnan(m), hv, m)
        return np.round(m, 3)

    def _save(self):
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        self.cache.write_text(json.dumps({
            "source": "OSRM demo server (router.project-osrm.org), OpenStreetMap road network",
            "stations": list(self.st.station_id), "matrix": np.round(self.matrix, 3).tolist(),
            "origins": {k: np.round(v, 3).tolist() for k, v in self.origins.items()}}), encoding="utf-8")

    def prefetch(self, points):
        todo = [(la, lo) for la, lo in points if _key(la, lo) not in self.origins]
        todo = list(dict.fromkeys(todo))
        n = len(self.coords)
        for i in range(0, len(todo), self.batch):
            chunk = todo[i:i + self.batch]
            coords = self.coords + [(lo, la) for la, lo in chunk]
            res = self._clean(self.fetch(coords, list(range(n, n + len(chunk))), list(range(n))), chunk, self.ll)
            for (la, lo), row in zip(chunk, res):
                self.origins[_key(la, lo)] = row
            self._save()
            if self.fetch is osrm_table:
                time.sleep(1.0)    # polite use of the public demo server

    def from_point(self, lat, lon):
        k = _key(lat, lon)
        for j, (la, lo) in enumerate(self.ll):
            if _key(la, lo) == k:
                return self.matrix[j]
        if k in self.origins:
            return self.origins[k]
        if self.fetch is None:
            return None
        try:
            self.prefetch([(lat, lon)])
        except Exception:
            return None
        return self.origins.get(k)


def build_pune():
    """Fetch and cache road km for the Pune pilot: stations, benchmark origins, app start points."""
    from src.config import EVAL_REQUESTS, EVAL_SEED, PUNE_PLACES, PUNE_ROAD_CACHE
    from src.evaluation import make_requests
    from src.pipeline import load_stations
    st = load_stations()
    road = RoadKm(st, PUNE_ROAD_CACHE)
    req = make_requests(st, EVAL_REQUESTS, EVAL_SEED)
    road.prefetch(list(PUNE_PLACES.values()) + list(zip(req.lat, req.lon)))
    from src.recommendation_engine import haversine_km
    hv = haversine_km(st.lat.to_numpy()[:, None], st.lon.to_numpy()[:, None], st.lat.to_numpy()[None, :], st.lon.to_numpy()[None, :])
    off = ~np.eye(len(st), dtype=bool)
    ratio = road.matrix[off] / np.maximum(hv[off], 0.05)
    print(f"{len(road.origins)} origins cached; road/straight-line ratio median {np.median(ratio):.2f}, "
          f"p10 {np.percentile(ratio, 10):.2f}, p90 {np.percentile(ratio, 90):.2f}")


if __name__ == "__main__":
    build_pune()
