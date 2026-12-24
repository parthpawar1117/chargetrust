"""Rank chargers by expected minutes until charging starts.

    expected = travel + P(working) * predicted_wait + (1 - P(working)) * fallback

fallback = the best next move from that station if it turns out to be dead
(drive to another station, wait there, plus a fixed penalty if that one is dead too).
Distances are real road km from a cached OSRM matrix when a RoadKm is given, otherwise
straight-line x ROAD_FACTOR. Speeds are documented assumptions that depend on peak hours.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ROAD_FACTOR, SPEED_KMH_OFFPEAK, SPEED_KMH_PEAK
from src.feature_engineering import make_features
from src.pipeline import wait_baselines
from src.simulator import PEAK_HOURS

SECOND_FALLBACK_MIN = 30.0
STRATEGIES = ["nearest", "nearest_available", "queue_rule", "erlang_c", "chargetrust"]
STRATEGY_LABELS = {"nearest": "Nearest station", "nearest_available": "Nearest reported available",
                   "queue_rule": "Queue-length rule", "erlang_c": "Erlang-C queue model",
                   "chargetrust": "ChargeTrust"}


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def travel_minutes(km, t_min, factor: float = ROAD_FACTOR):
    """factor converts straight-line km to road km; pass 1.0 for real road km."""
    hour = int((t_min % 1440) // 60)
    speed = SPEED_KMH_PEAK if hour in PEAK_HOURS else SPEED_KMH_OFFPEAK
    return np.asarray(km) * factor / speed * 60.0


def confidence(p):
    return "High" if p >= 0.85 else "Medium" if p >= 0.6 else "Low"


class Recommender:
    def __init__(self, world, hist, stations: pd.DataFrame, avail_model, wait_model, urgency: float = 1.0, road=None):
        self.world, self.hist, self.st = world, hist, stations.reset_index(drop=True)
        self.am, self.wm, self.urgency = avail_model, wait_model, urgency
        self.names = self.st.get("display_name", self.st["station_id"]).to_numpy()
        lat, lon = self.st.lat.to_numpy(), self.st.lon.to_numpy()
        self.road = road
        if road is not None:
            self.d_ij, self.f_ij = road.matrix, 1.0
        else:
            self.d_ij, self.f_ij = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :]), ROAD_FACTOR

    def distances(self, lat, lon):
        """(km, factor, label) from a point to every station."""
        if self.road is not None:
            km = self.road.from_point(lat, lon)
            if km is not None:
                return np.asarray(km, float), 1.0, self.road.source
        return haversine_km(lat, lon, self.st.lat.to_numpy(), self.st.lon.to_numpy()), ROAD_FACTOR, "straight line x 1.35"

    def score(self, lat, lon, t0, exclude=frozenset(), urgency: float | None = None) -> pd.DataFrame:
        urgency = self.urgency if urgency is None else urgency
        n = len(self.st)
        km, fac, dsrc = self.distances(lat, lon)
        travel = travel_minutes(km, t0, fac)
        idx = np.arange(n)
        X = make_features(self.world, self.hist, idx, np.full(n, t0), travel)
        base = wait_baselines(X)
        p = np.asarray(self.am.predict_proba(X), float)
        w = np.asarray(self.wm.predict(X, baselines=base), float)
        excluded = np.array([sid in exclude for sid in self.st.station_id])
        fallback = np.full(n, 60.0)
        for i in range(n):
            ok = (idx != i) & ~excluded
            if ok.any():
                t_ij = travel_minutes(self.d_ij[i, ok], t0 + travel[i], self.f_ij)
                fallback[i] = np.min(t_ij + w[ok] + (1 - p[ok]) * SECOND_FALLBACK_MIN)
        expected = travel + p * w + (1 - p) * fallback * urgency
        rep = np.array(["available", "occupied", "offline"])[self.world.reported[idx, self.world.idx(t0)]]
        df = pd.DataFrame({
            "station_id": self.st.station_id, "name": self.names, "lat": self.st.lat, "lon": self.st.lon,
            "km": km, "travel_min": travel, "p_up": p, "wait_pred": w, "fallback_min": fallback,
            "expected_min": expected, "reported": rep, "confidence": [confidence(v) for v in p],
            "wait_queue_rule": base["queue_rule"], "wait_erlang": base["erlang_c"], "distance_source": dsrc,
        })
        if getattr(self, "wb", None) is not None:          # optional 90% upper bound, display only
            df["wait_p90"] = np.asarray(self.wb.predict(X), float)
        return df[~excluded].sort_values("expected_min").reset_index(drop=True)

    @staticmethod
    def choose(strategy: str, s: pd.DataFrame) -> str:
        avail = s[s.reported != "offline"]
        pool = avail if len(avail) else s
        if strategy == "nearest":
            return s.loc[s.travel_min.idxmin(), "station_id"]
        if strategy == "nearest_available":
            return pool.loc[pool.travel_min.idxmin(), "station_id"]
        if strategy == "queue_rule":
            return pool.loc[(pool.travel_min + pool.wait_queue_rule).idxmin(), "station_id"]
        if strategy == "erlang_c":
            return pool.loc[(pool.travel_min + pool.wait_erlang).idxmin(), "station_id"]
        if strategy == "chargetrust":
            return s.loc[s.expected_min.idxmin(), "station_id"]
        raise ValueError(strategy)

    @staticmethod
    def categories(s: pd.DataFrame) -> dict:
        best = s.iloc[0].station_id
        rest = s[s.station_id != best]
        if rest.empty:
            return {"best_overall": best, "fastest_alternative": None, "most_reliable_alternative": None}
        fastest = rest.loc[(rest.travel_min + rest.wait_pred).idxmin(), "station_id"]
        rest2 = rest[rest.station_id != fastest]
        reliable = (rest2 if len(rest2) else rest).sort_values(["p_up", "expected_min"], ascending=[False, True]).iloc[0].station_id
        return {"best_overall": best, "fastest_alternative": fastest, "most_reliable_alternative": reliable}

    @staticmethod
    def explain(s: pd.DataFrame) -> str:
        b = s.iloc[0]
        n = s.loc[s.travel_min.idxmin()]
        tail = ("These are model estimates from simulated station behaviour, not a guarantee "
                "that the charger is free or working.")
        if b.station_id == n.station_id:
            return (f"{b['name']} is both the nearest and the best option: about {b.travel_min:.0f} min away, "
                    f"{b.p_up:.0%} estimated chance it is working on arrival, predicted wait {b.wait_pred:.0f} min. {tail}")
        why = []
        if n.p_up < b.p_up - 0.1:
            why.append(f"only a {n.p_up:.0%} estimated chance of working on arrival (vs {b.p_up:.0%})")
        if n.wait_pred > b.wait_pred + 2:
            why.append(f"a longer predicted wait ({n.wait_pred:.0f} vs {b.wait_pred:.0f} min)")
        reason = " and ".join(why) if why else "a higher combined risk of queueing and outage"
        return (f"Go to {b['name']} ({b.travel_min:.0f} min drive) rather than the nearest charger, "
                f"{n['name']} ({n.travel_min:.0f} min). {n['name']} has {reason}, so its expected time to start "
                f"charging is {n.expected_min:.0f} min versus {b.expected_min:.0f} min for {b['name']}. {tail}")
