"""Simulated operations around any point in India, on real OSM station locations.

Used for national recommendations: there is no public real-time feed, so behaviour is
simulated (Category C) for the nearest real stations (Category A). The Pune-trained models
are applied unchanged; how well they transfer is measured in src/national/generalisation.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.feature_engineering import World, build_world, station_history
from src.national.normalise import nearby
from src.simulator import simulate_network

MAX_SIM_PORTS = 10


def sim_frame(st: pd.DataFrame) -> pd.DataFrame:
    f = st.copy().reset_index(drop=True)
    n = pd.to_numeric(f.get("num_connectors"), errors="coerce")
    f["ports_assumed"] = n.isna().to_numpy()
    f["sim_ports"] = n.fillna(2).clip(1, MAX_SIM_PORTS).astype(int)
    names = []
    for r in f.itertuples():
        if isinstance(r.name, str) and r.name.strip():
            names.append(r.name.strip())
        else:
            op = r.operator.strip().title() if isinstance(r.operator, str) and r.operator.strip() else "Unnamed"
            names.append(f"{op} charger {r.station_id}")
    f["display_name"] = names
    return f


@dataclass
class Local:
    stations: pd.DataFrame
    world: World
    hist: dict
    sessions: pd.DataFrame
    data_category: str = "C: simulated operations on A: real locations"


def build_local(st: pd.DataFrame, lat: float, lon: float, scenario: str = "B_moderate", n: int = 40,
                radius_km: float = 40.0, overrides: dict | None = None) -> Local | None:
    near = nearby(st, lat, lon, radius_km=radius_km, limit=n)
    if len(near) < 2:
        return None
    f = sim_frame(near)
    snaps, sess, params = simulate_network(f, scenario, overrides=overrides)
    w = build_world(snaps, sess, params)
    return Local(f, w, station_history(w, sess), sess)
