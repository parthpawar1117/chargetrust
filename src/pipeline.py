"""Shared loaders: stations, simulated worlds and wait baselines."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src.config import DATA
from src.feature_engineering import build_world, station_history
from src.queueing_baseline import RHO_MAX, erlang_c_wait
from src.simulator import SESSION_MEAN, simulate_network


@lru_cache(maxsize=1)
def load_stations() -> pd.DataFrame:
    return pd.read_csv(DATA / "stations.csv")


@lru_cache(maxsize=8)
def load_scenario(scenario: str):
    """Deterministic: the same scenario always rebuilds the same world from its seed."""
    snaps, sess, params = simulate_network(load_stations(), scenario)
    world = build_world(snaps, sess, params)
    return world, sess, params, station_history(world, sess)


def wait_baselines(X: pd.DataFrame) -> dict:
    """Baseline wait predictions (minutes) from observable features only."""
    hist = X["hist_wait_hour"].to_numpy(float)
    queue_rule = X["rep_occupied"].to_numpy() * SESSION_MEAN / X["ports"].to_numpy()
    lam = X["hist_load_hour"].to_numpy(float) / 60.0           # arrivals per minute in that hour
    ec = np.array([erlang_c_wait(l, 1.0 / SESSION_MEAN, int(c), rho_max=RHO_MAX) for l, c in zip(lam, X["ports"])], dtype=object)
    applicable = np.array([v is not None for v in ec])
    erlang = np.where(applicable, [v if v is not None else 0.0 for v in ec], hist).astype(float)
    return {"hist_mean": hist, "queue_rule": queue_rule, "erlang_c": erlang, "erlang_c_applicable": applicable}
