"""Failure cascade: "what if the recommended station also fails?"

Counterfactual on the simulated world: one station is forced down from t_from for `hours`.
The operator feed is left unchanged (it has not noticed yet: the worst realistic case).
Limitation: drivers displaced from the failed station are not added to other queues.
"""
from __future__ import annotations

from dataclasses import replace

from src.feature_engineering import World


def knock_out(world: World, station_id: str, t_from: float, hours: float = 4.0) -> World:
    i = world.station_ids.index(station_id)
    up = world.up.copy()
    up[i, world.idx(t_from): world.idx(t_from + hours * 60) + 1] = False
    return replace(world, up=up)
