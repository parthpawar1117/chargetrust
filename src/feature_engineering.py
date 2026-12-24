"""Turn a simulated world into model features, using only what a real app could know.

Observable at decision time t0: the operator feed (reported status and busy ports),
when the station last started a session (OCPP session logs), and station history.
NOT observable: the true up/down state and the true queue. Those are only targets.

Leakage guard: station history is computed from days [0, HIST_END_DAY) only, and
model examples are drawn from later days.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import SNAPSHOT_MIN, TRAIN_END_DAY, VAL_END_DAY, DAYS
from src.simulator import SESSION_MEAN

HIST_END_DAY = 10.5
WINDOWS = {"train": (HIST_END_DAY, TRAIN_END_DAY), "val": (TRAIN_END_DAY, VAL_END_DAY), "test": (VAL_END_DAY, DAYS)}
REPORTED_CODES = {"available": 0, "occupied": 1, "offline": 2}
FEATURES = ["rep_available", "rep_occupied", "rep_offline", "busy_share", "ports", "mins_since_start",
            "starts_last_2h", "offline_share_24h", "hour_sin", "hour_cos", "weekend", "horizon",
            "hist_offline_share", "hist_starts_per_day", "hist_wait_hour", "hist_load_hour"]


@dataclass
class World:
    """Dense arrays [station, snapshot] for fast lookups."""
    station_ids: list
    ports: np.ndarray
    up: np.ndarray
    vw: np.ndarray
    reported: np.ndarray
    reported_busy: np.ndarray
    last_start: np.ndarray
    starts: list           # sorted session start times per station
    scenario: str

    @property
    def n_snap(self):
        return self.up.shape[1]

    def idx(self, t):
        return np.clip((np.asarray(t) // SNAPSHOT_MIN).astype(int), 0, self.n_snap - 1)


def build_world(snaps: pd.DataFrame, sess: pd.DataFrame, params: pd.DataFrame) -> World:
    ids = list(params["station_id"])
    s = snaps.set_index(["station_id", "t"]).sort_index()
    shape = (len(ids), len(s) // len(ids))
    def arr(col, dtype=float):
        return np.stack([s.loc[i, col].to_numpy(dtype=dtype) for i in ids])
    rep = np.stack([s.loc[i, "reported"].map(REPORTED_CODES).to_numpy() for i in ids])
    starts = [np.sort(sess.loc[(sess.station_id == i) & sess.start.notna(), "start"].to_numpy()) for i in ids]
    w = World(ids, params["ports"].to_numpy(), arr("up", bool), arr("virtual_wait"), rep,
              arr("reported_busy"), arr("last_start"), starts, str(snaps["scenario"].iloc[0]))
    assert w.up.shape == shape
    return w


def station_history(world: World, sess: pd.DataFrame, end_day: float = HIST_END_DAY) -> dict:
    """Per-station statistics from days [0, end_day) only."""
    end_t = end_day * 1440
    n = int(end_t // SNAPSHOT_MIN)
    h = sess[(sess.arrival < end_t)]
    idx = {s: i for i, s in enumerate(world.station_ids)}
    S = len(world.station_ids)
    wait_hour = np.full((S, 24), np.nan)
    load_hour = np.zeros((S, 24))
    served = h[h.outcome.isin(["served", "aborted_charging"]) & h.start.notna()]
    for sid, g in served.groupby("station_id"):
        hrs = ((g.arrival % 1440) // 60).astype(int)
        m = g.groupby(hrs)["wait"].mean()
        wait_hour[idx[sid], m.index] = m.values
    for sid, g in h.groupby("station_id"):
        hrs = ((g.arrival % 1440) // 60).astype(int)
        load_hour[idx[sid]] = np.bincount(hrs, minlength=24) / end_day   # arrivals per day in that hour
    overall = np.nanmean(wait_hour, axis=1, keepdims=True)
    overall = np.where(np.isnan(overall), 0.0, overall)
    wait_hour = np.where(np.isnan(wait_hour), overall, wait_hour)
    durations = served.groupby("station_id")["duration"].mean().reindex(world.station_ids).fillna(SESSION_MEAN)
    return {
        "end_day": end_day,
        "offline_share": (world.reported[:, :n] == 2).mean(axis=1),
        "starts_per_day": np.array([np.searchsorted(s, end_t) for s in world.starts]) / end_day,
        "wait_hour": wait_hour,
        "load_hour": load_hour,
        "mean_duration": durations.to_numpy(),
    }


def make_features(world: World, hist: dict, st: np.ndarray, t0: np.ndarray, horizon: np.ndarray) -> pd.DataFrame:
    """Features for (station, decision time, travel minutes). Uses data at or before t0 only."""
    st, t0, horizon = np.asarray(st), np.asarray(t0, float), np.asarray(horizon, float)
    i0 = world.idx(t0)
    rep = world.reported[st, i0]
    t1 = t0 + horizon
    hour1 = ((t1 % 1440) // 60).astype(int)
    since = t0 - world.last_start[st, i0]
    since = np.where(np.isnan(since), 2880.0, np.minimum(since, 2880.0))
    starts_2h = np.array([np.searchsorted(world.starts[s], t) - np.searchsorted(world.starts[s], t - 120)
                          for s, t in zip(st, t0)])
    back = 24 * 60 // SNAPSHOT_MIN
    csum = np.cumsum(world.reported == 2, axis=1)
    lo = np.maximum(i0 - back, 0)
    off24 = (csum[st, i0] - np.where(i0 - back > 0, csum[st, lo], 0)) / np.maximum(i0 - lo, 1)
    ports = world.ports[st]
    return pd.DataFrame({
        "rep_available": (rep == 0).astype(int), "rep_occupied": (rep == 1).astype(int),
        "rep_offline": (rep == 2).astype(int),
        "busy_share": world.reported_busy[st, i0] / ports, "ports": ports,
        "mins_since_start": since, "starts_last_2h": starts_2h, "offline_share_24h": off24,
        "hour_sin": np.sin(2 * np.pi * hour1 / 24), "hour_cos": np.cos(2 * np.pi * hour1 / 24),
        "weekend": (((t1 // 1440) % 7) >= 5).astype(int), "horizon": horizon,
        "hist_offline_share": hist["offline_share"][st], "hist_starts_per_day": hist["starts_per_day"][st],
        "hist_wait_hour": hist["wait_hour"][st, hour1], "hist_load_hour": hist["load_hour"][st, hour1],
    })


def targets(world: World, st, t0, horizon):
    i1 = world.idx(np.asarray(t0, float) + np.asarray(horizon, float))
    return world.up[st, i1], world.vw[st, i1]


def sample_examples(world: World, hist: dict, window: str, n: int, seed: int) -> pd.DataFrame:
    """Random (station, t0, horizon) examples whose arrival time stays inside the window."""
    rng = np.random.default_rng(seed)
    a, b = WINDOWS[window]
    horizon = rng.uniform(3, 45, n)
    t0 = rng.uniform(a * 1440, b * 1440 - horizon)
    st = rng.integers(0, len(world.station_ids), n)
    X = make_features(world, hist, st, t0, horizon)
    up, vw = targets(world, st, t0, horizon)
    X["y_up"], X["y_wait"] = up.astype(int), vw
    X["station"], X["t0"], X["scenario"] = st, t0, world.scenario
    return X
