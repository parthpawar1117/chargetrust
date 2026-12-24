"""Discrete-event simulator of EV charging stations.

Everything this module produces is SIMULATED. Station locations come from
OpenStreetMap; arrivals, sessions, outages and operator-reported status do not.

Model, per station (all times in minutes):
- Arrivals: non-homogeneous Poisson process (thinning) with an hourly profile,
  weekend dip, optional peak-hour boost and demand-spike days.
- Sessions: log-normal duration, mean 45 min, sd 20 min, clipped to 10-150 min.
- Ports: FIFO queue, at most MAX_QUEUE waiting; later arrivals balk.
- Outages: alternating up/down periods, exponential durations, chosen so the
  long-run downtime equals the station's target. A failure ends every session
  and empties the queue. Scenario E adds correlated cluster outages.
- Operator feed: reports an outage only after a detection delay and keeps
  reporting "offline" briefly after repair. Some feeds never report outages.
- Snapshots every SNAPSHOT_MIN minutes record the true state, the reported
  state and the ground-truth wait a newly arriving driver would face.
"""
from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from src.config import DAYS, MAX_QUEUE, SCENARIOS, SNAPSHOT_MIN

# Relative arrival intensity by hour of day (normalised to mean 1 below).
_PROFILE = np.array([0.15, 0.1, 0.08, 0.08, 0.1, 0.2, 0.45, 0.8, 1.3, 1.6, 1.5, 1.3,
                     1.2, 1.15, 1.1, 1.2, 1.4, 1.7, 1.9, 1.8, 1.5, 1.1, 0.7, 0.35])
PROFILE = _PROFILE / _PROFILE.mean()
PEAK_HOURS = {8, 9, 10, 17, 18, 19, 20}
SESSION_MEAN, SESSION_SD = 45.0, 20.0


@dataclass
class StationParams:
    station_id: str
    ports: int
    arrivals_per_day: float
    downtime: float          # long-run share of time the station is down
    mttr_h: float            # mean time to repair, hours
    detect_delay_h: float    # mean delay before the feed reports an outage
    feed_broken: bool        # feed never reports outages


def _rate_per_min(t, p, peak_boost, spike_days):
    day, hour = int(t // 1440), int((t % 1440) // 60)
    r = p.arrivals_per_day / 1440.0 * PROFILE[hour]
    if day % 7 in (5, 6):
        r *= 0.85
    if hour in PEAK_HOURS:
        r *= peak_boost
    if day in spike_days:
        r *= 2.5
    return r


def _arrivals(p, horizon, rng, peak_boost, spike_days):
    lam_max = p.arrivals_per_day / 1440.0 * PROFILE.max() * max(peak_boost, 1.0) * (2.5 if spike_days else 1.0)
    t, out = 0.0, []
    while True:
        t += rng.exponential(1.0 / lam_max)
        if t >= horizon:
            return out
        if rng.random() < _rate_per_min(t, p, peak_boost, spike_days) / lam_max:
            out.append(t)


def _down_intervals(p, horizon, rng, forced):
    mttr = p.mttr_h * 60.0
    mtbf = mttr * (1.0 - p.downtime) / p.downtime
    t, up, iv = 0.0, rng.random() > p.downtime, []
    while t < horizon:
        d = rng.exponential(mtbf if up else mttr)
        if not up:
            iv.append([t, min(t + d, horizon)])
        t += d
        up = not up
    iv += [list(f) for f in forced]
    iv.sort()
    merged = []
    for a, b in iv:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def _offline_reports(p, downs, rng):
    if p.feed_broken:
        return []
    rep = []
    for a, b in downs:
        d = rng.exponential(p.detect_delay_h * 60.0)
        r = rng.exponential(30.0)
        if a + d < b:
            rep.append((a + d, b + r))
    return rep


def _service_times(n, rng, scale=1.0):
    s2 = np.log(1 + (SESSION_SD / SESSION_MEAN) ** 2)
    mu = np.log(SESSION_MEAN) - s2 / 2
    return np.clip(rng.lognormal(mu, np.sqrt(s2), n) * scale, 10, 150 * scale)


def _virtual_wait(t, ports, busy_ends, queue):
    free = sorted(busy_ends) + [t] * (ports - len(busy_ends))
    heapq.heapify(free)
    for _, _, dur in queue:
        f = heapq.heappop(free)
        heapq.heappush(free, f + dur)
    return max(0.0, free[0] - t)


def simulate_station(p: StationParams, days: float = DAYS, seed: int = 0, peak_boost: float = 1.0,
                     spike_days=frozenset(), forced_outages=(), snapshot_min: int = SNAPSHOT_MIN,
                     duration_scale: float = 1.0):
    """Return (snapshots, sessions) DataFrames for one station."""
    rng = np.random.default_rng(seed)
    horizon = days * 1440.0
    arr = _arrivals(p, horizon, rng, peak_boost, spike_days)
    durs = _service_times(len(arr), rng, duration_scale)
    downs = _down_intervals(p, horizon, rng, forced_outages)
    offline = _offline_reports(p, downs, rng)

    ev, k = [], 0  # (time, priority, seq, kind, payload)
    def push(t, pri, kind, payload=None):
        nonlocal k
        heapq.heappush(ev, (t, pri, k, kind, payload)); k += 1
    for a, b in downs:
        push(a, 0, "fail"); push(b, 1, "rep")
    for i, t in enumerate(arr):
        push(t, 3, "arr", i)
    for s in range(int(horizon // snapshot_min)):
        push(s * snapshot_min, 4, "snap")

    up = not (downs and downs[0][0] <= 0 < downs[0][1]) if downs else True
    busy, queue, last_start = {}, deque(), np.nan
    sess = {}
    snaps = []
    off_i = 0

    def start(sid, t, arrival, dur):
        nonlocal last_start
        busy[sid] = t + dur
        push(t + dur, 2, "dep", sid)
        last_start = t
        sess[sid].update(start=t, wait=t - arrival, outcome="served")

    while ev:
        t, _, _, kind, pl = heapq.heappop(ev)
        if kind == "fail":
            up = False
            for sid in busy:
                sess[sid]["outcome"] = "aborted_charging"
            for sid, _, _ in queue:
                sess[sid]["outcome"] = "aborted_queue"
            busy.clear(); queue.clear()
        elif kind == "rep":
            up = True
        elif kind == "arr":
            sid, dur = pl, float(durs[pl])
            sess[sid] = dict(sid=sid, arrival=t, start=np.nan, wait=np.nan, duration=dur, outcome=None)
            if not up:
                sess[sid]["outcome"] = "lost_down"
            elif len(busy) < p.ports:
                start(sid, t, t, dur)
            elif len(queue) < MAX_QUEUE:
                queue.append((sid, t, dur)); sess[sid]["outcome"] = "queued"
            else:
                sess[sid]["outcome"] = "balked"
        elif kind == "dep":
            if busy.get(pl) == t:
                del busy[pl]
                if queue and up:
                    sid, a, dur = queue.popleft()
                    start(sid, t, a, dur)
        else:  # snapshot
            while off_i < len(offline) and offline[off_i][1] <= t:
                off_i += 1
            rep_off = off_i < len(offline) and offline[off_i][0] <= t < offline[off_i][1]
            if rep_off:
                reported, rbusy = "offline", 0
            elif up:
                reported, rbusy = ("occupied" if len(busy) >= p.ports else "available"), len(busy)
            else:  # down, but the feed has not noticed yet: it shows the last good state
                reported, rbusy = "available", 0
            snaps.append((t, up, len(busy), len(queue),
                          _virtual_wait(t, p.ports, busy.values(), queue) if up else np.nan,
                          reported, rbusy, last_start))

    sdf = pd.DataFrame(snaps, columns=["t", "up", "busy", "qlen", "virtual_wait", "reported",
                                       "reported_busy", "last_start"])
    sdf["station_id"] = p.station_id
    ses = pd.DataFrame(list(sess.values()),
                       columns=["sid", "arrival", "start", "wait", "duration", "outcome"])
    ses["station_id"] = p.station_id
    return sdf, ses


def draw_params(stations: pd.DataFrame, cfg: dict, rng) -> list[StationParams]:
    out = []
    target = cfg["downtime"]
    conc = 6.0
    for row in stations.itertuples():
        pop = rng.lognormal(0.0, 0.5)
        u = float(np.clip(rng.beta(target * conc, (1 - target) * conc), 0.02, 0.9))
        out.append(StationParams(
            station_id=row.station_id, ports=int(row.sim_ports),
            arrivals_per_day=7.0 * int(row.sim_ports) * pop * cfg["demand"],
            downtime=u, mttr_h=float(rng.lognormal(np.log(cfg.get("mttr_h", 4.0)), 0.5)),
            detect_delay_h=cfg.get("detect_delay_h", 2.5), feed_broken=bool(rng.random() < cfg.get("feed_broken_p", 0.15))))
    return out


def simulate_network(stations: pd.DataFrame, scenario: str, days: float = DAYS, overrides: dict | None = None):
    """Simulate every station for one scenario. Returns (snapshots, sessions, params)."""
    cfg = dict(SCENARIOS[scenario]); cfg.update(overrides or {})
    rng = np.random.default_rng(cfg["seed"])
    params = draw_params(stations, cfg, rng)
    forced = {p.station_id: [] for p in params}
    if cfg["correlated"]:  # grid-failure events hitting the nearest 40 % of stations
        xy = stations[["lat", "lon"]].to_numpy()
        for _ in range(int(days // 7) + 1):
            c = xy[rng.integers(len(xy))]
            near = np.argsort(((xy - c) ** 2).sum(1))[: max(1, int(0.4 * len(xy)))]
            a = rng.uniform(0, days * 1440 - 600)
            b = a + rng.uniform(180, 480)
            for i in near:
                forced[stations.iloc[i]["station_id"]].append((a, b))
    spikes = frozenset(rng.choice(int(days), size=min(4, int(days)), replace=False).tolist()) if cfg["spikes"] else frozenset()
    snaps, sess = [], []
    for i, p in enumerate(params):
        s, se = simulate_station(p, days=days, seed=cfg["seed"] * 1000 + i, peak_boost=cfg["peak_boost"],
                                 spike_days=spikes, forced_outages=forced[p.station_id],
                                 duration_scale=cfg.get("duration_scale", 1.0))
        snaps.append(s); sess.append(se)
    snaps = pd.concat(snaps, ignore_index=True)
    sess = pd.concat(sess, ignore_index=True)
    for df in (snaps, sess):
        df["scenario"] = scenario
        df["data_origin"] = "simulated"
    return snaps, sess, pd.DataFrame([asdict(p) for p in params])
