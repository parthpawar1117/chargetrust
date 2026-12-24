"""Does the result survive different simulator assumptions?  Run:  python -m src.sensitivity

Starting from scenario B, one assumption is changed at a time (same seed, so only that
assumption differs). The Pune-trained models are NOT retrained: they meet each changed
world cold, which is the harder test. 400 identical requests per setting on real road
distances; paired bootstrap 95% CI of ChargeTrust minus each baseline.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.config import EVAL_SEED, MODELS, PUNE_ROAD_CACHE, REPORTS
from src.evaluation import make_requests, paired_ci, run_request
from src.feature_engineering import build_world, station_history
from src.pipeline import load_stations
from src.recommendation_engine import Recommender
from src.road import RoadKm
from src.simulator import simulate_network

SWEEPS = {
    "downtime": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    "detect_delay_h": [0.5, 2.5, 6.0],
    "feed_broken_p": [0.0, 0.15, 0.4],
    "mttr_h": [1.0, 4.0, 12.0],
    "demand": [0.7, 1.0, 1.5],
    "duration_scale": [0.7, 1.0, 1.4],
}
LABELS = {"downtime": "share of time chargers are down", "detect_delay_h": "hours before the feed notices an outage",
          "feed_broken_p": "share of stations whose feed never reports outages", "mttr_h": "typical repair time (h)",
          "demand": "demand multiplier", "duration_scale": "charging-session length multiplier"}
STRATS = ["nearest_available", "queue_rule", "erlang_c", "chargetrust"]


def run_setting(stations, road, am, wm, req, key, value):
    snaps, sess, params = simulate_network(stations, "B_moderate", overrides={key: value})
    w = build_world(snaps, sess, params)
    rec = Recommender(w, station_history(w, sess), stations, am, wm, road=road)
    res = {s: [] for s in STRATS}
    for q in req.itertuples():
        for s, r in run_request(w, rec, q, STRATS).items():
            res[s].append(r["minutes"])
    row = {"assumption": key, "value": value, **{f"mean_{s}": round(float(np.mean(v)), 2) for s, v in res.items()}}
    for b in STRATS[:-1]:
        d, ci = paired_ci(res["chargetrust"], res[b])
        row[f"diff_vs_{b}"], row[f"ci_vs_{b}"] = d, ci
        row[f"sig_vs_{b}"] = bool(ci[1] < 0)
    return row


def main(n_requests: int = 400):
    stations = load_stations()
    road = RoadKm(stations, PUNE_ROAD_CACHE, fetch=None)
    am, wm = joblib.load(MODELS / "availability_model.pkl"), joblib.load(MODELS / "wait_time_model.pkl")
    req = make_requests(stations, n_requests, EVAL_SEED + 7)
    rows = []
    for key, vals in SWEEPS.items():
        for v in vals:
            rows.append(run_setting(stations, road, am, wm, req, key, v))
            print({k: rows[-1][k] for k in ("assumption", "value", "mean_chargetrust", "mean_queue_rule", "diff_vs_queue_rule", "ci_vs_queue_rule")})
    df = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    df.to_csv(REPORTS / "sensitivity.csv", index=False)
    lowest = int((df.mean_chargetrust <= df[[f"mean_{s}" for s in STRATS[:-1]]].min(axis=1)).sum())
    L = ["# Sensitivity of the result to simulator assumptions", "",
         f"Scenario B with one assumption changed at a time; models not retrained; {n_requests} requests per row on real "
         "Pune road distances. Mean minutes to charge start; Δ = ChargeTrust minus baseline with 95% paired bootstrap CI "
         "(negative = ChargeTrust faster).", "",
         "| Assumption | Value | ChargeTrust | Nearest available | Queue rule | Erlang-C | Δ vs queue rule | Δ vs nearest available |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        L.append(f"| {LABELS[r['assumption']]} | {r['value']} | {r['mean_chargetrust']} | {r['mean_nearest_available']} | "
                 f"{r['mean_queue_rule']} | {r['mean_erlang_c']} | {r['diff_vs_queue_rule']} {r['ci_vs_queue_rule']} | "
                 f"{r['diff_vs_nearest_available']} {r['ci_vs_nearest_available']} |")
    L += ["", f"ChargeTrust had the lowest mean in {lowest} of {len(df)} settings; significantly faster than nearest-available "
          f"in {int(df.sig_vs_nearest_available.sum())}, than Erlang-C in {int(df.sig_vs_erlang_c.sum())}, and than the "
          f"queue rule in {int(df.sig_vs_queue_rule.sum())}. Rows where it was slower are kept."]
    (REPORTS / "sensitivity.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(L[-1])


if __name__ == "__main__":
    main()
