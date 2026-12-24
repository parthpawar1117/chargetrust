"""Operator alerts: find chargers whose status feed hides an outage.

Run:  python -m src.operator_alerts

A "hidden outage" is a moment when the charger is down but the feed does not say offline.
ChargeTrust flags it when P(working) falls below a threshold. The baseline flags a charger
that has started no session for N minutes. Both thresholds are chosen on the validation
window and reported on the held-out test window. Simulated (Category C) throughout.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.config import EVAL_SCENARIOS, MODELS, REPORTS
from src.feature_engineering import WINDOWS, make_features, targets
from src.pipeline import load_scenario

IDLE_OPTIONS = [60, 120, 180, 240, 360]


def alert_metrics(df: pd.DataFrame, flag) -> dict:
    flag = np.asarray(flag, bool)
    scope = df["feed_offline"].to_numpy() == 0            # the feed already reports the rest
    hidden = scope & (df["y_up"].to_numpy() == 0)
    f = flag & scope
    tp = int((f & hidden).sum())
    prec = tp / f.sum() if f.sum() else 0.0
    rec = tp / hidden.sum() if hidden.sum() else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"hidden_outages": int(hidden.sum()), "flagged": int(f.sum()), "true_alerts": tp,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def choose_threshold(df: pd.DataFrame) -> float:
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    return float(max(grid, key=lambda t: alert_metrics(df, df["p_up"] < t)["f1"]))


def alert_frame(world, hist, am, window: str, n: int, seed: int, horizon: float = 3.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    a, b = WINDOWS[window]
    t0 = rng.uniform(a * 1440, b * 1440 - horizon, n)
    st = rng.integers(0, len(world.station_ids), n)
    h = np.full(n, horizon)
    X = make_features(world, hist, st, t0, h)
    up, _ = targets(world, st, t0, h)
    return pd.DataFrame({"p_up": am.predict_proba(X), "feed_offline": X["rep_offline"].astype(int).to_numpy(),
                         "y_up": up.astype(int), "mins_since_start": X["mins_since_start"].to_numpy(),
                         "station": st, "t0": t0})


def main(n: int = 20000):
    am = joblib.load(MODELS / "availability_model.pkl")
    res = {}
    for sc in EVAL_SCENARIOS:
        world, _, _, hist = load_scenario(sc)
        val = alert_frame(world, hist, am, "val", n, seed=31)
        test = alert_frame(world, hist, am, "test", n, seed=32)
        tau = choose_threshold(val)
        idle = max(IDLE_OPTIONS, key=lambda m: alert_metrics(val, val.mins_since_start >= m)["f1"])
        res[sc] = {"threshold_p_up": tau, "idle_minutes": idle,
                   "chargetrust": alert_metrics(test, test.p_up < tau),
                   "idle_rule": alert_metrics(test, test.mins_since_start >= idle),
                   "feed_only": alert_metrics(test, np.zeros(len(test), bool))}
        print(sc, res[sc])
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "operator_alerts.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    L = ["# Operator alerts: detecting outages the status feed hides", "",
         f"Simulated, held-out test window, {n:,} random (station, time) checks per scenario. Thresholds chosen on "
         "validation. Feed-only detects nothing here by definition: these are the outages it does not report.", "",
         "| Scenario | Hidden outages | ChargeTrust precision | recall | F1 | Idle rule (min) | precision | recall | F1 |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for sc, r in res.items():
        c, i = r["chargetrust"], r["idle_rule"]
        L.append(f"| {sc} | {c['hidden_outages']:,} | {c['precision']:.2f} | {c['recall']:.2f} | {c['f1']:.2f} | "
                 f"{r['idle_minutes']} | {i['precision']:.2f} | {i['recall']:.2f} | {i['f1']:.2f} |")
    (REPORTS / "operator_alerts.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
