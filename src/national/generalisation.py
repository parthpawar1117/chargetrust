"""Do the Pune-trained models transfer? Run:  python -m src.national.generalisation

Applies the unchanged models to simulated worlds built on OTHER cities' real OSM station
layouts and on different charger configurations. This measures robustness to geography and
configuration inside the simulator. It is not national real-world accuracy.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.config import DATA, MODELS, REPORTS
from src.evaluation import make_requests, run_request
from src.feature_engineering import sample_examples
from src.national.local_world import build_local
from src.pipeline import wait_baselines
from src.recommendation_engine import Recommender

CONFIGS = {
    "B_moderate": ("B_moderate", None, None),
    "C_high": ("C_high", None, None),
    "one_port_each": ("B_moderate", None, 1),
    "demand_x1.5": ("B_moderate", {"demand": 1.5}, None),
}
STRATS = ["nearest_available", "queue_rule", "chargetrust"]


def pick_cities(st: pd.DataFrame, k: int = 4, min_stations: int = 15, min_sep_km: float = 50.0,
                exclude=("Pune", "Pimpri-Chinchwad", "Pimpri")):
    """Largest mapped cities outside the Pune pilot, at least min_sep_km apart (distinct metros)."""
    from src.recommendation_engine import haversine_km
    c = st[st.city.notna() & ~st.city.isin(exclude)].groupby("city").agg(n=("station_id", "size"),
                                                                           lat=("lat", "median"), lon=("lon", "median"))
    c = c[c.n >= min_stations].sort_values("n", ascending=False)
    chosen = []
    for name, r in c.iterrows():
        if all(haversine_km(r.lat, r.lon, c.loc[o, "lat"], c.loc[o, "lon"]) >= min_sep_km for o in chosen):
            chosen.append(name)
        if len(chosen) == k:
            break
    return c.loc[chosen]


def main(n_requests: int = 300):
    st = pd.read_csv(DATA / "processed" / "india_stations.csv")
    am, wm = joblib.load(MODELS / "availability_model.pkl"), joblib.load(MODELS / "wait_time_model.pkl")
    feed = json.loads((MODELS / "model_metadata.json").read_text())["feed_rule_rates"]
    cities = pick_cities(st)
    rows = []
    for city, c in cities.iterrows():
        for cname, (scen, ov, ports) in CONFIGS.items():
            base = st.copy()
            if ports:
                base["num_connectors"] = ports
            loc = build_local(base, c.lat, c.lon, scenario=scen, n=60, radius_km=40, overrides=ov)
            ex = sample_examples(loc.world, loc.hist, "test", 5000, seed=11)
            p = am.predict_proba(ex)
            pf = ex["rep_offline"].astype(str).map(feed).astype(float).to_numpy()
            up = ex[ex.y_up == 1]
            b = wait_baselines(up)
            rm = lambda pred: float(np.sqrt(np.mean((np.asarray(pred) - up.y_wait.to_numpy()) ** 2)))
            rec = Recommender(loc.world, loc.hist, loc.stations, am, wm)
            req = make_requests(loc.stations, n_requests, seed=99)
            res = {s: [] for s in STRATS}
            for q in req.itertuples():
                for s, r in run_request(loc.world, rec, q, STRATS).items():
                    res[s].append(r["minutes"])
            rows.append({"city": city, "stations_used": len(loc.stations), "config": cname,
                         "auc_model": round(roc_auc_score(ex.y_up, p), 4), "auc_feed_rule": round(roc_auc_score(ex.y_up, pf), 4),
                         "brier_model": round(brier_score_loss(ex.y_up, p), 4),
                         "wait_rmse_model": round(rm(wm._gbm(up)), 2), "wait_rmse_queue_rule": round(rm(b["queue_rule"]), 2),
                         **{f"mean_min_{s}": round(float(np.mean(v)), 2) for s, v in res.items()}})
            print(rows[-1])
    df = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    df.to_csv(REPORTS / "generalisation.csv", index=False)
    L = ["# Generalisation of the Pune-trained models", "",
         "Unchanged models applied to simulated behaviour on other cities' real OpenStreetMap station layouts "
         f"(60 nearest stations to each city centre) and on changed configurations. {n_requests} requests per row.",
         "This is robustness inside the simulator, not real-world national accuracy.", "",
         "| City | Config | AUC model | AUC feed rule | Brier | Wait RMSE model | Wait RMSE queue rule | Mean min nearest-available | Mean min queue rule | Mean min ChargeTrust |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        L.append(f"| {r['city']} | {r['config']} | {r['auc_model']} | {r['auc_feed_rule']} | {r['brier_model']} | "
                 f"{r['wait_rmse_model']} | {r['wait_rmse_queue_rule']} | {r['mean_min_nearest_available']} | "
                 f"{r['mean_min_queue_rule']} | {r['mean_min_chargetrust']} |")
    wins = int((df.mean_min_chargetrust <= df[["mean_min_nearest_available", "mean_min_queue_rule"]].min(axis=1)).sum())
    L += ["", f"ChargeTrust had the lowest mean minutes in {wins} of {len(df)} city-configuration rows."]
    (REPORTS / "generalisation.md").write_text("\n".join(L), encoding="utf-8")
    print(L[-1])


if __name__ == "__main__":
    main()
