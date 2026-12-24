"""End-to-end benchmark on the held-out test window. Run:  python -m src.evaluation

Every strategy gets the identical 1,000 requests in the identical simulated world.
A driver who reaches a dead charger re-plans from there with the same strategy
(max 3 attempts; then the request is capped at 180 minutes).
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd

from src.config import EVAL_REQUESTS, EVAL_SCENARIOS, EVAL_SEED, MODELS, REPORTS, VAL_END_DAY, DAYS
from src.pipeline import load_scenario, load_stations
from src.recommendation_engine import STRATEGIES, STRATEGY_LABELS, Recommender, travel_minutes, haversine_km

MAX_ATTEMPTS, CAP_MIN = 3, 180.0


def make_requests(stations: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = stations.iloc[rng.integers(0, len(stations), n)]
    dist = rng.uniform(0.5, 4.0, n)
    ang = rng.uniform(0, 2 * np.pi, n)
    lat = base.lat.to_numpy() + dist / 111.0 * np.cos(ang)
    lon = base.lon.to_numpy() + dist / (111.0 * np.cos(np.radians(base.lat.to_numpy()))) * np.sin(ang)
    t0 = rng.uniform(VAL_END_DAY * 1440, DAYS * 1440 - 240, n)
    return pd.DataFrame({"request": np.arange(n), "lat": lat, "lon": lon, "t0": t0})


def run_request(world, rec: Recommender, q, strategies, first_scores=None) -> dict:
    ids = list(rec.st.station_id)
    first = first_scores if first_scores is not None else rec.score(q.lat, q.lon, q.t0)
    out = {}
    for strat in strategies:
        lat, lon, t, excl, attempts, failed = q.lat, q.lon, q.t0, set(), 0, False
        minutes, first_choice, predicted, path = CAP_MIN, None, np.nan, []
        for attempt in range(MAX_ATTEMPTS):
            s = first if attempt == 0 else rec.score(lat, lon, t, exclude=frozenset(excl))
            if s.empty:
                break
            sid = rec.choose(strat, s)
            row = s.set_index("station_id").loc[sid]
            if attempt == 0:
                first_choice, predicted = sid, float(row.expected_min)
            attempts += 1
            i = ids.index(sid)
            t1 = t + float(row.travel_min)
            i1 = world.idx(t1)
            path.append({"station_id": sid, "arrive_min": round(t1 - q.t0, 1), "working": bool(world.up[i, i1]),
                         "wait_min": round(float(world.vw[i, i1]), 1) if world.up[i, i1] else None})
            if world.up[i, i1]:
                minutes = t1 + float(world.vw[i, i1]) - q.t0
                break
            failed = True
            excl.add(sid)
            lat, lon, t = float(rec.st.lat[i]), float(rec.st.lon[i]), t1
        out[strat] = {"minutes": min(minutes, CAP_MIN), "attempts": attempts, "failed_any": failed,
                      "first_choice": first_choice, "predicted": predicted,
                      "path": path}
    return out


def oracle_minutes(world, rec: Recommender, q) -> float:
    """Best single trip with perfect knowledge of the future state."""
    km, fac, _ = rec.distances(q.lat, q.lon)
    travel = travel_minutes(km, q.t0, fac)
    i1 = world.idx(q.t0 + travel)
    n = np.arange(len(travel))
    up = world.up[n, i1]
    if not up.any():
        return CAP_MIN
    return float(np.min((travel + world.vw[n, i1])[up]))


def summarise(rows: pd.DataFrame) -> dict:
    out = {}
    for sc, g in rows.groupby("scenario"):
        out[sc] = {}
        for strat, h in g.groupby("strategy"):
            m = {"mean_minutes": round(float(h.minutes.mean()), 2), "median_minutes": round(float(h.minutes.median()), 2),
                 "p90_minutes": round(float(h.minutes.quantile(0.9)), 2),
                 "failed_arrival_rate": round(float(h.failed_any.mean()), 4),
                 "reliability": round(1 - float(h.failed_any.mean()), 4),
                 "mean_attempts": round(float(h.attempts.mean()), 3),
                 "mean_regret": round(float((h.minutes - h.oracle).mean()), 2), "n": int(len(h))}
            if h.predicted.notna().any():
                m["prediction_mae"] = round(float((h.predicted - h.minutes).abs().mean()), 2)
            out[sc][strat] = m
    return out


def paired_ci(a, b, seed=0, n_boot=2000):
    """Mean of (a - b) with a 95 % bootstrap interval; negative = a is faster."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    boots = [rng.choice(d, len(d)).mean() for _ in range(n_boot)]
    return round(float(d.mean()), 2), [round(float(v), 2) for v in np.percentile(boots, [2.5, 97.5])]


def main(n_requests: int = EVAL_REQUESTS):
    stations = load_stations()
    am, wm = joblib.load(MODELS / "availability_model.pkl"), joblib.load(MODELS / "wait_time_model.pkl")
    req = make_requests(stations, n_requests, EVAL_SEED)
    from src.config import PUNE_ROAD_CACHE
    from src.road import RoadKm
    road = RoadKm(stations, PUNE_ROAD_CACHE, fetch=None)     # cached real road km; run `python -m src.road` first
    rows = []
    for sc in EVAL_SCENARIOS:
        t = time.time()
        world, _, _, hist = load_scenario(sc)
        rec = Recommender(world, hist, stations, am, wm, road=road)
        for q in req.itertuples():
            res = run_request(world, rec, q, STRATEGIES)
            orc = oracle_minutes(world, rec, q)
            for strat, r in res.items():
                rows.append({"scenario": sc, "strategy": strat, "request": q.request, "oracle": orc,
                             "predicted": r["predicted"] if strat == "chargetrust" else np.nan,
                             **{k: v for k, v in r.items() if k != "predicted"}})
        print(f"{sc}: {time.time() - t:.0f}s")
    df = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    df.to_csv(REPORTS / "evaluation_results.csv", index=False)
    summary = summarise(df)
    comparisons = {}
    for sc, g in df.groupby("scenario"):
        piv = g.pivot(index="request", columns="strategy", values="minutes")
        comparisons[sc] = {b: dict(zip(["mean_diff_minutes", "ci95"], paired_ci(piv["chargetrust"], piv[b])))
                           for b in STRATEGIES if b != "chargetrust"}
    out = {"requests_per_scenario": n_requests, "seed": EVAL_SEED, "scenarios": EVAL_SCENARIOS,
           "data_origin": "simulated behaviour on real OpenStreetMap station locations",
           "summary": summary, "chargetrust_minus_baseline": comparisons}
    (REPORTS / "evaluation_summary.json").write_text(json.dumps(out, indent=2))
    write_markdown(out)
    print(json.dumps({sc: {s: (v["mean_minutes"], v["failed_arrival_rate"]) for s, v in d.items()}
                      for sc, d in summary.items()}, indent=1))


def write_markdown(out: dict):
    metrics = json.loads((REPORTS / "model_metrics.json").read_text())
    L = ["# Model and strategy comparison", "",
         "All numbers come from `python -m src.train` and `python -m src.evaluation` on the held-out test",
         "window (days 25.5-30). Station locations are real (OpenStreetMap); station behaviour is simulated.", "",
         f"## End-to-end benchmark ({out['requests_per_scenario']} identical requests per scenario)", ""]
    for sc, d in out["summary"].items():
        L += [f"### {sc}", "", "| Strategy | Mean min to charge | Median | P90 | Failed arrivals | Regret vs oracle |",
              "| --- | --- | --- | --- | --- | --- |"]
        for s in STRATEGIES:
            v = d[s]
            L.append(f"| {STRATEGY_LABELS[s]} | {v['mean_minutes']} | {v['median_minutes']} | {v['p90_minutes']} | "
                     f"{v['failed_arrival_rate']:.1%} | {v['mean_regret']} |")
        c = out["chargetrust_minus_baseline"][sc]
        L += ["", "ChargeTrust minus baseline, mean minutes (95% bootstrap CI): " +
              "; ".join(f"{STRATEGY_LABELS[b]} {v['mean_diff_minutes']} {v['ci95']}" for b, v in c.items()),
              f"ChargeTrust prediction MAE (predicted vs actual minutes): {d['chargetrust'].get('prediction_mae')}", ""]
    L += ["## Model A: P(working on arrival), test set", "", "| Model | ROC-AUC | Brier | F1 | Precision | Recall |",
          "| --- | --- | --- | --- | --- | --- |"]
    for k, v in metrics["availability_test"].items():
        L.append(f"| {k} | {v['roc_auc']} | {v['brier']} | {v['f1']} | {v['precision']} | {v['recall']} |")
    L += ["", "## Model B: wait minutes when the station is working, test set", "",
          "| Model | MAE | RMSE | Median AE |", "| --- | --- | --- | --- |"]
    for k, v in metrics["wait_test_station_up"].items():
        L.append(f"| {k} | {v['mae']} | {v['rmse']} | {v['median_ae']} |")
    L += ["", f"Wait model in production: `{metrics['wait_model_chosen']}` (chosen on validation RMSE). "
          f"Erlang-C applicable (utilisation < 0.9) for {metrics['erlang_c_applicable_share_test']:.1%} of test cases.", ""]
    (REPORTS / "model_comparison.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
