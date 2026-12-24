"""Train and evaluate both models. Run:  python -m src.train

Train examples come from days 10.5-21, validation from 21-25.5 (calibration and
model choice), test from 25.5-30 (scored once). Pooled over all six scenarios.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (brier_score_loss, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.availability_predictor import AvailabilityModel
from src.config import MODELS, REPORTS, SCENARIOS
from src.feature_engineering import FEATURES, sample_examples
from src.pipeline import load_scenario, wait_baselines
from src.wait_time_predictor import WaitModel

N = {"train": 40000, "val": 10000, "test": 10000}


def build_sets():
    sets = {k: [] for k in N}
    for j, sc in enumerate(SCENARIOS):
        world, _, _, hist = load_scenario(sc)
        for k, n in N.items():
            sets[k].append(sample_examples(world, hist, k, n, seed=1000 * j + {"train": 1, "val": 2, "test": 3}[k]))
    return {k: pd.concat(v, ignore_index=True) for k, v in sets.items()}


def cls_metrics(y, p):
    yhat = (p >= 0.5).astype(int)
    return {"roc_auc": round(float(roc_auc_score(y, p)), 4), "brier": round(float(brier_score_loss(y, p)), 4),
            "f1": round(float(f1_score(y, yhat)), 4), "precision": round(float(precision_score(y, yhat, zero_division=0)), 4),
            "recall": round(float(recall_score(y, yhat)), 4),
            "confusion_matrix_[[tn,fp],[fn,tp]]": confusion_matrix(y, yhat).tolist()}


def reg_metrics(y, p):
    e = np.asarray(p) - np.asarray(y)
    return {"mae": round(float(np.mean(np.abs(e))), 3), "rmse": round(float(np.sqrt(np.mean(e ** 2))), 3),
            "median_ae": round(float(np.median(np.abs(e))), 3),
            "error_p10_p50_p90": [round(float(v), 2) for v in np.percentile(e, [10, 50, 90])]}


def calibration_bins(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b if b < 1 else p <= b)
        if m.sum():
            out.append({"bin": f"{a:.1f}-{b:.1f}", "mean_pred": round(float(p[m].mean()), 3),
                        "observed": round(float(y[m].mean()), 3), "n": int(m.sum())})
    return out


def main():
    S = build_sets()
    tr, va, te = S["train"], S["val"], S["test"]

    # ---- Model A: availability
    am = AvailabilityModel().fit(tr, tr.y_up, va, va.y_up)
    feed_rate = tr.groupby("rep_offline")["y_up"].mean()                     # P(up | feed says offline or not)
    feed_rule = te["rep_offline"].map(feed_rate).to_numpy()
    hist_rule = 1 - te["hist_offline_share"].to_numpy()
    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(tr[FEATURES], tr.y_up)
    p_test = am.predict_proba(te)
    avail = {"chargetrust_gbm_calibrated": cls_metrics(te.y_up, p_test),
             "baseline_feed_status": cls_metrics(te.y_up, feed_rule),
             "baseline_history_uptime": cls_metrics(te.y_up, hist_rule),
             "baseline_logistic_regression": cls_metrics(te.y_up, logit.predict_proba(te[FEATURES])[:, 1])}
    avail_by_scenario = {sc: cls_metrics(g.y_up, am.predict_proba(g)) for sc, g in te.groupby("scenario")}

    # ---- Model B: wait, on examples where the station is up
    tru, vau, teu = tr[tr.y_up == 1], va[va.y_up == 1], te[te.y_up == 1]
    bv = {k: v for k, v in wait_baselines(vau).items() if k != "erlang_c_applicable"}
    wm = WaitModel().fit(tru, tru.y_wait, vau, vau.y_wait, baselines_val=bv)
    bt = wait_baselines(teu)
    wait = {"chargetrust_gbm": reg_metrics(teu.y_wait, wm._gbm(teu)),
            "baseline_hist_mean": reg_metrics(teu.y_wait, bt["hist_mean"]),
            "baseline_queue_rule": reg_metrics(teu.y_wait, bt["queue_rule"]),
            "baseline_erlang_c": reg_metrics(teu.y_wait, bt["erlang_c"])}
    ec_share = float(bt["erlang_c_applicable"].mean())

    MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    joblib.dump(am, MODELS / "availability_model.pkl")
    joblib.dump(wm, MODELS / "wait_time_model.pkl")
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_origin": "simulated behaviour on 42 real OpenStreetMap station locations",
        "features": FEATURES, "examples": {k: len(v) for k, v in S.items()},
        "windows_days": {"history": [0, 10.5], "train": [10.5, 21], "val": [21, 25.5], "test": [25.5, 30]},
        "scenarios": list(SCENARIOS), "wait_model_chosen": wm.chosen,
        "wait_val_mae": {k: round(v, 3) for k, v in wm.val_mae.items()},
        "wait_val_rmse": {k: round(v, 3) for k, v in wm.val_rmse.items()},
        "wait_selection_metric": "validation RMSE",
        "feed_rule_rates": {str(k): round(float(v), 4) for k, v in feed_rate.items()},
    }
    (MODELS / "model_metadata.json").write_text(json.dumps(meta, indent=2))
    metrics = {"availability_test": avail, "availability_test_by_scenario": avail_by_scenario,
               "calibration_test": calibration_bins(te.y_up.to_numpy(), p_test),
               "wait_test_station_up": wait, "erlang_c_applicable_share_test": round(ec_share, 4),
               "wait_model_chosen": wm.chosen, "test_examples": len(te), "test_examples_up": len(teu)}
    (REPORTS / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"availability": {k: {m: v[m] for m in ("roc_auc", "brier", "f1")} for k, v in avail.items()},
                      "wait": {k: (v["mae"], v["rmse"]) for k, v in wait.items()}, "chosen": wm.chosen,
                      "val_rmse": meta["wait_val_rmse"], "erlang_applicable": ec_share}, indent=1))


if __name__ == "__main__":
    main()
