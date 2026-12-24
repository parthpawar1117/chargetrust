# ChargeTrust

**Don't find the nearest charger. Find the charger you'll actually use.**

ChargeTrust recommends the EV charging station where a driver can start charging
soonest. For every station it predicts whether the charger will work when you arrive
and how long the queue will be, then ranks stations by expected minutes until
charging starts instead of by distance.

Built by team **Without You** (Parth Pawar, team leader; Anton Raj; Megh Vyas) for the Smart Mobility Innovation Challenge 2026
(EV Club, ITSS and IEEE Student Branch, Army Institute of Technology, Pune),
problem statement 1: smart EV charging slot recommendation.

![Recommend tab](assets/screenshots/01_recommend.png)

## Why

About 50–60% of India's 25,000+ public chargers were regularly functional in early
2024, 88% of EV owners in a June 2024 poll were anxious about finding a working
charger, and drivers juggle 17–20 operator apps ([Down To Earth, 1 Sep 2025](https://www.downtoearth.org.in/energy/to-truly-electrify-personal-mobility-india-must-make-charging-easy-reliable-and-accessible-for-all),
citing NITI Aayog). Operator apps show self-reported availability, which is often stale.

## What is real and what is simulated

| Category | What | Source |
| --- | --- | --- |
| Real infrastructure | 42 charging-station locations in Pune and Pimpri-Chinchwad (the trained pilot), plus every station mapped in India, queried state by state | OpenStreetMap (ODbL), fetched 2026-12-25 |
| Real road geometry | Four highway corridors (Pune→Mumbai, Pune→Bengaluru, Pune→Nashik, Mumbai→Ahmedabad) | OSRM demo router on OpenStreetMap roads, cached |
| Real operational data | None. No public real-time feed was used. | — |
| Simulated operations | Arrivals, sessions, queues, outages, repairs, operator-feed status | `src/simulator.py`, fixed seeds |

## How it works

```
expected minutes = drive + P(working) × predicted wait + (1 − P(working)) × fallback
```

1. **Simulator** — discrete-event model of every station: time-varying arrivals, FIFO
   ports, outages tuned to a downtime target, and an operator feed that reports outages
   late or never. Six scenarios (normal, moderate and high outages, peak congestion,
   correlated failures, demand spikes).
2. **Model A** — P(working on arrival): gradient boosting plus isotonic calibration on
   signals a real app can see (feed status, minutes since the last session started,
   station history).
3. **Model B** — wait if working: gradient boosting, used because it beat historical-mean,
   queue-rule and Erlang-C baselines on validation RMSE (it would fall back otherwise).
4. **Recommender** — ranks all stations, gives best / fastest / most reliable picks and
   a plain-language explanation against the nearest charger.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/TECHNICAL_DOCUMENTATION.md](docs/TECHNICAL_DOCUMENTATION.md).

## Results (held-out test week, simulated behaviour)

Pre-registered plan: [reports/eval_plan.md](reports/eval_plan.md). 1,000 identical
requests per scenario; a driver who hits a dead charger re-plans with the same strategy.

Mean minutes from decision to charge start (lower is better):

| Strategy | A normal | B moderate | C high outages | D peak |
| --- | --- | --- | --- | --- |
| Nearest station | 12.98 | 24.14 | 38.72 | 17.41 |
| Nearest reported available | 11.69 | 17.18 | 22.72 | 16.51 |
| Queue-length rule | 7.92 | 13.85 | 23.70 | 9.24 |
| Erlang-C | 9.92 | 14.99 | 18.93 | 12.17 |
| **ChargeTrust** | **7.82** | **12.75** | **14.12** | **8.89** |

Share of requests that reached a dead charger: ChargeTrust 10.8% / 22.2% / 28.5% / 10.1%
versus 11.8% / 26.1% / 41.1% / 10.8% for "nearest reported available".

- ChargeTrust is significantly faster (paired bootstrap 95% CI excludes 0) than nearest,
  nearest-available and Erlang-C in all four scenarios.
- Against the queue-length rule it is significantly faster only under high outages
  (−9.6 min, CI −12.3 to −7.0); in A, B and D the difference is within noise.
- Model A test ROC-AUC 0.902 (operator feed alone 0.726), Brier 0.110.
- Model B test RMSE 19.8 min vs 21.5 for the best baseline; on MAE it is slightly worse
  than the queue rule (6.83 vs 6.67) because most true waits are zero.

Full tables: [reports/model_comparison.md](reports/model_comparison.md).

### Beyond the route choice (also simulated, held-out week)

- **Failure cascade.** Knock out ChargeTrust's own pick (the feed is not told) and watch each
  re-route stop by stop (`src/cascade.py`).
- **Operator alerts for outages the feed hides.** Alert when P(working) drops below a
  threshold chosen on validation. Compared with a "no session for N minutes" rule, its
  precision and F1 are higher in all four scenarios (F1 0.49 / 0.62 / 0.73 / 0.44 against
  0.30 / 0.50 / 0.64 / 0.29). The idle rule catches more outages (higher recall) at the cost
  of many more false alarms. See [reports/operator_alerts.md](reports/operator_alerts.md).
- **Wait upper bound.** Quantile gradient boosting with a split-conformal adjustment. "At
  most X minutes in at least 90% of cases": held-out coverage is 94.7%, conservative because
  most waits are zero. See [reports/wait_bound.json](reports/wait_bound.json).
- **Map-data confidence.** Shown separately from P(working) and never blended with it: the
  first is real (OSM completeness), the second is simulated.

### India scale (real infrastructure only)

- **National overview and explorer:** filters by state, city, operator, connector and power.
- **Highway corridors:** mapped stations near the road, the longest mapped gap, and
  stretches of 20 km or more with no mapped station nearby.
- **Backup coverage:** the share of stations with no other mapped station within 5 km.

A gap means nothing is mapped there in OpenStreetMap; it is not proof that no charger
exists. Operational status is unknown for every real station. Details are in
[docs/NATIONAL_COVERAGE.md](docs/NATIONAL_COVERAGE.md) and
[docs/DATA_LIMITATIONS.md](docs/DATA_LIMITATIONS.md).

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py              # uses the trained models in models/
```

Rebuild everything:

```bash
python -m src.data_collector      # refetch OpenStreetMap (optional; results use the frozen CSV)
python -m src.train               # ~30 s
python -m src.evaluation          # ~5 min
python -m src.operator_alerts     # operator-alert evaluation
python -m src.wait_bound          # wait upper bound
python -m src.national.ingest_osm # India, one state at a time (slow; restartable)
python -m src.national.normalise  # national dataset + quality report
python -m src.national.corridor   # corridor summary
pytest -v
```

### Deploy on Streamlit Community Cloud

1. Sign in at share.streamlit.io with GitHub.
2. New app → repository `parthpawar1117/chargetrust`, branch `feat/prototype`, file `app.py`.
3. Deploy. No secrets are needed.

## Screenshots

| | |
| --- | --- |
| ![Replay](assets/screenshots/04_replay.png) | ![Model intelligence](assets/screenshots/03_model_intelligence.png) |

## Limitations

- Station behaviour is simulated; absolute minutes depend on documented assumptions.
- OpenStreetMap maps only part of Pune's network (42 stations), and 23 have no port count.
- Drive times are straight-line × 1.35 at fixed speeds, not routed.
- The demo default (Pimpri, day 27, 15:30) is a chosen illustrative case; use the
  benchmark for averages.

## Next

Real operator status through OCPI, driver check-ins, and route planning that stops only
at reliable chargers.

## Attribution

Map data © OpenStreetMap contributors, ODbL. Base map © CARTO. Code: MIT licence.
