# ChargeTrust — pre-registered evaluation plan

Committed before any model was trained or any evaluation was run. Changes after the
first run must be logged at the bottom of this file with a reason.

## Question

Does ranking chargers by *expected minutes until charging starts* (ChargeTrust) get
drivers charging sooner, and send them to dead chargers less often, than simpler
strategies?

## Data

- Station locations: real, from OpenStreetMap (Overpass API), Pune and
  Pimpri-Chinchwad bounding box. Fetched once and frozen in `data/stations.csv`.
- Station behaviour: simulated (discrete-event simulator in `src/simulator.py`).
  Arrivals, sessions, outages, repairs and operator-reported status are synthetic.
- 30 simulated days per scenario, fixed seeds (listed in `src/config.py`).

## Splits (chronological, per scenario)

- Train: first 70% of the horizon (days 0–21).
- Validation: next 15% (days 21–25.5). Used for calibration and model selection.
- Test: final 15% (days 25.5–30). Touched once, for the numbers reported.
- Station-level history features are computed from the training window only.

## Test requests

- 1,000 driver requests per evaluated scenario, sampled with a fixed seed inside the
  test window. Origin = a random point 0.5–4 km from a random station.
- Every strategy faces the identical list of requests and the identical simulated world.

## Strategies

1. Nearest station.
2. Nearest station that the operator feed reports as available.
3. Queue-length rule: reported-available stations, ranked by travel + reported-busy-ports wait estimate.
4. Erlang-C: reported-available stations, ranked by travel + Erlang-C expected wait
   (only where utilisation < 1; otherwise historical mean wait).
5. ChargeTrust: all candidate stations, ranked by travel + P(working) × predicted wait
   + (1 − P(working)) × expected fallback cost.

If a driver reaches a dead charger, they re-plan from that charger using the same
strategy (max 3 attempts; after that the request is capped at 180 minutes).

## Metrics

- Mean and median minutes from decision to charge start (primary: mean).
- Failed-arrival rate: share of requests with at least one arrival at a dead charger.
- Regret: minutes above an oracle that knows the true future state.
- ChargeTrust prediction error: MAE between predicted and actual minutes to start.
- Model metrics on test: availability ROC-AUC, Brier score, F1; wait MAE, RMSE,
  median absolute error, each against its baselines.

## Scenarios evaluated

A normal outages (~20% station downtime), B moderate (~35%), C high (~50%),
D peak-hour congestion. E (correlated failures) and F (demand spikes) are shown in
the app only.

## Reporting rule

All numbers come from `python -m src.evaluation`. If ChargeTrust loses to a baseline
in any scenario, that result is reported as is.

## Change log

- 2026-12-25, before the end-to-end evaluation: the wait model is selected by
  validation RMSE instead of MAE. Reason: the ranker needs expected (mean) minutes;
  83% of true waits are zero, so MAE favours a near-zero median predictor that
  under-estimates queues. MAE is still reported for every model.
- 2026-12-25: Erlang-C is applied only where utilisation < 0.9. Above that the
  steady-state formula produced waits of 10^14 minutes; those cases use the
  historical mean wait instead.
- 2026-12-25, decided before re-running: drive distances switch from straight-line x 1.35
  to real road distances from the OSRM router on OpenStreetMap roads (station-to-station
  matrix and every request origin, cached in `data/raw/routes/`). Speeds stay the same
  documented assumptions (24 km/h off-peak, 15 km/h peak). The road-distance run becomes the
  headline whatever it shows; the straight-line run stays published as v1
  (`reports/v1_straight_line/`).
