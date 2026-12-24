# Technical documentation

## 1. Data

- **Real:** 42 `amenity=charging_station` elements from OpenStreetMap inside
  18.40–18.75 N, 73.70–74.05 E, fetched 2026-12-25 (raw JSON kept in `data/raw/`).
  Deduplicated by OSM id, coordinates validated, missing tags kept missing.
- **Assumed:** 2 ports where OSM has no `capacity` tag (23 of 42 stations, flagged in
  `ports_assumed`). Ports are capped at 10 for simulation (one station is tagged 60,
  which most likely counts parking bays).
- **Simulated:** everything about behaviour (below). Nothing simulated is presented as real.

## 2. Simulation assumptions

| Quantity | Assumption |
| --- | --- |
| Horizon | 30 days, state snapshot every 10 minutes |
| Demand | 7 arrivals per port per day × station popularity (log-normal, σ 0.5) |
| Daily profile | Night low, peaks 8–11 h and 17–21 h; weekends × 0.85 |
| Session length | Log-normal, mean 45 min, sd 20 min, clipped 10–150 min |
| Queue | FIFO, at most 6 waiting; later arrivals leave |
| Downtime | Per station, Beta-distributed around the scenario target (concentration 6), clipped 2–90% |
| Repair time | Exponential, station mean log-normal around 4 h |
| Outage effect | Ends all sessions and empties the queue |
| Operator feed | Reports an outage after an exponential delay (mean 2.5 h); keeps "offline" ~30 min after repair; 15% of stations never report outages |
| Ground-truth wait | For each snapshot, the exact time a new arrival would start, from the remaining session times and the queue |

Scenarios: A normal (20% downtime), B moderate (35%), C high (50%), D peak congestion
(peak demand × 1.8), E correlated grid failures (40% of stations near a random point go
down together for 3–8 h, weekly), F demand spikes (4 days at × 2.5).

Known simplifications: a driver who is waiting is not affected by an outage that starts
while they wait; drive times are not routed; the operator feed is per station, not per
connector.

## 3. Features (what a real app could observe)

Operator feed status (available / occupied / offline) and busy-port share, ports, minutes
since the last session started (OCPP session logs), session starts in the last 2 h,
share of the last 24 h shown offline, hour and weekend flag of the arrival time, drive
minutes, and station history from days 0–10.5: share of time shown offline, starts per
day, mean wait by hour, arrivals by hour.

The true up/down state and the true queue are never features.

## 4. Splits and leakage control

| Window | Days | Use |
| --- | --- | --- |
| History | 0–10.5 | Station statistics only |
| Train | 10.5–21 | Model fitting (40,000 examples × 6 scenarios) |
| Validation | 21–25.5 | Isotonic calibration, wait-model choice |
| Test | 25.5–30 | Reported metrics and the end-to-end benchmark |

Tests in `tests/test_features.py` tamper with future data and assert that features do
not change.

## 5. Models

- **Model A** — `HistGradientBoostingClassifier` (300 iterations, learning rate 0.05),
  then isotonic regression fitted on validation predictions. Baselines: operator-feed rule
  (P(up | feed status) from training data), station history, logistic regression.
- **Model B** — `HistGradientBoostingRegressor` on examples where the station is up.
  Baselines: historical mean wait by hour, queue rule (occupied → 45 / ports min), Erlang-C
  (utilisation < 0.9, otherwise historical mean). Selection by validation RMSE because the
  ranker needs the expected wait; MAE is reported too.

## 6. Recommendation

expected = drive + P × wait + (1 − P) × fallback × risk weight. fallback = minimum over
other stations of (drive from this station + their wait + (1 − their P) × 30 min).
Risk weight: 1.0 balanced, 1.6 urgent, 0.6 shortest-trip preference.

## 7. Benchmark

See `reports/eval_plan.md` (pre-registered) and `reports/model_comparison.md` (results).

## 8. Reproduce

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; source .venv/bin/activate elsewhere
pip install -r requirements.txt
python -m src.train          # ~30 s
python -m src.evaluation     # ~5 min
pytest -v
streamlit run app.py
```

`python -m src.data_collector` refetches OpenStreetMap; the frozen `data/stations.csv`
is what all results use.
