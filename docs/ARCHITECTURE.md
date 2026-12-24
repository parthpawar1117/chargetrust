# Architecture

```mermaid
flowchart LR
    OSM[(OpenStreetMap<br/>Overpass API)] -->|one-off fetch| CSV[data/stations.csv<br/>42 real stations]
    CSV --> SIM[Simulator<br/>src/simulator.py]
    SIM -->|snapshots + sessions<br/>simulated| FE[Feature engineering<br/>observable signals only]
    FE --> A[Model A<br/>P working on arrival<br/>GBM + isotonic]
    FE --> B[Model B<br/>wait if working<br/>GBM vs baselines]
    FE --> Q[Erlang-C / queue rule /<br/>history baselines]
    A --> R[Recommender<br/>expected minutes]
    B --> R
    Q --> B
    R --> APP[Streamlit app]
    R --> EV[Benchmark<br/>src/evaluation.py]
    SIM -->|ground truth| EV
    EV --> REP[(reports/)]
```

## Data flow for one recommendation

1. The driver picks a start point, time, charge need and risk preference.
2. For every station: drive time from real road km (cached OSRM matrix; straight-line × 1.35 only as a labelled fallback) at a peak or
   off-peak speed.
3. Features at decision time t0: operator feed status and busy ports, minutes since the
   station last started a session, session starts in the last 2 h, share of the last
   24 h the feed showed offline, station history from days 0–10.5, hour and weekday of
   arrival, drive time.
4. Model A gives P(working on arrival); Model B gives the expected wait if working.
5. Fallback cost if the station is dead: the best next station from there.
6. Expected minutes = drive + P × wait + (1 − P) × fallback × risk weight; lowest wins.
7. The app explains the pick against the nearest charger and, in Replay, shows what
   actually happened in the simulated world.

## Modules

| Module | Role |
| --- | --- |
| `src/data_collector.py` | Overpass fetch with mirror fallback and backoff; parsing and cleaning |
| `src/simulator.py` | Discrete-event station simulator and six scenarios |
| `src/feature_engineering.py` | Dense world arrays, station history, leakage-safe features |
| `src/queueing_baseline.py` | Erlang-C expected wait |
| `src/availability_predictor.py` | Model A |
| `src/wait_time_predictor.py` | Model B with validation-based fallback to a baseline |
| `src/pipeline.py` | Cached loaders and wait baselines |
| `src/recommendation_engine.py` | Scoring, strategies, categories and explanations |
| `src/train.py` | Training and model metrics |
| `src/evaluation.py` | End-to-end benchmark |
| `app.py` | Streamlit dashboard |
