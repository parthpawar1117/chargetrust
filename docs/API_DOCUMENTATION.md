# Python API

ChargeTrust has no network API; these are the functions the app and scripts use.

```python
from src.pipeline import load_stations, load_scenario
from src.recommendation_engine import Recommender
import joblib

stations = load_stations()                                # 42 real OSM stations
world, sessions, params, hist = load_scenario("B_moderate")   # deterministic simulated world
am = joblib.load("models/availability_model.pkl")
wm = joblib.load("models/wait_time_model.pkl")
rec = Recommender(world, hist, stations, am, wm, urgency=1.0)

scored = rec.score(lat=18.6111, lon=73.8779, t0=27 * 1440 + 18.5 * 60)
scored.head()            # one row per station, sorted by expected_min
rec.categories(scored)   # best_overall, fastest_alternative, most_reliable_alternative
rec.explain(scored)      # plain-language reason vs the nearest charger
```

## `Recommender.score(lat, lon, t0, exclude=frozenset(), urgency=None)`

`t0` is minutes since the start of the simulated month (day × 1440 + hour × 60).
Returns a DataFrame with:

| Column | Meaning |
| --- | --- |
| station_id, name, lat, lon | Station identity (real OSM location) |
| km, travel_min | Straight-line km and estimated drive minutes |
| p_up | Predicted probability the station works on arrival |
| wait_pred | Predicted wait in minutes if it works |
| fallback_min | Expected cost of the best next move if it is dead |
| expected_min | Expected minutes until charging starts |
| reported | What the (simulated) operator feed shows now |
| confidence | High (≥ 0.85), Medium (≥ 0.6) or Low |
| wait_queue_rule, wait_erlang | Baseline wait estimates |

## `Recommender.choose(strategy, scored)`

`strategy` ∈ `nearest`, `nearest_available`, `queue_rule`, `erlang_c`, `chargetrust`.

## Scripts

| Command | Output |
| --- | --- |
| `python -m src.data_collector` | `data/stations.csv`, raw JSON in `data/raw/` |
| `python -m src.train` | `models/*.pkl`, `models/model_metadata.json`, `reports/model_metrics.json` |
| `python -m src.evaluation` | `reports/evaluation_results.csv`, `evaluation_summary.json`, `model_comparison.md` |
| `streamlit run app.py` | Dashboard on http://localhost:8501 |
