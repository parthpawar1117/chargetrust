"""Shared constants. Every simulation and evaluation seed lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

# Pune + Pimpri-Chinchwad bounding box (south, west, north, east)
PUNE_BBOX = (18.40, 73.70, 18.75, 74.05)
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

DAYS = 30
SNAPSHOT_MIN = 10            # state is logged every 10 simulated minutes
TRAIN_END_DAY = 21.0         # 70 %
VAL_END_DAY = 25.5           # next 15 %; the rest is the held-out test window
DEFAULT_PORTS = 2            # used when OSM has no capacity tag (flagged in data)
MAX_QUEUE = 6                # drivers balk if this many are already waiting

SCENARIOS = {
    "A_normal":        dict(seed=101, downtime=0.20, demand=1.0, peak_boost=1.0, correlated=False, spikes=False),
    "B_moderate":      dict(seed=202, downtime=0.35, demand=1.0, peak_boost=1.0, correlated=False, spikes=False),
    "C_high":          dict(seed=303, downtime=0.50, demand=1.0, peak_boost=1.0, correlated=False, spikes=False),
    "D_peak":          dict(seed=404, downtime=0.20, demand=1.0, peak_boost=1.8, correlated=False, spikes=False),
    "E_multi_failure": dict(seed=505, downtime=0.20, demand=1.0, peak_boost=1.0, correlated=True,  spikes=False),
    "F_demand_spike":  dict(seed=606, downtime=0.20, demand=1.0, peak_boost=1.0, correlated=False, spikes=True),
}
EVAL_SCENARIOS = ["A_normal", "B_moderate", "C_high", "D_peak"]
EVAL_REQUESTS = 1000
EVAL_SEED = 2026

ROAD_FACTOR = 1.35           # road distance / straight-line distance (assumption)
SPEED_KMH_OFFPEAK = 24.0
SPEED_KMH_PEAK = 15.0

PUNE_PLACES = {  # approximate locality centres, for picking a start point
    "AIT Pune, Dighi": (18.6111, 73.8779), "Shivajinagar": (18.5308, 73.8475), "Hinjewadi Phase 1": (18.5913, 73.7389),
    "Kharadi": (18.5515, 73.9348), "Kothrud": (18.5074, 73.8077), "Pune Railway Station": (18.5286, 73.8743),
    "Pimpri": (18.6298, 73.7997), "Hadapsar": (18.5089, 73.9260),
}
PUNE_ROAD_CACHE = DATA / "raw" / "routes" / "pune_road_km.json"
