import math
import pandas as pd
from src.data_collector import parse_overpass

FIXTURE = {"elements": [
    {"type": "node", "id": 1, "lat": 18.52, "lon": 73.85,
     "tags": {"amenity": "charging_station", "name": "Alpha", "operator": "OpA", "capacity": "4", "socket:type2": "2"}},
    {"type": "node", "id": 1, "lat": 18.52, "lon": 73.85,
     "tags": {"amenity": "charging_station", "name": "Alpha"}},                      # duplicate id
    {"type": "way", "id": 7, "center": {"lat": 18.60, "lon": 73.80},
     "tags": {"amenity": "charging_station"}},                                        # no name, way centre
    {"type": "node", "id": 9, "lat": 95.0, "lon": 73.8, "tags": {"amenity": "charging_station"}},  # invalid lat
    {"type": "node", "id": 10, "lat": 18.55, "lon": 73.86,
     "tags": {"amenity": "charging_station", "name": "Beta", "capacity": "two"}},     # bad capacity text
]}


def test_parse_dedupes_and_validates():
    df = parse_overpass(FIXTURE, retrieved_at="2026-12-25")
    assert list(df["osm_id"]) == ["node/1", "way/7", "node/10"]
    assert df["lat"].between(-90, 90).all() and df["lon"].between(-180, 180).all()


def test_missing_values_stay_missing():
    df = parse_overpass(FIXTURE, retrieved_at="2026-12-25").set_index("osm_id")
    assert pd.isna(df.loc["way/7", "name"])
    assert pd.isna(df.loc["way/7", "operator"])
    assert pd.isna(df.loc["node/10", "capacity_osm"])          # "two" is not invented into 2
    assert df.loc["node/1", "capacity_osm"] == 4


def test_ports_used_is_flagged_when_assumed():
    df = parse_overpass(FIXTURE, retrieved_at="2026-12-25").set_index("osm_id")
    assert df.loc["node/1", "ports"] == 4 and not df.loc["node/1", "ports_assumed"]
    assert df.loc["way/7", "ports"] == 2 and df.loc["way/7", "ports_assumed"]


def test_attribution_columns():
    df = parse_overpass(FIXTURE, retrieved_at="2026-12-25")
    assert (df["source"] == "OpenStreetMap contributors (ODbL)").all()
    assert (df["retrieved_at"] == "2026-12-25").all()


def test_display_name_never_invents_a_place():
    from types import SimpleNamespace as N
    from src.data_collector import display_name
    assert display_name(N(name="Alpha", operator="OpA", station_id="S001")) == "Alpha"
    assert display_name(N(name=None, operator="tata power", station_id="S002")) == "Tata Power charger S002"
    assert display_name(N(name=float("nan"), operator=None, station_id="S003")) == "Unnamed charger S003"
