import numpy as np
import pandas as pd
import pytest

from src.national.ingest_osm import indian_states
from src.national.normalise import (parse_connectors, parse_power_kw, build_records, assign_city,
                                    find_duplicates, quality_report, completeness, COMPAT_UNKNOWN,
                                    compatible, filter_stations, nearby)


def test_indian_states_filters_foreign_units():
    payload = {"elements": [{"id": 1, "tags": {"ISO3166-2": "IN-MH", "name:en": "Maharashtra"}},
                            {"id": 2, "tags": {"ISO3166-2": "CN-XZ", "name": "Xizang"}}]}
    assert [s["iso"] for s in indian_states(payload)] == ["IN-MH"]


def test_connector_normalisation():
    tags = {"socket:type2_combo": "2", "socket:type2": "1", "socket:chademo": "no", "socket:type2:output": "22 kW",
            "socket:bharat_dc001": "1", "socket:weird_plug": "1"}
    assert parse_connectors(tags) == ["Bharat DC-001", "CCS2", "Other (weird_plug)", "Type 2 AC"]
    assert parse_connectors({"name": "CCS fast charger"}) == []          # never inferred from the name


def test_power_parsing_units():
    assert parse_power_kw({"socket:type2_combo:output": "60 kW", "socket:type2:output": "22kW"}) == 60
    assert parse_power_kw({"charging_station:output": "7400 W"}) == pytest.approx(7.4)
    assert parse_power_kw({"socket:type2:output": "fast"}) is None
    assert parse_power_kw({}) is None


def _payload(iso, elements):
    return {"elements": elements, "_chargetrust": {"iso": iso, "name": "Test State", "retrieved_at": "2026-12-25T00:00:00+00:00"}}


EL = [
    {"type": "node", "id": 1, "lat": 18.5200, "lon": 73.8500, "tags": {"amenity": "charging_station", "name": "Mall EV Hub",
                                                                      "operator": "Tata Power", "socket:type2_combo": "1"}},
    {"type": "way", "id": 2, "center": {"lat": 18.52005, "lon": 73.85005}, "tags": {"amenity": "charging_station", "name": "Mall EV Hub"}},
    {"type": "node", "id": 3, "lat": 18.52010, "lon": 73.85010, "tags": {"amenity": "charging_station", "operator": "Ather Energy"}},
    {"type": "node", "id": 4, "lat": 18.60, "lon": 73.80, "tags": {"amenity": "charging_station", "addr:city": "Pimpri"}},
    {"type": "node", "id": 5, "lat": 200.0, "lon": 73.80, "tags": {"amenity": "charging_station"}},
    {"type": "node", "id": 9, "lat": 18.53, "lon": 73.85, "tags": {"place": "city", "name": "Pune"}},
]


def test_build_records_validates_and_keeps_missing():
    df, places = build_records([_payload("IN-MH", EL), _payload("IN-MH", EL[:1])])
    assert len(places) == 1 and places.iloc[0]["name"] == "Pune"
    assert "osm/node/5" not in set(df.source_id)                        # invalid latitude dropped
    assert df.source_id.duplicated().sum() == 0                          # exact repeat of node/1 removed
    r = df.set_index("source_id")
    assert pd.isna(r.loc["osm/node/3", "name"]) and r.loc["osm/node/3", "connectors"] == ""
    assert (df.verification_status == "OSM mapped").all()
    assert (df.operational_status == "Unknown").all()
    assert (df.state_iso == "IN-MH").all()


def test_city_assignment_is_labelled():
    df, places = build_records([_payload("IN-MH", EL)])
    df = assign_city(df, places).set_index("source_id")
    assert df.loc["osm/node/4", "city"] == "Pimpri" and df.loc["osm/node/4", "city_method"] == "addr:city tag"
    assert df.loc["osm/node/1", "city"] == "Pune" and df.loc["osm/node/1", "city_method"].startswith("nearest place")


def test_duplicates_need_more_than_proximity():
    df, _ = build_records([_payload("IN-MH", EL)])
    dup = find_duplicates(df)
    pairs = {(a, b) for a, b in zip(dup.source_id, dup.duplicate_of)}
    assert ("osm/way/2", "osm/node/1") in pairs or ("osm/node/1", "osm/way/2") in pairs   # same name, 7 m apart
    assert not any("osm/node/3" in p for p in pairs)                  # 15 m away but a different operator
    assert dup.reason.str.len().min() > 10


def test_completeness_score_range():
    df, _ = build_records([_payload("IN-MH", EL)])
    c = completeness(df)
    assert ((c >= 0) & (c <= 1)).all()
    assert c[df.source_id == "osm/node/1"].iloc[0] > c[df.source_id == "osm/node/3"].iloc[0]


def test_quality_report_counts():
    df, places = build_records([_payload("IN-MH", EL), _payload("IN-MH", EL[:1])])
    df = assign_city(df, places)
    rep = quality_report(source_records=6, raw=df, master=df[df.source_id != "osm/way/2"], exact_dupes=1)
    assert rep["total_source_records"] == 6 and rep["unique_stations"] == len(df) - 1
    assert rep["missing"]["name"] >= 1 and 0 <= rep["share_with_connector_info"] <= 1
    assert rep["operational_status"] == {"Unknown": len(df) - 1}


def test_compatibility_and_filters():
    st = pd.DataFrame({"station_id": ["a", "b", "c"], "state": ["Maharashtra", "Maharashtra", "Delhi"],
                       "city": ["Pune", "Pune", "New Delhi"], "operator": ["Tata Power", None, "Statiq"],
                       "connectors": ["CCS2|Type 2 AC", "", "CHAdeMO"], "max_power_kw": [60, np.nan, 50],
                       "lat": [18.52, 18.53, 28.6], "lon": [73.85, 73.86, 77.2]})
    assert compatible(st, ["CCS2"]).tolist() == ["Compatible", COMPAT_UNKNOWN, "Not compatible"]
    f = filter_stations(st, state="Maharashtra", connectors=["CCS2"], min_power_kw=50)
    assert f.station_id.tolist() == ["a"]
    assert filter_stations(st, connectors=["CCS2"], include_unknown=True).station_id.tolist() == ["a", "b"]
    near = nearby(st, 18.52, 73.85, radius_km=10)
    assert near.station_id.tolist() == ["a", "b"] and near.km.is_monotonic_increasing
