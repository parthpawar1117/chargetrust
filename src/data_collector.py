"""Fetch real EV charging station locations in Pune from OpenStreetMap (Overpass API).

Only geography and OSM tags are real. Nothing here says whether a charger works;
operational behaviour comes from the simulator and is labelled as simulated.

Run:  python -m src.data_collector
"""
from __future__ import annotations

import json
import os
import time
from datetime import date

import pandas as pd
import requests

from src.config import DATA, DEFAULT_PORTS, OVERPASS_ENDPOINTS, PUNE_BBOX, RAW

SOURCE = "OpenStreetMap contributors (ODbL)"


def build_query(bbox=PUNE_BBOX) -> str:
    s, w, n, e = bbox
    return f"""[out:json][timeout:90];
(
  node["amenity"="charging_station"]({s},{w},{n},{e});
  way["amenity"="charging_station"]({s},{w},{n},{e});
);
out center tags;"""


def _to_int(value):
    try:
        v = int(str(value).strip())
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def parse_overpass(payload: dict, retrieved_at: str) -> pd.DataFrame:
    """Turn an Overpass JSON payload into one clean row per station."""
    rows, seen = [], set()
    for el in payload.get("elements", []):
        osm_id = f"{el.get('type')}/{el.get('id')}"
        if osm_id in seen:
            continue
        lat = el.get("lat", (el.get("center") or {}).get("lat"))
        lon = el.get("lon", (el.get("center") or {}).get("lon"))
        if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        seen.add(osm_id)
        tags = el.get("tags", {})
        sockets = {k: v for k, v in tags.items() if k.startswith("socket:")}
        cap = _to_int(tags.get("capacity"))
        rows.append({
            "osm_id": osm_id,
            "name": tags.get("name"),
            "lat": float(lat),
            "lon": float(lon),
            "operator": tags.get("operator") or tags.get("network") or tags.get("brand"),
            "capacity_osm": cap,
            "ports": cap if cap else DEFAULT_PORTS,
            "ports_assumed": cap is None,
            "sockets": json.dumps(sockets) if sockets else None,
            "source": SOURCE,
            "retrieved_at": retrieved_at,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["capacity_osm"] = df["capacity_osm"].astype("Int64")
    return df


MAX_SIM_PORTS = 10  # an OSM capacity above this usually counts parking bays, not chargers


def display_name(row) -> str:
    """Human label. OSM rarely names Pune chargers, so fall back to operator + station id."""
    if isinstance(row.name, str) and row.name.strip():
        return row.name.strip()
    op = row.operator.strip().title() if isinstance(row.operator, str) and row.operator.strip() else "Unnamed"
    return f"{op} charger {row.station_id}"


def fetch(endpoints=None, query: str | None = None, rounds: int = 5) -> dict:
    """Try each public mirror; back off exponentially when all are busy."""
    endpoints = [u for u in (endpoints or [os.environ.get("OVERPASS_URL")] + OVERPASS_ENDPOINTS) if u]
    query = query or build_query()
    last, wait = None, 10
    for _ in range(rounds):
        for url in endpoints:
            try:
                r = requests.post(url, data={"data": query}, timeout=120,
                                  headers={"User-Agent": "chargetrust-student-prototype"})
                r.raise_for_status()
                payload = r.json()
                if "elements" in payload:
                    return payload
                last = RuntimeError(f"{url}: no elements in response")
            except Exception as exc:
                last = exc
        time.sleep(wait)
        wait *= 2
    raise RuntimeError(f"All Overpass endpoints failed: {last}")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    payload = fetch()
    today = date.today().isoformat()
    (RAW / f"overpass_pune_{today}.json").write_text(json.dumps(payload), encoding="utf-8")
    df = parse_overpass(payload, retrieved_at=today)
    df.insert(0, "station_id", [f"S{i:03d}" for i in range(len(df))])
    df["display_name"] = [display_name(r) for r in df.itertuples()]
    df["sim_ports"] = df["ports"].clip(upper=MAX_SIM_PORTS)
    df.to_csv(DATA / "stations.csv", index=False)
    print(f"{len(df)} real stations saved; {int(df['ports_assumed'].sum())} use the assumed port count")


if __name__ == "__main__":
    main()
