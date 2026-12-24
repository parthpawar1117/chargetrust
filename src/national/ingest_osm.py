"""India-wide OpenStreetMap ingestion, one Overpass query per state / union territory.

Restartable: each state's raw response is saved to data/raw/osm/<ISO>.json as soon as it
arrives and is skipped on the next run, so a later failure never loses earlier downloads.
Every attempt is appended to data/metadata/retrieval_log.json.

Run:  python -m src.national.ingest_osm            (add --refresh to refetch everything)
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone

import requests

from src.config import DATA, OVERPASS_ENDPOINTS

RAW_OSM = DATA / "raw" / "osm"
META = DATA / "metadata"
UA = {"User-Agent": "chargetrust-student-prototype"}
PAUSE_S = 6          # polite gap between state queries


def states_query() -> str:
    return ('[out:json][timeout:120];area["ISO3166-1"="IN"][admin_level=2]->.in;'
            'rel(area.in)["admin_level"="4"]["boundary"="administrative"];out tags;')


def state_query(rel_id: int) -> str:
    area = 3600000000 + int(rel_id)
    return (f'[out:json][timeout:300];area(id:{area})->.s;'
            '(node["amenity"="charging_station"](area.s);way["amenity"="charging_station"](area.s);'
            'node["place"~"^(city|town)$"](area.s););out center tags;')


def indian_states(payload: dict) -> list[dict]:
    """Keep only Indian admin-level-4 units (ISO 3166-2 codes starting with IN-)."""
    out = []
    for el in payload.get("elements", []):
        t = el.get("tags", {})
        iso = t.get("ISO3166-2", "")
        if iso.startswith("IN-"):
            out.append({"rel_id": el["id"], "iso": iso, "name": t.get("name:en") or t.get("name")})
    return sorted(out, key=lambda s: s["iso"])


def post(query: str, rounds: int = 4) -> tuple[dict, str, int]:
    wait, attempts, last = 15, 0, None
    for _ in range(rounds):
        for url in OVERPASS_ENDPOINTS:
            attempts += 1
            try:
                r = requests.post(url, data={"data": query}, timeout=360, headers=UA)
                r.raise_for_status()
                payload = r.json()
                if "elements" in payload and "remark" not in payload:
                    return payload, url, attempts
                last = RuntimeError(payload.get("remark", "no elements"))
            except Exception as exc:
                last = exc
        time.sleep(wait)
        wait *= 2
    raise RuntimeError(f"failed after {attempts} attempts: {last}")


def log(entry: dict):
    META.mkdir(parents=True, exist_ok=True)
    f = META / "retrieval_log.json"
    entries = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
    entries.append(entry)
    f.write_text(json.dumps(entries, indent=1), encoding="utf-8")


def main(refresh: bool = False):
    RAW_OSM.mkdir(parents=True, exist_ok=True)
    sfile = RAW_OSM / "states.json"
    if refresh or not sfile.exists():
        payload, url, n = post(states_query())
        sfile.write_text(json.dumps(payload), encoding="utf-8")
    states = indian_states(json.loads(sfile.read_text(encoding="utf-8")))
    print(f"{len(states)} states and union territories")
    for s in states:
        out = RAW_OSM / f"{s['iso']}.json"
        if out.exists() and not refresh:
            continue
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            payload, url, n = post(state_query(s["rel_id"]))
            payload["_chargetrust"] = {**s, "retrieved_at": now, "endpoint": url}
            out.write_text(json.dumps(payload), encoding="utf-8")
            k = sum(1 for e in payload["elements"] if e.get("tags", {}).get("amenity") == "charging_station")
            log({**s, "status": "ok", "stations": k, "elements": len(payload["elements"]),
                 "retrieved_at": now, "endpoint": url, "attempts": n})
            print(f"{s['iso']}: {k} stations")
        except Exception as exc:
            log({**s, "status": "failed", "error": str(exc)[:300], "retrieved_at": now})
            print(f"{s['iso']}: FAILED ({exc})")
        time.sleep(PAUSE_S)


if __name__ == "__main__":
    main(refresh="--refresh" in sys.argv)
