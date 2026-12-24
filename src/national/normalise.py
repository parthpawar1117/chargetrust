"""Normalise raw OpenStreetMap payloads into one national station dataset.

Category A only (real infrastructure): locations, names, operators, connectors and power
as mapped. Nothing here says a station works: operational_status is "Unknown" for all.

Run:  python -m src.national.normalise
"""
from __future__ import annotations

import json
import re
from datetime import date
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from src.config import DATA

RAW_OSM = DATA / "raw" / "osm"
PROCESSED = DATA / "processed"
META = DATA / "metadata"
INDIA_BOX = (6.0, 68.0, 37.6, 97.5)
EARTH_KM = 6371.0
COMPAT_UNKNOWN = "Compatibility information unavailable"

SOCKETS = {  # OSM socket key -> normalised connector standard
    "type2_combo": "CCS2", "type1_combo": "CCS1", "chademo": "CHAdeMO", "type2": "Type 2 AC",
    "type2_cable": "Type 2 AC", "type1": "Type 1 AC", "gb_dc": "GB/T DC", "gb_ac": "GB/T AC",
    "bharat_dc001": "Bharat DC-001", "bharat_ac001": "Bharat AC-001", "tesla_supercharger": "Tesla",
    "nacs": "Tesla", "schuko": "Domestic socket", "typee": "Domestic socket", "type_d": "Domestic socket",
    "bs1363": "Domestic socket", "as3112": "Domestic socket", "cee_blue": "Domestic socket",
}
CONNECTOR_CHOICES = ["CCS2", "Type 2 AC", "CHAdeMO", "Bharat DC-001", "Bharat AC-001", "GB/T DC", "Type 1 AC",
                     "CCS1", "Domestic socket"]


def parse_connectors(tags: dict) -> list[str]:
    """Connector standards from socket:* tags only. Never inferred from names."""
    found = set()
    for k, v in tags.items():
        if not k.startswith("socket:") or k.count(":") != 1:
            continue
        if str(v).strip().lower() in ("no", "0", "none"):
            continue
        key = k.split(":", 1)[1].lower()
        key_n = key.replace("-", "_")
        if key_n in SOCKETS:
            found.add(SOCKETS[key_n])
        elif "bharat" in key_n and "dc" in key_n:
            found.add("Bharat DC-001")
        elif "bharat" in key_n and "ac" in key_n:
            found.add("Bharat AC-001")
        else:
            found.add(f"Other ({key})")
    return sorted(found)


def _kw(text) -> float | None:
    m = re.search(r"([\d.]+)\s*(kw|w|kva)?", str(text).lower())
    if not m:
        return None
    try:
        v = float(m.group(1))
    except ValueError:
        return None
    unit = m.group(2)
    if unit == "w" or (unit is None and v > 1000):
        v /= 1000.0
    return v if 0 < v <= 1000 else None


def parse_power_kw(tags: dict) -> float | None:
    vals = [_kw(v) for k, v in tags.items()
            if (k.startswith("socket:") and k.endswith(":output")) or k in ("charging_station:output", "maxpower")]
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None


def _int(v):
    try:
        n = int(str(v).strip())
        return n if n > 0 else None
    except (TypeError, ValueError):
        return None


def _address(t):
    if t.get("addr:full"):
        return t["addr:full"]
    parts = [t.get("addr:housenumber"), t.get("addr:street"), t.get("addr:suburb"), t.get("addr:postcode")]
    parts = [p for p in parts if p]
    return ", ".join(parts) if parts else None


def build_records(payloads: list[dict]):
    """Return (stations, places). Exact repeats of an OSM id are dropped (count in attrs)."""
    rows, places, seen, exact = [], [], set(), 0
    s, w, n, e = INDIA_BOX
    for pl in payloads:
        meta = pl.get("_chargetrust", {})
        for el in pl.get("elements", []):
            t = el.get("tags", {})
            lat = el.get("lat", (el.get("center") or {}).get("lat"))
            lon = el.get("lon", (el.get("center") or {}).get("lon"))
            if lat is None or lon is None or not (s <= lat <= n and w <= lon <= e):
                continue
            if t.get("place") in ("city", "town") and t.get("name"):
                places.append({"name": t.get("name:en") or t["name"], "place": t["place"], "lat": lat, "lon": lon,
                               "state_iso": meta.get("iso")})
                continue
            if t.get("amenity") != "charging_station":
                continue
            sid = f"osm/{el['type']}/{el['id']}"
            if sid in seen:
                exact += 1
                continue
            seen.add(sid)
            conn = parse_connectors(t)
            rows.append({
                "source": "OpenStreetMap", "source_id": sid, "name": t.get("name"),
                "lat": float(lat), "lon": float(lon), "country": "India",
                "state": meta.get("name"), "state_iso": meta.get("iso"),
                "city": t.get("addr:city"), "operator": t.get("operator") or t.get("network") or t.get("brand"),
                "connectors": "|".join(conn), "max_power_kw": parse_power_kw(t),
                "num_connectors": _int(t.get("capacity")), "address": _address(t),
                "opening_hours": t.get("opening_hours"),
                "retrieved_at": str(meta.get("retrieved_at", ""))[:10] or None,
                "verification_status": "OSM mapped", "operational_status": "Unknown",
                "data_category": "A: real infrastructure",
            })
    df = pd.DataFrame(rows)
    df.attrs["exact_dupes"] = exact
    return df, pd.DataFrame(places, columns=["name", "place", "lat", "lon", "state_iso"])


def assign_city(df: pd.DataFrame, places: pd.DataFrame, max_km: float = 25.0) -> pd.DataFrame:
    """City from addr:city; otherwise the nearest OSM city/town within max_km, labelled as inferred."""
    df = df.copy()
    df["city_method"] = np.where(df["city"].notna(), "addr:city tag", None)
    todo = df["city"].isna()
    if todo.any() and len(places):
        tree = BallTree(np.radians(places[["lat", "lon"]].to_numpy()), metric="haversine")
        d, i = tree.query(np.radians(df.loc[todo, ["lat", "lon"]].to_numpy()), k=1)
        km = d[:, 0] * EARTH_KM
        names = places["name"].to_numpy()[i[:, 0]]
        ok = km <= max_km
        idx = df.index[todo]
        df.loc[idx[ok], "city"] = names[ok]
        df.loc[idx[ok], "city_method"] = [f"nearest place within {max_km:.0f} km ({k:.1f} km)" for k in km[ok]]
    df["city_method"] = df["city_method"].fillna("unassigned")
    return df


def _norm_name(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower()) if isinstance(s, str) else ""


def completeness(df: pd.DataFrame) -> pd.Series:
    cols = {"name": df["name"].notna(), "operator": df["operator"].notna(), "connectors": df["connectors"].fillna("") != "",
            "power": df["max_power_kw"].notna(), "num_connectors": df["num_connectors"].notna(),
            "address": df["address"].notna(), "city": df["city"].notna()}
    return pd.DataFrame(cols).mean(axis=1).round(3)


def find_duplicates(df: pd.DataFrame, radius_m: float = 60.0) -> pd.DataFrame:
    """Explainable pairwise matching. Proximity alone is never enough.

    Duplicate if within radius and EITHER names match (similarity >= 0.85) with no
    conflicting operators, OR within 25 m with the same operator and at least one name missing.
    """
    if df.empty:
        return pd.DataFrame(columns=["source_id", "duplicate_of", "distance_m", "name_similarity", "reason"])
    xy = np.radians(df[["lat", "lon"]].to_numpy())
    tree = BallTree(xy, metric="haversine")
    neigh = tree.query_radius(xy, r=radius_m / 1000.0 / EARTH_KM)
    comp = completeness(df).to_numpy()
    names = [_norm_name(x) for x in df["name"]]
    ops = [_norm_name(x) for x in df["operator"]]
    ids = df["source_id"].to_numpy()
    out = []
    for i, js in enumerate(neigh):
        for j in js:
            if j <= i:
                continue
            d_m = float(np.arccos(np.clip(np.sin(xy[i, 0]) * np.sin(xy[j, 0]) + np.cos(xy[i, 0]) * np.cos(xy[j, 0])
                                          * np.cos(xy[i, 1] - xy[j, 1]), -1, 1)) * EARTH_KM * 1000)
            op_conflict = bool(ops[i] and ops[j] and ops[i] != ops[j])
            sim = SequenceMatcher(None, names[i], names[j]).ratio() if names[i] and names[j] else np.nan
            reason = None
            if not op_conflict and names[i] and names[j] and sim >= 0.85:
                reason = f"{d_m:.0f} m apart, names match (similarity {sim:.2f}), operators do not conflict"
            elif d_m <= 25 and ops[i] and ops[i] == ops[j] and (not names[i] or not names[j]):
                reason = f"{d_m:.0f} m apart, same operator, one record has no name"
            if reason:
                keep, drop = (i, j) if comp[i] >= comp[j] else (j, i)
                out.append({"source_id": ids[drop], "duplicate_of": ids[keep], "distance_m": round(d_m, 1),
                            "name_similarity": None if np.isnan(sim) else round(float(sim), 3), "reason": reason})
    return pd.DataFrame(out, columns=["source_id", "duplicate_of", "distance_m", "name_similarity", "reason"])


def quality_report(source_records: int, raw: pd.DataFrame, master: pd.DataFrame, exact_dupes: int) -> dict:
    n = len(master)
    share = lambda m: round(float(m.mean()), 4) if n else 0.0
    return {
        "generated_on": date.today().isoformat(),
        "total_source_records": int(source_records),
        "exact_duplicate_ids": int(exact_dupes),
        "valid_records": int(len(raw)),
        "probable_duplicates_merged": int(len(raw) - n),
        "unique_stations": int(n),
        "states_represented": int(master["state"].nunique()),
        "cities_represented": int(master["city"].nunique()) if "city" in master else 0,
        "missing": {"name": int(master["name"].isna().sum()), "operator": int(master["operator"].isna().sum()),
                    "connector_info": int((master["connectors"].fillna("") == "").sum()),
                    "power": int(master["max_power_kw"].isna().sum()),
                    "city": int(master["city"].isna().sum()) if "city" in master else n},
        "share_with_operator": share(master["operator"].notna()),
        "share_with_connector_info": share(master["connectors"].fillna("") != ""),
        "share_with_power": share(master["max_power_kw"].notna()),
        "operational_status": master["operational_status"].value_counts().to_dict(),
        "verification_status": master["verification_status"].value_counts().to_dict(),
        "source_distribution": master["source"].value_counts().to_dict(),
        "state_distribution": master["state"].value_counts().to_dict(),
        "conflicting_records": "Not applicable: one source (OpenStreetMap) was retrievable; cross-source conflicts "
                               "need a second source.",
    }


# ---------------- filtering helpers used by the app
def _conn_sets(st):
    return [set(c.split("|")) if isinstance(c, str) and c else set() for c in st["connectors"]]


def compatible(st: pd.DataFrame, wanted: list[str]) -> pd.Series:
    w = set(wanted)
    return pd.Series([COMPAT_UNKNOWN if not s else "Compatible" if s & w else "Not compatible" for s in _conn_sets(st)],
                     index=st.index)


def filter_stations(st, state=None, city=None, operator=None, connectors=None, min_power_kw=None, include_unknown=False):
    m = pd.Series(True, index=st.index)
    if state:
        m &= st["state"] == state
    if city:
        m &= st["city"] == city
    if operator:
        m &= st["operator"].fillna("").str.lower() == operator.lower()
    if connectors:
        c = compatible(st, connectors)
        m &= (c == "Compatible") | ((c == COMPAT_UNKNOWN) & include_unknown)
    if min_power_kw:
        p = st["max_power_kw"]
        m &= (p >= min_power_kw) | (p.isna() & include_unknown)
    return st[m]


def nearby(st, lat, lon, radius_km=25.0, limit=None):
    la, lo = np.radians(st["lat"].to_numpy()), np.radians(st["lon"].to_numpy())
    a = np.sin((la - np.radians(lat)) / 2) ** 2 + np.cos(la) * np.cos(np.radians(lat)) * np.sin((lo - np.radians(lon)) / 2) ** 2
    km = 2 * EARTH_KM * np.arcsin(np.sqrt(a))
    out = st.assign(km=km)
    out = out[out.km <= radius_km].sort_values("km")
    return out.head(limit) if limit else out


# ---------------- build
def main():
    files = sorted(p for p in RAW_OSM.glob("IN-*.json"))
    payloads = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    source_records = sum(sum(1 for e in pl["elements"] if e.get("tags", {}).get("amenity") == "charging_station")
                         for pl in payloads)
    raw, places = build_records(payloads)
    raw = assign_city(raw, places)
    raw["completeness"] = completeness(raw)
    dups = find_duplicates(raw)
    # union-find so chains of duplicates collapse to one master record
    parent = {s: s for s in raw.source_id}
    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in zip(dups.source_id, dups.duplicate_of):
        ra, rb = root(a), root(b)
        if ra != rb:
            ca = raw.loc[raw.source_id == ra, "completeness"].iloc[0]
            cb = raw.loc[raw.source_id == rb, "completeness"].iloc[0]
            parent[ra if cb >= ca else rb] = rb if cb >= ca else ra
    raw["master_source_id"] = [root(s) for s in raw.source_id]
    master = raw[raw.source_id == raw.master_source_id].copy()
    master = master.sort_values(["state_iso", "lat", "lon"]).reset_index(drop=True)
    master.insert(0, "station_id", [f"IN-{i:06d}" for i in range(1, len(master) + 1)])
    id_map = dict(zip(master.source_id, master.station_id))
    raw["station_id"] = raw.master_source_id.map(id_map)

    PROCESSED.mkdir(parents=True, exist_ok=True); META.mkdir(parents=True, exist_ok=True)
    master.drop(columns=["master_source_id"]).to_csv(PROCESSED / "india_stations.csv", index=False)
    raw[["source", "source_id", "station_id", "state_iso"]].to_csv(PROCESSED / "source_to_master.csv", index=False)
    dups.to_csv(PROCESSED / "duplicates.csv", index=False)
    st_sum = master.groupby(["state_iso", "state"]).agg(
        stations=("station_id", "size"), with_operator=("operator", lambda s: int(s.notna().sum())),
        with_connectors=("connectors", lambda s: int((s.fillna("") != "").sum())),
        with_power=("max_power_kw", lambda s: int(s.notna().sum())), cities=("city", "nunique")).reset_index()
    st_sum.sort_values("stations", ascending=False).to_csv(PROCESSED / "state_summary.csv", index=False)
    ci = master.groupby(["state", "city"], dropna=False).size().reset_index(name="stations")
    ci.sort_values("stations", ascending=False).to_csv(PROCESSED / "city_summary.csv", index=False)
    rep = quality_report(source_records, raw, master, raw.attrs.get("exact_dupes", 0))
    rep["city_assignment"] = master["city_method"].str.split(" ").str[0].value_counts().to_dict()
    rep["states_with_zero_stations"] = sorted(
        set(json.loads(p.read_text(encoding="utf-8"))["_chargetrust"]["name"] for p in files) - set(master.state))
    (META / "data_quality_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    write_coverage_doc(rep, st_sum, files)
    print(json.dumps({k: rep[k] for k in ("total_source_records", "unique_stations", "probable_duplicates_merged",
                                          "states_represented", "cities_represented", "share_with_operator",
                                          "share_with_connector_info", "share_with_power")}, indent=1))


def write_coverage_doc(rep: dict, st_sum: pd.DataFrame, files):
    """docs/NATIONAL_COVERAGE.md, generated from the actual run."""
    logf = META / "retrieval_log.json"
    log = {e["iso"]: e for e in json.loads(logf.read_text(encoding="utf-8"))} if logf.exists() else {}
    fetched = {p.stem for p in files}
    allst = json.loads((RAW_OSM / "states.json").read_text(encoding="utf-8")) if (RAW_OSM / "states.json").exists() else {"elements": []}
    from src.national.ingest_osm import indian_states
    units = indian_states(allst)
    by = st_sum.set_index("state_iso")
    L = ["# National coverage", "", f"Generated by `python -m src.national.normalise` on {rep['generated_on']} from "
         "OpenStreetMap. Counts are what is mapped in OSM, not the true number of chargers in India.", "",
         f"- States and union territories queried: {len(fetched)} of {len(units)}",
         f"- Charging-station records returned: {rep['total_source_records']:,}",
         f"- Unique stations after de-duplication: {rep['unique_stations']:,} "
         f"({rep['exact_duplicate_ids']} exact repeats, {rep['probable_duplicates_merged']} probable duplicates merged)",
         f"- States / UTs with at least one station: {rep['states_represented']}",
         f"- Cities / towns represented: {rep['cities_represented']:,}",
         f"- With operator: {rep['share_with_operator']:.1%} · with connector info: {rep['share_with_connector_info']:.1%}"
         f" · with power: {rep['share_with_power']:.1%}",
         "- Operational status known: 0% (no public real-time source)", "",
         "| ISO | State / UT | Stations | With operator | With connectors | With power | Cities | Retrieved (UTC) |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for u in units:
        iso = u["iso"]
        r = by.loc[iso] if iso in by.index else None
        when = log.get(iso, {}).get("retrieved_at", "not fetched" if iso not in fetched else "")
        if iso not in fetched:
            L.append(f"| {iso} | {u['name']} | not fetched | | | | | {when} |")
        elif r is None:
            L.append(f"| {iso} | {u['name']} | 0 | 0 | 0 | 0 | 0 | {when} |")
        else:
            L.append(f"| {iso} | {u['name']} | {int(r.stations)} | {int(r.with_operator)} | {int(r.with_connectors)} | "
                     f"{int(r.with_power)} | {int(r.cities)} | {when} |")
    (DATA.parent / "docs" / "NATIONAL_COVERAGE.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
