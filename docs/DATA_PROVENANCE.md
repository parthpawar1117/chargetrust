# Data provenance

## Three categories, never mixed without a label

| Category | Contents | Where |
| --- | --- | --- |
| A · Real infrastructure | Coordinates, names, operators, connectors, power, capacity, address as mapped in OSM | `data/stations.csv` (Pune, 42), `data/processed/india_stations.csv` (national) |
| B · Real operational data | Live status, real queues, real sessions | **None in this project** |
| C · Simulated operations | Arrivals, sessions, queues, outages, repairs, operator-feed status, waits | Generated on demand by `src/simulator.py` with fixed seeds; never saved as if real |

Every app panel carries its category. P(working), waits, replays and benchmark numbers
are all Category C.

## Per-record fields (`india_stations.csv`)

| Field | Meaning |
| --- | --- |
| station_id | Master id, `IN-000001`… |
| source, source_id | `OpenStreetMap`, `osm/<node|way>/<id>` of the kept record |
| retrieved_at | Date the state's raw response was downloaded |
| verification_status | `OSM mapped` for all records (no second source was retrievable) |
| operational_status | `Unknown` for all records |
| data_category | `A: real infrastructure` |
| city_method | `addr:city tag`, `nearest place within 25 km (x km)` (inferred), or `unassigned` |
| completeness | Share of name, operator, connectors, power, connector count, address, city present |

`data/processed/source_to_master.csv` maps every source record to its master id;
`data/processed/duplicates.csv` lists each merge with distance, name similarity and reason.

## Pipeline

1. `python -m src.national.ingest_osm`: raw JSON per state in `data/raw/osm/` (not committed;
   restartable; every attempt in `data/metadata/retrieval_log.json`).
2. `python -m src.national.normalise`: validated, de-duplicated master dataset, state and city
   summaries, `data/metadata/data_quality_report.json`, `docs/NATIONAL_COVERAGE.md`.

## Duplicate rule (explainable)

Two records within 60 m are the same station only if
- their names match (similarity ≥ 0.85) and their operators do not conflict, or
- they are within 25 m, have the same operator, and one has no name.

Proximity alone never merges records. The more complete record is kept.
