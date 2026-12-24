# National scalability

- **Storage:** one flat table (`india_stations.csv`) with a stable master id plus a
  source-to-master mapping. The schema maps directly onto a relational table (primary key
  `station_id`, index on `state_iso`, `city`, and a geographic index on lat/lon), so moving
  to PostgreSQL + PostGIS changes no code above the loader.
- **Ingestion:** partitioned by state, restartable, logged and rate-limited. Adding a source
  means writing a payload adapter that emits the same record schema with its own `source`.
- **Geographic queries:** a haversine BallTree for duplicate detection; vectorised haversine
  for nearby search. Both are O(n log n) or better at national scale.
- **Map rendering:** above 2,500 markers the app aggregates into 6 km hexagons; filtering
  to a state or city switches to individual markers. Tables are paged at 200 rows.
- **Caching:** the national table and quality report load once per session
  (`st.cache_data`); simulated local worlds are cached per location, scenario and filter.
- **Recommendations anywhere:** only the 40 nearest stations within 40 km are simulated
  for a request, so cost does not grow with the national dataset.
- **Refresh:** `python -m src.national.ingest_osm --refresh` then
  `python -m src.national.normalise`.
