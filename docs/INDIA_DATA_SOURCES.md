# India data sources

Checked on 2026-12-25. Machine-readable version: `data/metadata/source_registry.json`.

| Source | What it could give | Status on 2026-12-25 | Used |
| --- | --- | --- | --- |
| OpenStreetMap via Overpass API | Station locations, name, operator, `socket:*` connector tags, power, capacity, address | Retrieved, one query per state / union territory (36) | Yes |
| Bureau of Energy Efficiency, EV Yatra (evyatra.beeindia.gov.in) | Official public charging station list | Connection timed out from our machine and from a separate fetcher | No |
| NITI Aayog e-AMRIT (e-amrit.niti.gov.in) | EV information portal | Connection timed out | No |
| Open Government Data Platform (data.gov.in) | Published EV tables under GODL-India | Reachable; pages are JavaScript-rendered and the API needs a registered key | No |
| Operator APIs (OCPI) | Real connector status (Category B) | Not public; needs agreements | No |

## Rules we followed

- Only documented, public access. No logins, no undocumented internal endpoints, no bypassing.
- No account was registered on anyone's behalf. Getting a data.gov.in API key needs the
  project owner to register; the integration point is ready (`src/national/normalise.py`
  accepts more payload sources with their own `source` value).
- Overpass usage: one query per state, a 6-second pause between queries, exponential
  backoff on overload, and an identifying User-Agent.

## Licences and attribution

- OpenStreetMap data © OpenStreetMap contributors, Open Database Licence 1.0. Derived
  datasets in `data/processed/` carry the same licence.
- Base map tiles © CARTO.
