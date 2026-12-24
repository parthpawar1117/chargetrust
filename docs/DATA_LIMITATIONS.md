# Data limitations

1. **No real operational data.** No public real-time charger status was available; every
   availability, queue and wait figure is simulated (Category C).
2. **OSM coverage is incomplete and uneven.** Volunteers map chargers unevenly, so counts per
   state reflect mapping effort as much as real deployment. See `docs/NATIONAL_COVERAGE.md`.
3. **Connector and power tags are sparse.** Compatibility is shown only where `socket:*`
   tags exist; otherwise the app says "Compatibility information unavailable". It never
   infers connectors from names.
4. **Cities are partly inferred.** Where `addr:city` is missing, the nearest OSM city or town
   within 25 km is used and labelled as inferred.
5. **Official sources not integrated.** BEE EV Yatra and e-AMRIT timed out on 2026-12-25;
   data.gov.in needs a registered API key. Cross-source matching is therefore not yet
   possible, and `verification_status` is `OSM mapped` for all records.
6. **Model transfer is simulated.** The models were trained on simulated Pune behaviour;
   `reports/generalisation.md` measures robustness on other cities' layouts inside the
   simulator, not real-world national accuracy.
7. **Assumed port counts.** Where OSM has no `capacity`, 2 ports are assumed for simulation
   (flagged `ports_assumed`).
8. **Drive times are partly estimated.** Pune distances are real road km (OSRM); speeds are fixed assumptions, not live traffic. Outside Pune, straight-line × 1.35 is used and labelled.
