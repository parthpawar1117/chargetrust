# Judging Q&A

Answers use only measured numbers from `reports/` and `data/metadata/`.

**1. How is ChargeTrust different from Google Maps or an operator app?**
They show where chargers are and what the operator reports. ChargeTrust predicts whether a charger will work when you arrive and how long the queue will be, then ranks by expected minutes until charging starts. In the benchmark, "nearest station that the feed says is available", which is what those apps effectively offer, took 18.6 min on average under moderate outages; ChargeTrust took 16.7 (real Pune road distances).

**2. How do you know a charger is actually operational?**
We do not, and we never claim to. Operational status is "Unknown" for every real station. P(working) is a prediction from observable signals, and in this prototype those signals come from a simulator.

**3. How does the availability prediction work?**
A gradient-boosted classifier uses the operator-feed status, busy-port share, minutes since the station last started a session, starts in the last 2 hours, the share of the last 24 hours shown offline, hour, weekend, drive time and station history. Isotonic regression on the validation set calibrates it. Test ROC-AUC is 0.902 versus 0.726 for trusting the feed alone; Brier score is 0.110.

**4. Why machine learning instead of simple rules?**
We tested rules. The feed rule scores ROC-AUC 0.726 and logistic regression 0.863; the gradient-boosted model scores 0.902. For waits, the queue rule is a strong baseline. The ML model beats it on RMSE (19.8 vs 21.5 min) but not on MAE (6.83 vs 6.67). We say so.

**5. Why Erlang-C?**
It is the standard M/M/c formula for expected queue wait, so it is the textbook baseline. It assumes steady state, which breaks near saturation: uncapped, it produced waits of 10^14 minutes. We apply it only below 90% utilisation (96.5% of test cases) and use the historical mean otherwise.

**6. How do you avoid data leakage?**
The split is chronological. Station history uses days 0–10.5 only, training uses 10.5–21, validation 21–25.5 and test 25.5–30. Features use only data up to the decision time. True state and queue are targets, never features. Tests tamper with future data and check that features do not change.

**7. How realistic is the simulation?**
It is calibrated to ranges in public reporting, not to real Pune telemetry: downtime targets of 20%, 35% and 50% bracket the reported 50–60% functional share, and the feed misses outages for a while. Every assumption is listed in `docs/TECHNICAL_DOCUMENTATION.md`. Absolute minutes depend on these assumptions; the comparison between strategies is the result.

**8. How do you validate predictions without real operational data?**
Inside the simulator we have exact ground truth, so we measure everything against it on a held-out week. The evaluation plan was committed before the first run. Real validation needs operator data (Category B), which is the next step.

**9. What happens if the model is wrong?**
The ranking prices in the risk: expected minutes include (1 − P) × the cost of falling back to the next station. Every pick shows a confidence label and a plain-language reason. In the benchmark, a driver who reaches a dead charger re-plans, and that cost is counted.

**10. Does ChargeTrust always win?**
No. It has the lowest mean in all four Pune scenarios and is significantly faster than nearest and nearest-available everywhere, and than Erlang-C in three of four. Against the queue-length rule it is significantly better only under high outages (−12.4 min, CI −15.7 to −9.1); elsewhere the difference is within noise.

**11. How does this scale to other Indian cities?**
The national dataset covers every state and union territory where OpenStreetMap has chargers. In India mode the app simulates behaviour for the 40 nearest real stations to any point. `reports/generalisation.md` measures how the Pune-trained models hold up on other cities' layouts and on changed configurations.

**12. How will you integrate real charger APIs?**
Through OCPI, the open protocol operators use to share location and per-connector status. Real status replaces the simulated feed features with the same feature names, and the models are then retrained on real outcomes.

**13. What happens during a network failure?**
The app needs no live API at demo time: stations, models and simulation are local. In production, a stale feed is exactly what the model is built to doubt. Minutes since the last session started is the strongest signal when the feed lies.

**14. How do you calculate expected charging-start time?**
Drive time + P(working) × predicted wait + (1 − P(working)) × fallback. Drive time is real road km (OSRM on OpenStreetMap roads) at 24 km/h off-peak or 15 km/h at peak; the speeds are assumptions. Fallback is the best next station from there.

**15. What are the model's limitations?**
It is trained on simulated data, not real telemetry. Drive times are not routed. Waits are mostly zero, so a few long queues drive the errors. OSM coverage is incomplete. The demo default is a chosen illustrative case.

**16. How can charging operators benefit?**
The same P(working) model, run on their own session logs, flags chargers that the feed calls "available" but that have not started a session for hours. That is a maintenance alert. Routing drivers away from failing chargers also cuts bad reviews.

**17. Why not just trust the operator's status feed?**
Feeds lag outages, and some never report them. In our simulation the feed showed only about half of the outage time, and trusting it scored ROC-AUC 0.726.

**18. Why expected minutes, not a probability threshold?**
A 70% charger 2 minutes away can beat a 99% charger 25 minutes away. Thresholds throw that trade-off away; expected minutes keep it.

**19. Why did you choose the wait model by RMSE rather than MAE?**
83% of true waits are zero, so the MAE-optimal predictor is close to zero and hides queues. The ranker needs the expected wait, and RMSE is minimised by the mean. The change is logged in `reports/eval_plan.md` before the end-to-end evaluation.

**20. Is the demo cherry-picked?**
The default view (Pimpri, day 27, 15:30) is chosen to show a re-route, and the app says so. The averages over 1,000 requests per scenario are the evidence.

**21. How many stations do you have and how complete are they?**
See `data/metadata/data_quality_report.json`: the counts, the share with operator, connector and power information, and the duplicate decisions with reasons. Connector tags are sparse in OSM, so compatibility is often "unavailable", and we show that rather than guess.

**22. How do you detect duplicates?**
Records within 60 m are compared. They merge only if the names match (similarity ≥ 0.85) and the operators do not conflict, or if they are within 25 m with the same operator and one record has no name. Proximity alone never merges two stations, so an Ather and a Tata charger in the same car park stay separate.

**23. Why OpenStreetMap and not BEE or e-AMRIT?**
We tried. Both portals timed out from our network on 25 Dec 2026, and data.gov.in's API needs a registered key. We did not bypass anything. The source registry records this, and integrating BEE data is the first item on the roadmap.

**24. Is any personal data involved?**
No. Station data is public infrastructure; driver requests in the benchmark are synthetic.

**25. What would you build next with more time?**
OCPI status ingestion, one-tap driver check-ins feeding P(working), routing with battery range that stops only at reliable chargers, and retraining on real outcomes.

**26. How long does it take to reproduce your results?**
Training takes about 30 s and the benchmark about 5 min on a laptop. `pytest` runs the test suite. Seeds are fixed.

**27. What did you learn that surprised you?**
The simple queue-length rule is hard to beat when outages are rare. ChargeTrust's edge grows as reliability drops: in the sensitivity sweep it ties the rule at 10–30% downtime and saves 2.5, 3.8 and 6.1 minutes at 40, 50 and 60% (`reports/sensitivity.md`). That is exactly the Indian situation the problem statement describes.

**28. What happens if your recommended station also fails?**
The recommendation tab has a failure-cascade toggle. It forces ChargeTrust's own pick offline without telling the feed, then replays every stop of the re-route. Because ranking already prices in fallback options, the second stop is usually close.

**29. Can operators use this?**
Yes. Alerting when P(working) drops while the feed still shows the charger as up catches outages the feed hides. On the held-out week it beat a "no session for N minutes" rule on precision and F1 in all four scenarios (F1 0.62 vs 0.50 under moderate outages). The idle rule has higher recall but raises far more false alarms (`reports/operator_alerts.md`).

**30. How sure are you about the wait?**
Each pick shows a conformal upper bound: "at most X minutes in at least 90% of cases". On the held-out week it covered 94.7%, which is conservative.

**31. What does the corridor view prove?**
It shows where OpenStreetMap has no mapped charger near the highway, using real road geometry and real mapped stations. A gap there is a mapping gap, not proof that no charger exists, and it says nothing about whether mapped chargers work.

**32. Which parts are real and which are simulated?**
Real: station locations, operators and connector tags (OpenStreetMap), and road distances (OSRM on OpenStreetMap roads, median 1.38× the straight line in Pune). Simulated: demand, queues, outages and the operator-feed status, because no Indian operator publishes live status openly. The model is built to take a real OCPI feed in place of the simulated one.
