# Presentation plan: 29 Dec, AIT Pune (team With You)

Confirm the time slot with the organisers. This plan has a **3-minute core** and a
**2-minute extension** to use if time allows.

## Who says what

Each person owns one part, and **everyone must be able to answer the five hard questions
at the bottom**. Swap the parts if that suits you better.

| Time | Speaker | Part | On screen |
| --- | --- | --- | --- |
| 0:00–0:40 | Anton | Problem: about half of public chargers may not work, and apps show stale "available" dots | Deck slides 3–4 |
| 0:40–2:10 | Megh | Live demo: Pimpri, 15:30, scenario B | App, Smart recommendations tab |
| 2:10–3:00 | Parth | Evidence: benchmark and robustness; what is real and what is simulated | Deck slides 8–9 |
| 3:00–3:40 | Anton | Scale: India map, Pune→Mumbai corridor gap | App, Highway corridors tab |
| 3:40–4:20 | Megh | Operators: catching outages that the feed hides | App, Model intelligence tab |
| 4:20–5:00 | Parth | Roadmap: OCPI feed, driver check-ins; close | Deck slide 12 |

## Demo click path (Megh)

1. The app opens on the demo case: B · Pimpri · day 27 · 15:30. Don't touch the sidebar.
2. Point at the map: "The nearest charger, 2.9 km away, is red. Its feed says offline and
   P(working) is 0.14."
3. Read the recommendation card: "Goego S012, 6.5 road km, 75% likely working, start
   charging in about 22 minutes."
4. Point at the two badges: P(working) is simulated, and map data is real. "We never mix
   the two."
5. Scroll to Replay: nearest 88 min, nearest-available 67 min, ChargeTrust 16 min.
6. Turn on **Knock out the pick**: "Even if our own pick dies, we re-route and charge in
   24 minutes. Nearest-available still takes 67."
7. Say once: "These are simulated station behaviours on real Pune stations and real road
   distances. The averages over 1,000 requests are next."

## Before you leave home

- [ ] `streamlit run app.py` works on the presenting laptop. Open each tab once so the
      caches warm up (the first load takes about 20 s).
- [ ] No internet needed except for map tiles. Stations, models, road distances and
      corridor routes are all cached in the repo.
- [ ] Deck PDF on the laptop and on a USB stick.
- [ ] Charger and HDMI adapter.
- [ ] Rehearse twice with a timer, with each person presenting their own part.

## If something breaks

| Problem | What to do |
| --- | --- |
| Map tiles don't load (no Wi-Fi) | Keep going: the markers, cards and replay still work. Or switch to deck slides 10–11 (screenshots). |
| App won't start | Present from the deck: slides 5, 8, 9 and 10 hold the same numbers and screenshots. |
| Laptop fails | The deck PDF on USB, presented from any machine. |
| Judge asks to change inputs | Let them. Any start point, time or scenario works. The default case is labelled as chosen. |

## Five hard questions: everyone learns these

1. **"Your waits and outages are simulated. Why should we believe this?"**
   Locations and road distances are real. Behaviour is simulated because no Indian operator
   publishes live status openly. The comparison is fair: every strategy faces the same
   1,000 requests in the same world. We then changed each simulator assumption in turn
   (outage rate, feed lag, broken feeds, repair time, demand, session length: 17 settings,
   models not retrained). ChargeTrust was never significantly slower than any baseline.
   Connecting a real OCPI feed replaces the simulated status with the same inputs.
2. **"The queue-length rule is almost as good. Why ML?"**
   When chargers rarely fail, queue length is the only thing that matters, so the simple
   rule ties. As failures rise, the rule keeps sending people to dead chargers. In our
   sweep the gap opens once downtime reaches 40% or more (2.5, 3.8 and 6.1 minutes saved at
   40, 50 and 60%), and when feeds lag or break (7.1 minutes with 40% of feeds broken). In
   the main benchmark at high outages it is 12.4 minutes faster (CI −15.7 to −9.1). Public
   reporting suggests that only 50–60% of Indian chargers are functional, which is exactly
   the regime where it wins.
3. **"Is the demo cherry-picked?"**
   The default case is chosen to show a re-route, and the app says so. The evidence is the
   average over 1,000 requests per scenario, plus the fact that judges can change any input
   live.
4. **"How does this scale beyond Pune?"**
   668 real mapped stations across 23 states. Recommendations work anywhere in India. The
   corridor view shows real coverage gaps (Pune→Mumbai: 76 km of road with no mapped
   charger within 5 km).
5. **"Who would pay for this?"**
   Operators, to catch outages their feed hides (higher precision and F1 than an idle-time
   rule in all four scenarios). Fleets and mobility apps, through an API. State EV cells,
   for corridor gap planning.
