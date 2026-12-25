# Sensitivity of the result to simulator assumptions

Scenario B with one assumption changed at a time; models not retrained; 400 requests per row on real Pune road distances. Mean minutes to charge start; Δ = ChargeTrust minus baseline with 95% paired bootstrap CI (negative = ChargeTrust faster).

| Assumption | Value | ChargeTrust | Nearest available | Queue rule | Erlang-C | Δ vs queue rule | Δ vs nearest available |
| --- | --- | --- | --- | --- | --- | --- | --- |
| share of time chargers are down | 0.1 | 7.52 | 9.54 | 7.27 | 9.46 | 0.25 [-0.05, 0.6] | -2.02 [-3.22, -0.85] |
| share of time chargers are down | 0.2 | 8.09 | 10.99 | 8.02 | 10.36 | 0.07 [-0.68, 1.17] | -2.9 [-4.41, -1.35] |
| share of time chargers are down | 0.3 | 10.23 | 11.78 | 9.6 | 13.38 | 0.63 [-0.86, 2.31] | -1.55 [-3.33, 0.36] |
| share of time chargers are down | 0.4 | 11.94 | 15.84 | 14.48 | 16.54 | -2.54 [-4.91, -0.62] | -3.9 [-6.1, -1.98] |
| share of time chargers are down | 0.5 | 19.75 | 24.31 | 23.55 | 27.02 | -3.8 [-7.72, -0.07] | -4.56 [-8.33, -0.84] |
| share of time chargers are down | 0.6 | 25.43 | 31.22 | 31.53 | 34.92 | -6.09 [-11.01, -1.52] | -5.79 [-10.65, -1.18] |
| hours before the feed notices an outage | 0.5 | 12.03 | 12.9 | 10.92 | 13.11 | 1.12 [-0.52, 3.01] | -0.86 [-2.76, 1.25] |
| hours before the feed notices an outage | 2.5 | 12.4 | 14.63 | 13.06 | 15.69 | -0.66 [-2.98, 1.75] | -2.23 [-4.66, 0.39] |
| hours before the feed notices an outage | 6.0 | 14.15 | 18.67 | 17.09 | 18.06 | -2.94 [-5.54, -0.52] | -4.51 [-7.43, -1.82] |
| share of stations whose feed never reports outages | 0.0 | 11.87 | 13.5 | 11.84 | 15.28 | 0.04 [-2.28, 2.25] | -1.63 [-4.09, 0.82] |
| share of stations whose feed never reports outages | 0.15 | 12.4 | 14.63 | 13.06 | 15.69 | -0.66 [-2.98, 1.75] | -2.23 [-4.66, 0.39] |
| share of stations whose feed never reports outages | 0.4 | 13.48 | 21.19 | 20.55 | 19.57 | -7.08 [-10.91, -3.35] | -7.71 [-11.54, -3.94] |
| typical repair time (h) | 1.0 | 19.89 | 22.63 | 22.74 | 19.38 | -2.85 [-5.87, 0.18] | -2.74 [-5.55, 0.03] |
| typical repair time (h) | 4.0 | 12.4 | 14.63 | 13.06 | 15.69 | -0.66 [-2.98, 1.75] | -2.23 [-4.66, 0.39] |
| typical repair time (h) | 12.0 | 11.84 | 13.42 | 11.04 | 14.22 | 0.8 [-0.11, 1.99] | -1.57 [-3.39, 0.26] |
| demand multiplier | 0.7 | 13.36 | 14.24 | 12.87 | 12.68 | 0.49 [-1.07, 2.07] | -0.88 [-2.65, 0.94] |
| demand multiplier | 1.0 | 12.4 | 14.63 | 13.06 | 15.69 | -0.66 [-2.98, 1.75] | -2.23 [-4.66, 0.39] |
| demand multiplier | 1.5 | 14.46 | 20.68 | 15.42 | 19.32 | -0.97 [-3.3, 1.27] | -6.22 [-9.43, -2.81] |
| charging-session length multiplier | 0.7 | 11.24 | 12.26 | 11.85 | 14.62 | -0.61 [-2.69, 1.32] | -1.01 [-3.22, 1.23] |
| charging-session length multiplier | 1.0 | 12.4 | 14.63 | 13.06 | 15.69 | -0.66 [-2.98, 1.75] | -2.23 [-4.66, 0.39] |
| charging-session length multiplier | 1.4 | 14.5 | 19.31 | 15.82 | 18.16 | -1.32 [-4.01, 1.38] | -4.81 [-7.87, -1.76] |

ChargeTrust had the lowest mean in 13 of 21 settings; significantly faster than nearest-available in 9, than Erlang-C in 18, and than the queue rule in 5. Rows where it was slower are kept.

The base setting (scenario B defaults) appears in five rows. Over the 17 distinct settings, ChargeTrust was never
significantly slower than any baseline. It was significantly faster than nearest-available in 9, than Erlang-C in 14,
and than the queue-length rule in 5. All 5 of those are high-outage or bad-feed settings (downtime of 40–60%, a feed
that lags 6 hours, 40% of feeds broken). It had the lowest mean of all strategies in 9 of 17.
