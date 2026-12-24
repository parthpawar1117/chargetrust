# Operator alerts: detecting outages the status feed hides

Simulated, held-out test window, 20,000 random (station, time) checks per scenario. Thresholds chosen on validation. Feed-only detects nothing here by definition: these are the outages it does not report.

| Scenario | Hidden outages | ChargeTrust precision | recall | F1 | Idle rule (min) | precision | recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_normal | 2,139 | 0.41 | 0.61 | 0.49 | 180 | 0.20 | 0.61 | 0.30 |
| B_moderate | 4,031 | 0.52 | 0.78 | 0.62 | 60 | 0.35 | 0.87 | 0.50 |
| C_high | 5,495 | 0.66 | 0.81 | 0.73 | 60 | 0.49 | 0.91 | 0.64 |
| D_peak | 1,858 | 0.40 | 0.48 | 0.44 | 120 | 0.18 | 0.70 | 0.29 |
