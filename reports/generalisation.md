# Generalisation of the Pune-trained models

Unchanged models applied to simulated behaviour on other cities' real OpenStreetMap station layouts (60 nearest stations to each city centre) and on changed configurations. 300 requests per row.
This is robustness inside the simulator, not real-world national accuracy.

| City | Config | AUC model | AUC feed rule | Brier | Wait RMSE model | Wait RMSE queue rule | Mean min nearest-available | Mean min queue rule | Mean min ChargeTrust |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| New Delhi | B_moderate | 0.8593 | 0.721 | 0.1474 | 10.74 | 11.07 | 7.93 | 6.58 | 5.47 |
| New Delhi | C_high | 0.816 | 0.7061 | 0.179 | 8.98 | 10.16 | 18.54 | 16.92 | 13.03 |
| New Delhi | one_port_each | 0.8077 | 0.7066 | 0.1686 | 23.95 | 23.95 | 13.21 | 7.93 | 8.02 |
| New Delhi | demand_x1.5 | 0.8704 | 0.7328 | 0.1381 | 16.81 | 18.64 | 16.16 | 10.19 | 7.45 |
| Bengaluru | B_moderate | 0.8655 | 0.7238 | 0.1454 | 10.99 | 11.49 | 16.44 | 15.92 | 12.36 |
| Bengaluru | C_high | 0.8356 | 0.7204 | 0.1667 | 7.24 | 8.48 | 19.74 | 20.4 | 17.8 |
| Bengaluru | one_port_each | 0.8185 | 0.7104 | 0.1662 | 23.94 | 24.65 | 21.86 | 17.68 | 16.36 |
| Bengaluru | demand_x1.5 | 0.8673 | 0.7172 | 0.1451 | 17.01 | 19.47 | 20.77 | 15.0 | 16.45 |
| Kalamassery | B_moderate | 0.8577 | 0.7123 | 0.1503 | 10.81 | 11.12 | 17.64 | 16.24 | 14.07 |
| Kalamassery | C_high | 0.8272 | 0.7097 | 0.1719 | 7.07 | 7.59 | 21.4 | 21.63 | 17.25 |
| Kalamassery | one_port_each | 0.8251 | 0.7233 | 0.1592 | 22.24 | 23.19 | 25.88 | 21.47 | 19.26 |
| Kalamassery | demand_x1.5 | 0.8655 | 0.7226 | 0.1405 | 16.74 | 18.13 | 20.69 | 16.18 | 14.91 |

ChargeTrust had the lowest mean minutes in 10 of 12 city-configuration rows. No confidence intervals are computed for this study (300 requests per row); read it as a robustness check, not a claim of national accuracy.