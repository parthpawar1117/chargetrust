# Model and strategy comparison

All numbers come from `python -m src.train` and `python -m src.evaluation` on the held-out test
window (days 25.5-30). Station locations are real (OpenStreetMap); station behaviour is simulated.

## End-to-end benchmark (1000 identical requests per scenario)

### A_normal

| Strategy | Mean min to charge | Median | P90 | Failed arrivals | Regret vs oracle |
| --- | --- | --- | --- | --- | --- |
| Nearest station | 12.98 | 6.24 | 23.95 | 19.7% | 6.27 |
| Nearest reported available | 11.69 | 6.12 | 22.67 | 11.8% | 4.99 |
| Queue-length rule | 7.92 | 5.86 | 14.71 | 13.6% | 1.22 |
| Erlang-C queue model | 9.92 | 6.87 | 18.63 | 13.0% | 3.22 |
| ChargeTrust | 7.82 | 5.9 | 14.28 | 10.8% | 1.11 |

ChargeTrust minus baseline, mean minutes (95% bootstrap CI): Nearest station -5.16 [-6.55, -3.83]; Nearest reported available -3.88 [-4.9, -2.83]; Queue-length rule -0.1 [-0.61, 0.42]; Erlang-C queue model -2.11 [-2.87, -1.34]
ChargeTrust prediction MAE (predicted vs actual minutes): 2.18

### B_moderate

| Strategy | Mean min to charge | Median | P90 | Failed arrivals | Regret vs oracle |
| --- | --- | --- | --- | --- | --- |
| Nearest station | 24.14 | 8.79 | 56.32 | 46.7% | 15.86 |
| Nearest reported available | 17.18 | 8.2 | 35.44 | 26.1% | 8.9 |
| Queue-length rule | 13.85 | 7.42 | 22.7 | 29.3% | 5.57 |
| Erlang-C queue model | 14.99 | 8.47 | 26.46 | 26.1% | 6.71 |
| ChargeTrust | 12.75 | 7.4 | 21.38 | 22.2% | 4.47 |

ChargeTrust minus baseline, mean minutes (95% bootstrap CI): Nearest station -11.39 [-14.15, -8.76]; Nearest reported available -4.43 [-6.16, -2.69]; Queue-length rule -1.1 [-2.61, 0.4]; Erlang-C queue model -2.24 [-3.9, -0.64]
ChargeTrust prediction MAE (predicted vs actual minutes): 6.01

### C_high

| Strategy | Mean min to charge | Median | P90 | Failed arrivals | Regret vs oracle |
| --- | --- | --- | --- | --- | --- |
| Nearest station | 38.72 | 9.6 | 180.0 | 53.5% | 29.73 |
| Nearest reported available | 22.72 | 8.72 | 44.45 | 41.1% | 13.73 |
| Queue-length rule | 23.7 | 8.6 | 39.06 | 43.5% | 14.71 |
| Erlang-C queue model | 18.93 | 9.76 | 34.23 | 38.6% | 9.94 |
| ChargeTrust | 14.12 | 8.81 | 23.72 | 28.5% | 5.12 |

ChargeTrust minus baseline, mean minutes (95% bootstrap CI): Nearest station -24.6 [-28.19, -21.09]; Nearest reported available -8.61 [-11.07, -6.31]; Queue-length rule -9.59 [-12.26, -7.02]; Erlang-C queue model -4.81 [-6.82, -2.82]
ChargeTrust prediction MAE (predicted vs actual minutes): 6.71

### D_peak

| Strategy | Mean min to charge | Median | P90 | Failed arrivals | Regret vs oracle |
| --- | --- | --- | --- | --- | --- |
| Nearest station | 17.41 | 7.14 | 48.12 | 19.8% | 9.86 |
| Nearest reported available | 16.51 | 6.98 | 46.58 | 10.8% | 8.96 |
| Queue-length rule | 9.24 | 6.51 | 17.9 | 13.4% | 1.69 |
| Erlang-C queue model | 12.17 | 7.64 | 25.9 | 10.6% | 4.62 |
| ChargeTrust | 8.89 | 6.63 | 17.33 | 10.1% | 1.34 |

ChargeTrust minus baseline, mean minutes (95% bootstrap CI): Nearest station -8.52 [-10.27, -6.83]; Nearest reported available -7.63 [-9.23, -6.12]; Queue-length rule -0.35 [-1.02, 0.35]; Erlang-C queue model -3.28 [-4.17, -2.41]
ChargeTrust prediction MAE (predicted vs actual minutes): 2.55

## Model A: P(working on arrival), test set

| Model | ROC-AUC | Brier | F1 | Precision | Recall |
| --- | --- | --- | --- | --- | --- |
| chargetrust_gbm_calibrated | 0.9021 | 0.1097 | 0.8986 | 0.8682 | 0.9311 |
| baseline_feed_status | 0.726 | 0.1475 | 0.882 | 0.8146 | 0.9614 |
| baseline_history_uptime | 0.6932 | 0.2013 | 0.8316 | 0.7187 | 0.9867 |
| baseline_logistic_regression | 0.8629 | 0.1281 | 0.8846 | 0.8276 | 0.95 |

## Model B: wait minutes when the station is working, test set

| Model | MAE | RMSE | Median AE |
| --- | --- | --- | --- |
| chargetrust_gbm | 6.828 | 19.78 | 0.956 |
| baseline_hist_mean | 9.905 | 23.825 | 1.141 |
| baseline_queue_rule | 6.67 | 21.463 | 0.0 |
| baseline_erlang_c | 13.094 | 30.966 | 3.0 |

Wait model in production: `gbm` (chosen on validation RMSE). Erlang-C applicable (utilisation < 0.9) for 96.5% of test cases.
