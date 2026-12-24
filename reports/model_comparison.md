# Model and strategy comparison

All numbers come from `python -m src.train` and `python -m src.evaluation` on the held-out test
window (days 25.5-30). Station locations are real (OpenStreetMap); station behaviour is simulated.

## End-to-end benchmark (1000 identical requests per scenario)

### A_normal

| Strategy | Mean min to charge | Median | P90 | Failed arrivals | Regret vs oracle |
| --- | --- | --- | --- | --- | --- |
| Nearest station | 15.11 | 8.86 | 29.0 | 21.1% | 5.99 |
| Nearest reported available | 14.16 | 8.6 | 28.36 | 12.9% | 5.04 |
| Queue-length rule | 10.24 | 8.18 | 19.27 | 13.9% | 1.12 |
| Erlang-C queue model | 12.79 | 9.29 | 24.4 | 12.8% | 3.67 |
| ChargeTrust | 10.04 | 8.13 | 19.08 | 11.6% | 0.92 |

ChargeTrust minus baseline, mean minutes (95% bootstrap CI): Nearest station -5.07 [-6.39, -3.88]; Nearest reported available -4.12 [-5.21, -3.11]; Queue-length rule -0.2 [-0.5, 0.06]; Erlang-C queue model -2.75 [-3.42, -2.16]
ChargeTrust prediction MAE (predicted vs actual minutes): 2.15

### B_moderate

| Strategy | Mean min to charge | Median | P90 | Failed arrivals | Regret vs oracle |
| --- | --- | --- | --- | --- | --- |
| Nearest station | 29.58 | 11.3 | 74.44 | 48.9% | 18.43 |
| Nearest reported available | 18.64 | 10.73 | 36.66 | 28.2% | 7.49 |
| Queue-length rule | 17.28 | 10.32 | 30.35 | 30.7% | 6.14 |
| Erlang-C queue model | 17.62 | 11.45 | 33.06 | 26.4% | 6.48 |
| ChargeTrust | 16.69 | 10.27 | 27.32 | 25.9% | 5.55 |

ChargeTrust minus baseline, mean minutes (95% bootstrap CI): Nearest station -12.89 [-15.78, -10.23]; Nearest reported available -1.95 [-3.44, -0.55]; Queue-length rule -0.59 [-1.97, 0.79]; Erlang-C queue model -0.93 [-2.52, 0.66]
ChargeTrust prediction MAE (predicted vs actual minutes): 7.38

### C_high

| Strategy | Mean min to charge | Median | P90 | Failed arrivals | Regret vs oracle |
| --- | --- | --- | --- | --- | --- |
| Nearest station | 48.49 | 13.33 | 180.0 | 55.7% | 36.56 |
| Nearest reported available | 32.19 | 12.18 | 100.0 | 44.0% | 20.25 |
| Queue-length rule | 33.05 | 12.13 | 180.0 | 46.2% | 21.12 |
| Erlang-C queue model | 27.7 | 13.49 | 48.72 | 41.0% | 15.77 |
| ChargeTrust | 20.65 | 11.76 | 31.81 | 34.2% | 8.72 |

ChargeTrust minus baseline, mean minutes (95% bootstrap CI): Nearest station -27.84 [-31.97, -23.74]; Nearest reported available -11.54 [-14.71, -8.25]; Queue-length rule -12.4 [-15.68, -9.09]; Erlang-C queue model -7.05 [-9.92, -4.18]
ChargeTrust prediction MAE (predicted vs actual minutes): 10.54

### D_peak

| Strategy | Mean min to charge | Median | P90 | Failed arrivals | Regret vs oracle |
| --- | --- | --- | --- | --- | --- |
| Nearest station | 19.7 | 9.63 | 49.3 | 19.8% | 9.54 |
| Nearest reported available | 18.51 | 9.5 | 46.09 | 10.9% | 8.35 |
| Queue-length rule | 12.14 | 8.91 | 23.53 | 12.5% | 1.99 |
| Erlang-C queue model | 14.82 | 10.32 | 30.32 | 10.1% | 4.66 |
| ChargeTrust | 11.96 | 8.9 | 22.52 | 9.5% | 1.8 |

ChargeTrust minus baseline, mean minutes (95% bootstrap CI): Nearest station -7.74 [-9.38, -6.22]; Nearest reported available -6.55 [-8.03, -5.11]; Queue-length rule -0.19 [-0.75, 0.45]; Erlang-C queue model -2.86 [-3.71, -2.01]
ChargeTrust prediction MAE (predicted vs actual minutes): 3.35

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
