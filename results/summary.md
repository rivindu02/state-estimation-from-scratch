# Results (100 runs per scenario, 60 s each)

All filters run with junk handling on (outlier gate, or junk model in the PF).

- RMSE: position error, median over runs. *Final* is the last 10 s.
- Lost: share of runs with mean error above 1 m in the last 10 s.
- Coverage: share of time the truth lies inside the claimed 95% region. Ideal 95%.
- NEES: median over all steps of all runs. Ideal 2.37 (median of chi-square, 3 dof).
- Time: one 0.1 s step on one CPU core, mean and worst.

## `normal`: Good start (0.3 m, 5°), landmarks with known identity

| Filter | RMSE (m) | Final RMSE (m) | Lost | Coverage | NEES | Mean step (ms) | Worst step (ms) |
|---|---|---|---|---|---|---|---|
| EKF | 0.08 | 0.06 | 0% | 95% | 2.33 | 0.04 | 0.5 |
| UKF | 0.08 | 0.06 | 0% | 95% | 2.33 | 0.07 | 0.3 |
| PF | 0.08 | 0.06 | 0% | 94% | 2.4 | 0.36 | 19.3 |
| MHEKF | 0.08 | 0.06 | 0% | 95% | 2.33 | 0.13 | 0.5 |

## `wrong_start`: Poor start (2 m, 60°) and the filter is told it is poor

| Filter | RMSE (m) | Final RMSE (m) | Lost | Coverage | NEES | Mean step (ms) | Worst step (ms) |
|---|---|---|---|---|---|---|---|
| EKF | 0.24 | 0.06 | 1% | 91% | 2.53 | 0.04 | 0.2 |
| UKF | 0.23 | 0.06 | 0% | 94% | 2.43 | 0.10 | 0.7 |
| PF | 0.22 | 0.06 | 0% | 94% | 2.47 | 0.50 | 51.0 |
| MHEKF | 0.23 | 0.06 | 0% | 93% | 2.49 | 0.13 | 4.3 |

## `wrong_start_ble`: Same poor start, but only three range-only beacons

| Filter | RMSE (m) | Final RMSE (m) | Lost | Coverage | NEES | Mean step (ms) | Worst step (ms) |
|---|---|---|---|---|---|---|---|
| EKF | 0.33 | 0.18 | 0% | 93% | 2.43 | 0.08 | 3.6 |
| UKF | 0.33 | 0.18 | 0% | 95% | 2.38 | 0.12 | 0.4 |
| PF | 0.32 | 0.18 | 0% | 95% | 2.36 | 0.48 | 37.2 |
| MHEKF | 0.32 | 0.18 | 0% | 96% | 2.32 | 0.10 | 1.6 |

## `overconfident`: Start wrong by 3 m and 60°, filter is told 0.3 m and 5°

| Filter | RMSE (m) | Final RMSE (m) | Lost | Coverage | NEES | Mean step (ms) | Worst step (ms) |
|---|---|---|---|---|---|---|---|
| EKF | 0.78 | 0.06 | 0% | 86% | 2.66 | 0.05 | 0.3 |
| UKF | 0.74 | 0.06 | 0% | 89% | 2.58 | 0.09 | 0.4 |
| PF | 2.34 | 0.06 | 0% | 73% | 3.39 | 1.79 | 76.2 |
| MHEKF | 0.78 | 0.06 | 0% | 86% | 2.66 | 0.07 | 0.3 |

## `symmetric`: Unknown start in a building with identical pillars

| Filter | RMSE (m) | Final RMSE (m) | Lost | Coverage | NEES | Mean step (ms) | Worst step (ms) |
|---|---|---|---|---|---|---|---|
| EKF | 7.19 | 6.93 | 100% | 1% | 4.67e+03 | 0.04 | 0.3 |
| UKF | 12.70 | 12.72 | 100% | 1% | 1.7e+04 | 0.08 | 0.6 |
| PF | 4.65 | 0.08 | 23% | 68% | 3.74 | 2.36 | 786.5 |
| MHEKF | 4.12 | 0.07 | 0% | 90% | 2.6 | 0.40 | 98.1 |

## `gps`: Poor start (2 m, 60°), GPS fixes with 1.5 m noise and no heading

| Filter | RMSE (m) | Final RMSE (m) | Lost | Coverage | NEES | Mean step (ms) | Worst step (ms) |
|---|---|---|---|---|---|---|---|
| EKF | 0.69 | 0.40 | 0% | 87% | 2.82 | 0.04 | 0.2 |
| UKF | 0.68 | 0.40 | 0% | 91% | 2.59 | 0.07 | 0.2 |
| PF | 0.64 | 0.40 | 0% | 91% | 2.44 | 0.42 | 16.4 |
| MHEKF | 0.65 | 0.40 | 0% | 92% | 2.47 | 0.10 | 1.1 |

## `biased_odometry`: Good start, beacons; odometry reads speed 10% low, turn rate off by 0.05 rad/s

| Filter | RMSE (m) | Final RMSE (m) | Lost | Coverage | NEES | Mean step (ms) | Worst step (ms) |
|---|---|---|---|---|---|---|---|
| EKF | 0.85 | 0.95 | 31% | 6% | 65.6 | 0.03 | 0.2 |
| UKF | 0.85 | 0.95 | 31% | 6% | 65.4 | 0.06 | 0.2 |
| PF | 2.02 | 2.83 | 99% | 15% | 120 | 0.50 | 17.3 |
| MHEKF | 0.85 | 0.95 | 31% | 6% | 65.6 | 0.06 | 0.3 |

## `junk_readings`: Good start, beacons; 15% of readings are random junk

| Filter | RMSE (m) | Final RMSE (m) | Lost | Coverage | NEES | Mean step (ms) | Worst step (ms) |
|---|---|---|---|---|---|---|---|
| EKF | 0.22 | 0.19 | 0% | 94% | 2.46 | 0.04 | 0.2 |
| UKF | 0.22 | 0.19 | 0% | 94% | 2.45 | 0.07 | 0.2 |
| PF | 0.22 | 0.19 | 0% | 95% | 2.42 | 0.35 | 17.3 |
| MHEKF | 0.22 | 0.19 | 0% | 94% | 2.46 | 0.07 | 0.3 |

## `wrong_noise`: Good start, beacons; filters think noise is 3 times smaller than it is

| Filter | RMSE (m) | Final RMSE (m) | Lost | Coverage | NEES | Mean step (ms) | Worst step (ms) |
|---|---|---|---|---|---|---|---|
| EKF | 0.37 | 0.35 | 1% | 8% | 44.5 | 0.04 | 0.2 |
| UKF | 0.38 | 0.35 | 2% | 8% | 45 | 0.07 | 0.2 |
| PF | 0.36 | 0.30 | 1% | 10% | 46.8 | 0.30 | 31.7 |
| MHEKF | 0.37 | 0.35 | 1% | 8% | 44.5 | 0.07 | 0.3 |

## Junk handling on or off

Share of runs lost, with junk handling on / off. It saves the filters from junk
readings but makes them ignore readings that are right while the filter is wrong.

| Scenario | EKF | UKF | PF | MHEKF |
|---|---|---|---|---|
| `junk_readings` | 0% / 88% | 0% / 88% | 0% / 100% | 0% / 88% |
| `biased_odometry` | 31% / 9% | 31% / 9% | 99% / 1% | 31% / 9% |
| `overconfident` | 0% / 0% | 0% / 0% | 0% / 0% | 0% / 0% |
| `wrong_noise` | 1% / 0% | 2% / 0% | 1% / 0% | 1% / 0% |
