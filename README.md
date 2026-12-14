# State estimation from scratch

Four filters for 2D robot localization, written in NumPy without a filter library:
extended Kalman filter (EKF), unscented Kalman filter (UKF), particle filter (PF), and
multi-hypothesis EKF (MHEKF, a weighted set of EKFs). Every filter replays the same simulated
drives, so differences come from the filters only.

![Symmetric building: four filters on the same drive](results/symmetric.gif)

*Unknown start in a building whose pillars look identical. Green dots are PF particles, yellow
ellipses are MHEKF hypotheses, the black ring is the true robot. EKF (blue) and UKF (red) pick
one wrong guess and stay lost. [MP4](results/symmetric.mp4)*

    uv venv && uv pip install -r requirements.txt
    .venv/bin/python -m pytest
    .venv/bin/python experiments/run.py     # 100 runs per scenario, 5 to 15 minutes

Full tables are in `results/summary.md`; figures are beside it. To make the animations:
`.venv/bin/python experiments/animate.py --scenario symmetric`.

## Which filter to use

```mermaid
flowchart TD
    A{Is the start position known,<br/>even roughly?} -->|yes| B{Can the start heading be<br/>more than about 90° off?}
    A -->|"no, or the building looks<br/>the same in several places"| M[MHEKF<br/>PF only with 150k+ particles]
    B -->|no| E[EKF<br/>cheapest, as accurate as the others]
    B -->|yes| M2[MHEKF or PF<br/>EKF and UKF become overconfident]
    E --> J{Do sensors give junk readings?}
    M2 --> J
    M --> J
    J -->|yes| G[Keep junk handling on]
    J -->|no, but odometry may be biased| H[Turn junk handling off,<br/>or estimate the bias]
```

| Situation | Use | Evidence from the simulation (100 runs each) |
|---|---|---|
| Start roughly known | EKF | All four reach 0.08 m. EKF takes 0.04 ms per step, PF 0.36 ms |
| Poor start, range-only beacons | MHEKF | At 180° heading uncertainty the claimed 95% region holds the truth 96% (MHEKF), 95% (PF), 90% (EKF), 85% (UKF) of the time |
| Unknown start, identical landmarks | MHEKF | Ends at the true position in 100% of runs, PF 77%, EKF and UKF 0% |
| GPS only | any | All four end at 0.40 m; GPS is linear, so the filters differ only in how they learn the heading |

![Position error over time, all scenarios](results/error_over_time.png)

*Median position error of 100 runs per scenario (line) and the middle 50% of runs (band).*

What surprised me:

- **EKF did not diverge** from a wrong start in any scenario. It became overconfident instead.
- **UKF was not more accurate than EKF** anywhere. With very uncertain start heading it was the least honest.
- **MHEKF beat the PF** in the symmetric building. Its slowest step is 98 ms against the PF's 787 ms.
- **The PF needs many particles** for an unknown start: 43% success with 5,000, 77% with 150,000.

![What each filter believes in the symmetric building](results/symmetric_belief.png)

![Heading-uncertainty and particle-count sweeps](results/sweeps.png)

*Left: with range-only beacons, how often the truth is inside each filter's claimed 95% region
as the start heading gets more uncertain. Right: PF success against particle count.*

## Junk handling is a trade-off

EKF, UKF and MHEKF throw out readings that are too far from what they expect. The PF treats
every reading as possibly junk. When most readings are rejected for 2 s, the filters widen
their uncertainty and try again, so a filter that started in the wrong place can recover.

Share of runs lost, junk handling on / off:

| Scenario | EKF | UKF | PF | MHEKF |
|---|---|---|---|---|
| 15% junk readings | 0% / 88% | 0% / 88% | 0% / 100% | 0% / 88% |
| Odometry biased (speed 10% low, turn 0.05 rad/s) | 31% / 9% | 31% / 9% | 99% / 1% | 31% / 9% |
| Confident but wrong start | 0% / 0% | 0% / 0% | 0% / 0% | 0% / 0% |

Under biased odometry, correct readings drift far from the estimate and look like junk. Neither
setting fixes bias properly; the real fix is to add the bias to the state and estimate it.
When the filter assumes noise 3 times smaller than it is, all four stay on track but claim far
too little uncertainty (the truth is inside their 95% region only 8 to 10% of the time).

![Recovery from a confident but wrong start](results/overconfident.gif)

*Told it is within 0.3 m and 5°, but really 3 m and 60° off. Every filter first rejects the
readings, then widens its uncertainty and recovers. [MP4](results/overconfident.mp4)*

![Error compared with claimed uncertainty](results/consistency.png)

*NEES: squared error divided by claimed uncertainty. Below the dotted line means the filter is
honest about its error.*

![One drive per scenario](results/trajectories.png)

*One recorded drive per scenario. The dotted line is odometry alone, which drifts.*

## Watch it in RViz

    ros/run.sh --scenario symmetric            # enters the devbox distrobox by itself
    ros/run.sh --scenario wrong_start_ble --speed 2 --loop

Black is the true robot, blue EKF, red UKF, green PF, yellow MHEKF. Each filter publishes
`/<name>/pose` (`PoseWithCovarianceStamped`) and `/<name>/path`; the PF also publishes
`/pf/particles`. Close RViz or press Ctrl-C to stop. RViz runs through XWayland, because its
renderer fails on native Wayland.

Scenarios: `normal`, `wrong_start`, `wrong_start_ble`, `overconfident`, `symmetric`, `gps`,
`biased_odometry`, `junk_readings`, `wrong_noise`.

## Limits

- Simulation only. Sensor noise is Gaussian except in the fault scenarios.
- The building has no walls that block the sensor, and all runs in a scenario follow the same route.
- Step times are from one laptop core. Its power mode changed during the last run, so compare ratios.
- MHEKF starts with 576 hypotheses for an unknown start; a larger building needs more.

## Layout

- `estimation/`: models, the four filters, simulator, scoring
- `experiments/`: Monte Carlo runs, plots, animations
- `ros/`: ROS 2 Humble replay node, RViz layout, launcher
- `tests/`: Jacobians, sigma points, resampling, filter agreement, GPS, gating, recovery, consistency
