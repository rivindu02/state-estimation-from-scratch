"""Simulator and the test scenarios.

`make_run(scenario, seed)` returns one recorded drive. All filters replay the same
recording, so differences in the results come from the filters only.
"""
from dataclasses import dataclass, replace

import numpy as np

from .models import Prior, World, motion, wrap

UPDATE_EVERY = 5  # landmark readings at 2 Hz, odometry at 10 Hz


@dataclass
class Run:
    world: World
    prior: Prior
    truth: np.ndarray    # (T+1, 3)
    odometry: np.ndarray  # (T, 2) noisy [v, omega]
    readings: list       # per step: None, or (z, ids); ids is None for anonymous landmarks


def drive(start, waypoints, dt, steps, speed=1.0):
    """Steer through the waypoints in a loop. Returns true controls and true poses."""
    x, k = np.array(start, float), 0
    controls, poses = [], [x]
    for _ in range(steps):
        to = waypoints[k] - x[:2]
        if np.hypot(*to) < 0.7:
            k = (k + 1) % len(waypoints)
            to = waypoints[k] - x[:2]
        err = wrap(np.arctan2(to[1], to[0]) - x[2])
        u = np.array([speed * max(0.2, np.cos(err)), np.clip(2 * err, -1.2, 1.2)])
        x = motion(x, u, dt)
        controls.append(u)
        poses.append(x)
    return np.array(controls), np.array(poses)


@dataclass
class Faults:
    """Ways the real world can differ from what the filters assume."""

    speed_scale: float = 1.0      # odometry reports speed times this (wrong wheel radius)
    turn_bias: float = 0.0        # rad/s added to reported turn rate (gyro bias)
    junk_rate: float = 0.0        # share of readings replaced by random values (multipath)
    noise_belief: float = 1.0     # filters think all noise is this times the real noise


def record(world, prior, start, waypoints, steps, rng, faults=Faults()):
    controls, truth = drive(start, waypoints, world.dt, steps)
    # Noise std is computed from the true control here and from the noisy one in
    # the filters. The gap is small.
    odometry = controls + rng.standard_normal(controls.shape) * world.control_sigma(controls)
    odometry = odometry * [faults.speed_scale, 1] + [0, faults.turn_bias]
    readings = []
    for t in range(1, steps + 1):
        if t % UPDATE_EVERY:
            readings.append(None)
            continue
        z = world.measure(truth[t], world.landmarks)
        ids = np.arange(len(z)) if world.sensor == "position" else np.flatnonzero(z[:, 0] < world.sensor_range)
        z = z[ids] + rng.standard_normal((len(ids), world.channels)) * world.sigma
        junk = rng.random(len(z)) < faults.junk_rate
        z[junk] = world.sample_clutter(rng, junk.sum())
        readings.append((z, ids if world.known_ids else None))
    # The filters get their own copy of the world, which may hold wrong noise levels.
    return Run(replace(world, noise_scale=faults.noise_belief), prior, truth, odometry, readings)


# --- open yard: every landmark has a known identity (like a tag) -------------------------
YARD = World(
    landmarks=np.array([[-8, -5], [-7, 6], [-1, -8], [0, 3], [2, 9], [7, -6], [9, 4], [4, -1]], float),
    bounds=(-11, 11, -10, 11),
)
# Same yard with three BLE-style beacons: distance only, noisy, heard everywhere.
BLE_YARD = World(
    landmarks=np.array([[-9, -7], [9, -6], [0, 9]], float),
    bounds=YARD.bounds,
    sensor_range=40.0,
    sigma_range=0.5,
    sensor="range",
)
# Same yard with a GPS-like fix of x and y (no heading). One dummy landmark keeps the
# reading format the same as for landmarks.
GPS_YARD = World(landmarks=np.zeros((1, 2)), bounds=YARD.bounds, sensor="position")
YARD_ROUTE = np.array([[6, 3], [6, -3], [0, 0], [-6, 4], [-6, -3], [0, 0]], float)
YARD_START = np.array([0.0, 0.0, 0.5])

# --- symmetric building: pillars look identical and the layout maps onto itself after a
# half turn. One extra pillar in the east wing breaks the symmetry. ------------------------
_HALF = np.array([[-11, 4.5], [-9, -5], [-5.5, 5], [-4, -2], [-1.5, 4]], float)
ODD_PILLAR = np.array([8.0, 1.0])
BUILDING = World(
    landmarks=np.vstack([_HALF, -_HALF, ODD_PILLAR]),
    bounds=(-12, 12, -6, 6),
    sensor_range=6.0,
    known_ids=False,
)
BUILDING_ROUTE = np.array([[-4, 1.5], [-8, 2], [-8, -2.5], [-3, 1], [4, -1], [9, -3], [5, 2.5]], float)
BUILDING_START = np.array([-9.0, -2.0, 0.8])


def _normal(rng, s_pos, s_heading_deg):
    """Start error drawn from the same Gaussian that the filters are told about."""
    std = np.array([s_pos, s_pos, np.deg2rad(s_heading_deg)])
    mean = YARD_START + rng.standard_normal(3) * std
    mean[2] = wrap(mean[2])
    return Prior(mean, np.diag(std**2))


def _overconfident(rng):
    """Told 'within 0.3 m and 5 deg', but the truth is 3 m and 60 deg away."""
    a = rng.uniform(-np.pi, np.pi)
    err = np.array([3 * np.cos(a), 3 * np.sin(a), np.deg2rad(60) * rng.choice([-1, 1])])
    return Prior(YARD_START + err, np.diag([0.3, 0.3, np.deg2rad(5)]) ** 2)


SCENARIOS = {
    "normal": "Good start (0.3 m, 5°), landmarks with known identity",
    "wrong_start": "Poor start (2 m, 60°) and the filter is told it is poor",
    "wrong_start_ble": "Same poor start, but only three range-only beacons",
    "overconfident": "Start wrong by 3 m and 60°, filter is told 0.3 m and 5°",
    "symmetric": "Unknown start in a building with identical pillars",
    "gps": "Poor start (2 m, 60°), GPS fixes with 1.5 m noise and no heading",
    "biased_odometry": "Good start, beacons; odometry reads speed 10% low, turn rate off by 0.05 rad/s",
    "junk_readings": "Good start, beacons; 15% of readings are random junk",
    "wrong_noise": "Good start, beacons; filters think noise is 3 times smaller than it is",
}

FAULTS = {
    "biased_odometry": Faults(speed_scale=0.9, turn_bias=0.05),
    "junk_readings": Faults(junk_rate=0.15),
    "wrong_noise": Faults(noise_belief=1 / 3),
}


def make_run(scenario, seed, heading_sigma_deg=None, junk_rate=None, steps=600):
    rng = np.random.default_rng([seed, list(SCENARIOS).index(scenario)])
    if scenario == "symmetric":
        prior = Prior.uniform(BUILDING.bounds)
        return record(BUILDING, prior, BUILDING_START, BUILDING_ROUTE, steps, rng)
    faults = FAULTS.get(scenario, Faults())
    if junk_rate is not None:
        faults = replace(faults, junk_rate=junk_rate)
    if scenario in ("wrong_start", "wrong_start_ble", "gps"):
        prior = _normal(rng, 2.0, 60 if heading_sigma_deg is None else heading_sigma_deg)
    elif scenario == "overconfident":
        prior = _overconfident(rng)
    else:
        prior = _normal(rng, 0.3, 5)
    yard = {"wrong_start_ble": BLE_YARD, "gps": GPS_YARD}.get(scenario, BLE_YARD if scenario in FAULTS else YARD)
    return record(yard, prior, YARD_START, YARD_ROUTE, steps, rng, faults)
