"""Robot motion and sensor models shared by the simulator and all three filters.

State   x = [px, py, theta]
Control u = [v, omega]           forward speed and turn rate from wheel odometry
Reading z = [range, bearing] to one landmark, [range] to a beacon, or [x, y] from GPS

Every function broadcasts over leading axes, so one call handles one state
(EKF), seven sigma points (UKF) or 50 000 particles (PF).
"""
from dataclasses import dataclass, field

import numpy as np


def wrap(a):
    """Map an angle to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def circular_mean(a, w):
    """Weighted mean of angles over the first axis."""
    return np.arctan2(np.tensordot(w, np.sin(a), 1), np.tensordot(w, np.cos(a), 1))


CLUTTER_PROB = 0.05  # robust filters assume this share of readings may be junk


@dataclass
class World:
    """Map, sensor and noise levels. The filters know all of this; they do not know the pose.

    sensor: "range_bearing" (landmarks, like tags or a lidar feature)
            "range"         (BLE-style beacons, distance only)
            "position"      (GPS-like fix of x and y; the map has one dummy landmark)
    noise_scale: how the filter's belief about all noise compares with the truth.
            1 is correct, below 1 is overconfident. The simulator always uses 1.
    """

    landmarks: np.ndarray                 # (M, 2)
    bounds: tuple                         # xmin, xmax, ymin, ymax
    dt: float = 0.1
    sensor_range: float = 8.0
    sigma_range: float = 0.2              # m
    sigma_bearing: float = np.deg2rad(3)  # rad
    sigma_position: float = 1.5           # m, GPS
    known_ids: bool = True                # False: every landmark looks the same
    sensor: str = "range_bearing"
    noise_scale: float = 1.0
    sigma: np.ndarray = field(init=False)
    R: np.ndarray = field(init=False)

    def __post_init__(self):
        if self.sensor not in ("range_bearing", "range", "position"):
            raise ValueError(f"unknown sensor {self.sensor!r}")
        if self.sensor == "position":
            sigma = np.array([self.sigma_position] * 2)
        else:
            sigma = np.array([self.sigma_range, self.sigma_bearing])[: self.channels]
        self.sigma = sigma * self.noise_scale
        self.R = np.diag(self.sigma**2)

    @property
    def channels(self):
        return 1 if self.sensor == "range" else 2

    def control_sigma(self, u):
        return control_sigma(u) * self.noise_scale

    def measure(self, x, landmarks):
        if self.sensor == "position":
            return np.broadcast_to(x[..., None, :2], x.shape[:-1] + (len(landmarks), 2)).copy()
        return measure(x, landmarks)[..., : self.channels]

    def measure_jacobian(self, x, landmarks):
        if self.sensor == "position":
            return np.broadcast_to(np.eye(3)[:2], (len(landmarks), 2, 3)).copy()
        return measure_jacobian(x, landmarks)[:, : self.channels]

    def innovation(self, z, z_hat):
        """z - z_hat, with any bearing wrapped."""
        d = z - z_hat
        if self.sensor == "range_bearing":
            d[..., 1] = wrap(d[..., 1])
        return d

    def clutter_logpdf(self):
        """Log density of one junk reading: uniform over everything the sensor can report."""
        if self.sensor == "position":
            x0, x1, y0, y1 = self.bounds
            return -np.log((x1 - x0) * (y1 - y0))
        return -np.log(self.sensor_range) - (np.log(2 * np.pi) if self.sensor == "range_bearing" else 0)

    def sample_clutter(self, rng, n):
        if self.sensor == "position":
            x0, x1, y0, y1 = self.bounds
            return rng.uniform([x0, y0], [x1, y1], (n, 2))
        z = np.column_stack([rng.uniform(0, self.sensor_range, n), rng.uniform(-np.pi, np.pi, n)])
        return z[:, : self.channels]

    def gaussian_logpdf(self, d, S):
        """log N(d; 0, S) over the last axis; d (..., k), S (..., k, k)."""
        k = d.shape[-1]
        m2 = np.einsum("...i,...ij,...j->...", d, np.linalg.inv(S), d)
        return -0.5 * (m2 + np.linalg.slogdet(S)[1] + k * np.log(2 * np.pi))


@dataclass
class Prior:
    """What every filter is told about the start pose.

    `box` (xmin, xmax, ymin, ymax) means "anywhere in the building, any heading".
    The Gaussian filters then use `mean` and `cov`, which hold the same first two
    moments as that uniform distribution.
    """

    mean: np.ndarray
    cov: np.ndarray
    box: tuple | None = None

    @classmethod
    def uniform(cls, box):
        x0, x1, y0, y1 = box
        mean = np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0.0])
        cov = np.diag([(x1 - x0) ** 2, (y1 - y0) ** 2, (2 * np.pi) ** 2]) / 12
        return cls(mean, cov, box)


def control_sigma(u):
    """Odometry noise grows with speed. Returns the std of [v, omega]."""
    return np.array([0.05, 0.02]) + 0.1 * np.abs(u)


def motion(x, u, dt):
    """Midpoint integration of the unicycle model."""
    v, w = u[..., 0], u[..., 1]
    mid = x[..., 2] + 0.5 * w * dt
    return np.stack(
        [
            x[..., 0] + v * dt * np.cos(mid),
            x[..., 1] + v * dt * np.sin(mid),
            wrap(x[..., 2] + w * dt),
        ],
        axis=-1,
    )


def motion_jacobians(x, u, dt):
    """d motion / d state (3x3) and d motion / d control (3x2)."""
    v, w = u
    mid = x[2] + 0.5 * w * dt
    c, s = np.cos(mid), np.sin(mid)
    F = np.array([[1, 0, -v * dt * s], [0, 1, v * dt * c], [0, 0, 1]])
    G = np.array([[dt * c, -0.5 * v * dt**2 * s], [dt * s, 0.5 * v * dt**2 * c], [0, dt]])
    return F, G


def measure(x, landmarks):
    """Expected readings: x (..., 3) and landmarks (M, 2) give (..., M, 2)."""
    dx = landmarks[:, 0] - x[..., 0, None]
    dy = landmarks[:, 1] - x[..., 1, None]
    return np.stack([np.hypot(dx, dy), wrap(np.arctan2(dy, dx) - x[..., 2, None])], axis=-1)


def measure_jacobian(x, landmarks):
    """d measure / d state, shape (M, 2, 3)."""
    dx, dy = landmarks[:, 0] - x[0], landmarks[:, 1] - x[1]
    q = np.maximum(dx**2 + dy**2, 1e-9)
    r = np.sqrt(q)
    zero, one = np.zeros_like(r), np.ones_like(r)
    return np.stack(
        [np.stack([-dx / r, -dy / r, zero], -1), np.stack([dy / q, -dx / q, -one], -1)], axis=1
    )


GATE = 9.21  # 99% chi-square bound, 2 degrees of freedom
# A reading this far out (99.9% bound) is treated as junk by robust filters.
OUTLIER_GATE = {1: 10.83, 2: 13.82}


def associate(world, z, z_hat, S):
    """Match anonymous readings to landmarks by maximum likelihood.

    z (K, 2), z_hat (M, 2), S (M, 2, 2). Returns (kept reading rows, landmark ids).
    A Gaussian filter must commit to one match per reading. That commitment is
    what breaks it in a symmetric building.
    """
    d = world.innovation(z[:, None], z_hat[None])
    m2 = np.einsum("kmi,mij,kmj->km", d, np.linalg.inv(S), d)
    ids = np.argmin(m2 + np.log(np.linalg.det(S)), axis=1)
    keep = np.flatnonzero(m2[np.arange(len(z)), ids] < GATE)
    return keep, ids[keep]
