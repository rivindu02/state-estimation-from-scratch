"""Replay a recording through a filter and score the result."""
from time import perf_counter

import numpy as np

from .models import motion, wrap

CHI2_95_3DOF = 7.815
LOST_ERROR = 1.0   # m, mean position error over the final window
FINAL_WINDOW = 100  # steps = 10 s


def replay(filt, run):
    """Feed every recorded step to the filter. Returns estimates, covariances, seconds per step."""
    est, cov = [], []
    x, P = filt.estimate()
    est.append(x), cov.append(P)
    seconds = []
    for u, reading in zip(run.odometry, run.readings):
        t0 = perf_counter()
        filt.predict(u)
        if reading is not None:
            filt.update(*reading)
        x, P = filt.estimate()
        seconds.append(perf_counter() - t0)
        est.append(x), cov.append(P)
    return np.array(est), np.array(cov), np.array(seconds)


def dead_reckoning(run):
    """Odometry only, from the true start: shows drift without any correction."""
    x = [run.truth[0]]
    for u in run.odometry:
        x.append(motion(x[-1], u, run.world.dt))
    return np.array(x)


def pose_error(est, truth):
    d = est - truth
    d[..., 2] = wrap(d[..., 2])
    return d


def nees(err, cov):
    """Squared error in units of claimed uncertainty. Expected value is 3 for an honest filter."""
    cov = cov + 1e-12 * np.eye(3)  # a collapsed particle cloud has zero covariance
    return np.einsum("ti,ti->t", err, np.linalg.solve(cov, err[..., None])[..., 0])


def score(est, cov, run):
    err = pose_error(est, run.truth)
    pos = np.hypot(err[:, 0], err[:, 1])
    n = nees(err, cov)
    return {
        "pos_error": pos,
        "nees": n,
        "rmse": float(np.sqrt(np.mean(pos**2))),
        "final_rmse": float(np.sqrt(np.mean(pos[-FINAL_WINDOW:] ** 2))),
        "lost": bool(pos[-FINAL_WINDOW:].mean() > LOST_ERROR),
        "coverage": float(np.mean(n < CHI2_95_3DOF)),
    }
