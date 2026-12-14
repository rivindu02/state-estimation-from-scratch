"""Unscented Kalman filter: push a few chosen points through the real equations."""
import numpy as np

from .ekf import GATE_RELEASE, RESET_COV, drop_outliers, robust_loglik
from .models import associate, circular_mean, motion, wrap


def sigma_points(mean, cov, alpha=1.0, beta=2.0, kappa=0.0):
    """2n+1 points with the given mean and covariance, plus mean and covariance weights."""
    n = len(mean)
    lam = alpha**2 * (n + kappa) - n
    L = np.linalg.cholesky((n + lam) * cov).T  # rows are the offsets
    pts = np.vstack([mean, mean + L, mean - L])
    wm = np.full(2 * n + 1, 0.5 / (n + lam))
    wc = wm.copy()
    wm[0] = lam / (n + lam)
    wc[0] = wm[0] + 1 - alpha**2 + beta
    return pts, wm, wc


def state_mean(X, wm):
    return np.array([wm @ X[:, 0], wm @ X[:, 1], circular_mean(X[:, 2], wm)])


def state_residual(X, mean):
    d = X - mean
    d[:, 2] = wrap(d[:, 2])
    return d


class UKF:
    def __init__(self, prior, world, rng=None, robust=True):
        self.x, self.P, self.world, self.robust = prior.mean.copy(), prior.cov.copy(), world, robust
        self.rejected_streak = 0  # updates in a row where the gate threw away most readings

    def predict(self, u):
        # Odometry noise enters through the nonlinear motion too, so add it to the
        # state: [px, py, theta, noise_v, noise_omega].
        cov = np.zeros((5, 5))
        cov[:3, :3] = self.P
        cov[3:, 3:] = np.diag(self.world.control_sigma(u) ** 2)
        pts, wm, wc = sigma_points(np.r_[self.x, 0, 0], cov)
        X = motion(pts[:, :3], u + pts[:, 3:], self.world.dt)
        self.x = state_mean(X, wm)
        d = state_residual(X, self.x)
        self.P = (wc[:, None] * d).T @ d

    def update(self, z, ids=None):
        world, lm, n = self.world, self.world.landmarks, len(z)
        z_all, ids_all = z.copy(), ids
        if n == 0:
            return 0.0
        X, wm, wc = sigma_points(self.x, self.P)
        if ids is None:
            z_hat, dz = self._predicted_readings(X, wm, lm)
            S = np.einsum("s,smi,smj->mij", wc, dz, dz) + world.R
            keep, ids = associate(world, z, z_hat, S)
            z = z[keep]
            if len(z) == 0:
                return robust_loglik(world, None, None, 0, n)
        y, dz, S = self._stack(X, wm, wc, z, ids)
        loglik = robust_loglik(world, y, S, len(z), n - len(z))
        if self.robust and len(z):
            keep = drop_outliers(world, y, S, len(z))
            # Rejecting most readings for a while means the estimate is wrong, not the
            # sensor. Then stop gating, or the filter can never come back.
            self.rejected_streak = self.rejected_streak + 1 if 2 * len(keep) < len(z) else 0
            if self.rejected_streak > GATE_RELEASE:
                # Admit the uncertainty: widen it, then use the readings again.
                self.P = self.P + RESET_COV
                self.rejected_streak = 0
                return self.update(z_all, ids_all)
            if len(keep) < len(z):
                z, ids = z[keep], ids[keep]
                y, dz, S = self._stack(X, wm, wc, z, ids)
        if len(z) == 0:
            return loglik
        C = (wc[:, None] * state_residual(X, self.x)).T @ dz
        K = np.linalg.solve(S, C.T).T
        self.x = self.x + K @ y
        self.x[2] = wrap(self.x[2])
        P = self.P - K @ S @ K.T
        self.P = 0.5 * (P + P.T)
        return loglik

    def _stack(self, X, wm, wc, z, ids):
        z_hat, dz = self._predicted_readings(X, wm, self.world.landmarks[ids])
        y = self.world.innovation(z, z_hat).ravel()
        dz = dz.reshape(len(X), -1)
        S = (wc[:, None] * dz).T @ dz + np.kron(np.eye(len(z)), self.world.R)
        return y, dz, S

    def _predicted_readings(self, X, wm, landmarks):
        Z = self.world.measure(X, landmarks)
        z_hat = np.tensordot(wm, Z, 1)
        if self.world.sensor == "range_bearing":
            z_hat[:, 1] = circular_mean(Z[..., 1], wm)
        return z_hat, self.world.innovation(Z, z_hat)

    def estimate(self):
        return self.x.copy(), self.P.copy()
