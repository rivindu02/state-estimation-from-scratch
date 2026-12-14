"""Extended Kalman filter: replace each curve by its tangent line (Jacobian)."""
import numpy as np

from .models import CLUTTER_PROB, OUTLIER_GATE, associate, motion, motion_jacobians, wrap

GATE_RELEASE = 4  # updates (2 s) of rejecting most readings before the reset
RESET_COV = np.diag([2.0, 2.0, np.deg2rad(60)]) ** 2  # added to P on reset: m, m, rad


def per_reading(world, y, S_full, k):
    """Split a stacked innovation into readings: (innovations (k, c), covariances (k, c, c))."""
    c = world.channels
    blocks = np.stack([S_full[i * c:(i + 1) * c, i * c:(i + 1) * c] for i in range(k)])
    return y.reshape(k, c), blocks


def drop_outliers(world, y, S_full, k):
    """Indices of readings whose own innovation is plausible (per-reading chi-square gate)."""
    d, blocks = per_reading(world, y, S_full, k)
    m2 = np.einsum("ki,kij,kj->k", d, np.linalg.inv(blocks), d)
    return np.flatnonzero(m2 < OUTLIER_GATE[world.channels])


def robust_loglik(world, y, S_full, k, n_unmatched):
    """How well this estimate explains the readings, each one either real or junk.

    Used to weigh hypotheses against each other, so it scores every reading, also
    those the gate throws away. Otherwise a wrong hypothesis could win by calling
    every reading junk.
    """
    junk = np.log(CLUTTER_PROB) + world.clutter_logpdf()
    if k == 0:
        return n_unmatched * junk
    d, blocks = per_reading(world, y, S_full, k)
    real = np.log1p(-CLUTTER_PROB) + world.gaussian_logpdf(d, blocks)
    return float(np.logaddexp(real, junk).sum() + n_unmatched * junk)


class EKF:
    def __init__(self, prior, world, rng=None, robust=True):
        self.x, self.P, self.world, self.robust = prior.mean.copy(), prior.cov.copy(), world, robust
        self.rejected_streak = 0  # updates in a row where the gate threw away most readings

    def predict(self, u):
        F, G = motion_jacobians(self.x, u, self.world.dt)
        self.x = motion(self.x, u, self.world.dt)
        self.P = F @ self.P @ F.T + G @ np.diag(self.world.control_sigma(u) ** 2) @ G.T

    def update(self, z, ids=None):
        """Correct the estimate. Returns how well the prior estimate explained the readings."""
        world, lm, n = self.world, self.world.landmarks, len(z)
        z_all, ids_all = z.copy(), ids
        if n == 0:
            return 0.0
        if ids is None:
            H = world.measure_jacobian(self.x, lm)
            S = H @ self.P @ H.transpose(0, 2, 1) + world.R
            keep, ids = associate(world, z, world.measure(self.x, lm), S)
            z = z[keep]
            if len(z) == 0:
                return robust_loglik(world, None, None, 0, n)
        H, y, S, R = self._stack(z, ids)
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
                H, y, S, R = self._stack(z, ids)
        if len(z) == 0:
            return loglik
        K = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + K @ y
        self.x[2] = wrap(self.x[2])
        A = np.eye(3) - K @ H  # Joseph form keeps P symmetric and positive
        self.P = A @ self.P @ A.T + K @ R @ K.T
        return loglik

    def _stack(self, z, ids):
        """All K readings as one long measurement."""
        world, lm = self.world, self.world.landmarks[ids]
        H = world.measure_jacobian(self.x, lm).reshape(-1, 3)
        R = np.kron(np.eye(len(z)), world.R)
        y = world.innovation(z, world.measure(self.x, lm)).ravel()
        return H, y, H @ self.P @ H.T + R, R

    def estimate(self):
        return self.x.copy(), self.P.copy()
