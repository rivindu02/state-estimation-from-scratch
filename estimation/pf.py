"""Particle filter: many random guesses, weighted by how well they explain the readings."""
import numpy as np

from .ekf import RESET_COV
from .models import CLUTTER_PROB, circular_mean, motion, wrap

MIN_SURVIVORS = 0.05                             # effective fraction kept per update stage
JITTER = np.array([0.05, 0.05, np.deg2rad(1)])   # added between stages: m, m, rad
FIT_SMOOTHING = 0.2   # weight of the newest update in the running reading-fit average
RECOVER_AFTER = 20    # updates (10 s) before recovery may start; global search needs time first
RECOVER_MARGIN = 5.0  # readings must fit e^5 (about 150) times worse than expected, per reading
RESET_PARTICLES = 20_000  # cloud size right after spreading out


def effective_size(logw):
    """How many equally weighted particles this cloud is worth."""
    w = np.exp(logw - logw.max())
    return w.sum() ** 2 / np.sum(w**2)


def systematic_resample(w, n, rng):
    """Draw n indices with probability w, using one random offset for low variance."""
    c = np.cumsum(w)
    c[-1] = 1.0
    return np.searchsorted(c, (rng.random() + np.arange(n)) / n, side="right").clip(max=len(w) - 1)


def kld_sample_size(particles, n_min, n_max, bins=(0.5, 0.5, np.deg2rad(10)), eps=0.05, z=2.33):
    """Fox's KLD rule: the more space the cloud covers, the more particles it needs."""
    cells = np.floor(particles / bins).astype(np.int64)
    cells -= cells.min(0)
    span = cells.max(0) + 1
    k = len(np.unique((cells[:, 0] * span[1] + cells[:, 1]) * span[2] + cells[:, 2]))
    if k < 2:
        return n_min
    a = 2 / (9 * (k - 1))
    return int(np.clip((k - 1) / (2 * eps) * (1 - a + z * np.sqrt(a)) ** 3, n_min, n_max))


class ParticleFilter:
    """Monte Carlo localization.

    robust:  each reading may be junk with probability CLUTTER_PROB, so one bad
             reading cannot wipe out the particles near the truth.
    recover: when readings keep fitting far worse than they would for a correctly
             placed robot, the cloud is too sure of a wrong place. Spread it out by the
             same amount the EKF widens its covariance, so the readings can pull it back.
             The junk model alone would write those readings off as junk forever.
    """

    def __init__(self, prior, world, rng=None, n_init=None, n_min=1000, robust=True, recover=True):
        if n_init is None:  # "anywhere in the building" needs far more guesses than a rough start
            n_init = 50_000 if prior.box is None else 150_000
        self.rng = np.random.default_rng() if rng is None else rng
        self.world, self.n_max, self.n_min = world, n_init, n_min
        self.robust, self.recover = robust, recover
        if prior.box is not None:
            x0, x1, y0, y1 = prior.box
            self.X = self.rng.uniform([x0, y0, -np.pi], [x1, y1, np.pi], (n_init, 3))
        else:
            self.X = self.rng.multivariate_normal(prior.mean, prior.cov, n_init)
            self.X[:, 2] = wrap(self.X[:, 2])
        self.logw = np.zeros(n_init)
        self._normalise()
        self.fit_gap = 0.0  # running average: expected minus actual log-likelihood per reading
        self.updates = 0
        self.resets = 0  # times the cloud was spread out, for reporting

    def _normalise(self):
        self.logw -= self.logw.max()
        self.w = np.exp(self.logw)
        self.w /= self.w.sum()

    def predict(self, u):
        noise = self.rng.standard_normal((len(self.X), 2)) * self.world.control_sigma(u)
        self.X = motion(self.X, u + noise, self.world.dt)

    def _log_likelihood(self, z, ids):
        """Per particle, the summed log-density of all readings (with normalising constants)."""
        world = self.world
        const = -np.sum(np.log(world.sigma)) - 0.5 * world.channels * np.log(2 * np.pi)
        if ids is not None:
            d = world.innovation(z, world.measure(self.X, world.landmarks[ids])) / world.sigma
            per_reading = const - 0.5 * np.einsum("nki,nki->nk", d, d)
        else:
            # Anonymous reading: average over every landmark it could be. No commitment.
            z_hat = world.measure(self.X, world.landmarks)
            per_reading = np.empty((len(self.X), len(z)))
            for k, reading in enumerate(z):
                d = world.innovation(reading, z_hat) / world.sigma
                per_reading[:, k] = np.logaddexp.reduce(-0.5 * np.einsum("nmi,nmi->nm", d, d), axis=1)
            per_reading += const - np.log(len(world.landmarks))
        if self.robust:
            per_reading = np.logaddexp(np.log1p(-CLUTTER_PROB) + per_reading,
                                       np.log(CLUTTER_PROB) + world.clutter_logpdf())
        return per_reading.sum(axis=1)

    def update(self, z, ids=None):
        """Weight particles by the readings, in several softened stages if needed.

        When the cloud is spread wide, one sharp reading can leave a handful of
        survivors and wipe out a correct hypothesis by bad luck. So apply only the
        fraction of the log-likelihood that keeps `MIN_SURVIVORS` of the cloud
        effective, resample, jitter, and repeat until all of it is used (annealing).
        During normal tracking the first stage uses everything.
        """
        if len(z) == 0:
            return
        ll = self._log_likelihood(z, ids)
        if self._lost(ll, len(z)):
            n = max(len(self.X), min(self.n_max, RESET_PARTICLES))
            self.X = self.X[systematic_resample(self.w, n, self.rng)]
            self.X += self.rng.multivariate_normal(np.zeros(3), RESET_COV, n)
            self.X[:, 2] = wrap(self.X[:, 2])
            self.logw = np.zeros(n)
            self._normalise()
            self.fit_gap = 0.0  # judge the spread cloud afresh
            self.resets += 1
            ll = self._log_likelihood(z, ids)
        left = 1.0
        while True:
            if left < 1.0:
                ll = self._log_likelihood(z, ids)
            frac = self._largest_safe_fraction(ll, left)
            self.logw += frac * ll
            self._normalise()
            left -= frac
            if left <= 0:
                break
            self.X = self.X[systematic_resample(self.w, len(self.X), self.rng)]
            self.X += self.rng.standard_normal(self.X.shape) * JITTER
            self.X[:, 2] = wrap(self.X[:, 2])
            self.logw = np.zeros(len(self.X))
        if effective_size(self.logw) < 0.5 * len(self.X):
            self._resample()

    def _lost(self, ll, n_readings):
        """True when readings have fit far worse than expected for a while."""
        world = self.world
        expected = -np.sum(np.log(world.sigma)) - 0.5 * world.channels * (1 + np.log(2 * np.pi))
        fit = np.logaddexp.reduce(np.log(self.w + 1e-300) + ll) / n_readings
        self.fit_gap += FIT_SMOOTHING * (expected - fit - self.fit_gap)
        self.updates += 1
        return self.recover and self.updates > RECOVER_AFTER and self.fit_gap > RECOVER_MARGIN

    def _largest_safe_fraction(self, ll, left):
        target = MIN_SURVIVORS * len(self.X)
        if effective_size(self.logw + left * ll) >= target:
            return left
        lo, hi = 0.0, left
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if effective_size(self.logw + mid * ll) >= target else (lo, mid)
        return max(lo, left / 50)  # always make progress

    def _resample(self):
        X = self.X[systematic_resample(self.w, len(self.X), self.rng)]
        n = kld_sample_size(X, self.n_min, self.n_max)
        n = max(n, len(X) // 2)  # shrink gradually, copies need time to spread out
        self.X = self.X[systematic_resample(self.w, n, self.rng)]
        self.logw = np.zeros(n)
        self._normalise()

    def estimate(self):
        """Mean and covariance of the cloud. With two clusters the covariance is honestly large."""
        mean = np.array([self.w @ self.X[:, 0], self.w @ self.X[:, 1],
                         circular_mean(self.X[:, 2], self.w)])
        d = self.X - mean
        d[:, 2] = wrap(d[:, 2])
        return mean, (self.w[:, None] * d).T @ d

