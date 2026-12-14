"""Multi-hypothesis EKF: a weighted set of EKFs, one per place the robot might be.

Each EKF is cheap and local. The weights do what the particle filter does: an EKF
whose predicted readings keep failing loses weight and is dropped. With a few
dozen EKFs this can hold "room A or room B" like a particle filter.
"""
import numpy as np

from .ekf import EKF
from .models import Prior, circular_mean, wrap

GRID_SPACING = 2.0          # m between start hypotheses when the start is unknown
HEADINGS = 8                # start headings per grid point
SPLIT_HEADING_ABOVE = np.deg2rad(20)  # a Gaussian start wider than this is split
PRUNE_BELOW = np.log(1e-6)  # drop hypotheses this much less likely than the best
MAX_HYPOTHESES = 64
MERGE_POS, MERGE_HEADING = 0.3, np.deg2rad(5)


def initial_hypotheses(prior):
    """Cover the prior with Gaussians. Returns a list of (log weight, Prior)."""
    if prior.box is not None:
        x0, x1, y0, y1 = prior.box
        xs = np.arange(x0 + GRID_SPACING / 2, x1, GRID_SPACING)
        ys = np.arange(y0 + GRID_SPACING / 2, y1, GRID_SPACING)
        hs = np.linspace(-np.pi, np.pi, HEADINGS, endpoint=False)
        cov = np.diag([(GRID_SPACING / 2) ** 2] * 2 + [(np.pi / HEADINGS) ** 2])
        return [(0.0, Prior(np.array([x, y, h]), cov)) for x in xs for y in ys for h in hs]
    s = np.sqrt(prior.cov[2, 2])
    if s <= SPLIT_HEADING_ABOVE:
        return [(0.0, prior)]
    if 6 * s >= 2 * np.pi:
        offsets = np.linspace(-np.pi, np.pi, HEADINGS, endpoint=False)
    else:
        offsets = np.linspace(-3 * s, 3 * s, HEADINGS)
    step = offsets[1] - offsets[0]
    out = []
    for o in offsets:
        cov = prior.cov.copy()
        cov[2, :2] = cov[:2, 2] = 0  # heading split; position spread stays as it was
        cov[2, 2] = (step / 2) ** 2
        mean = prior.mean + [0, 0, o]
        mean[2] = wrap(mean[2])
        out.append((-0.5 * (o / s) ** 2, Prior(mean, cov)))
    return out


class MultiEKF:
    def __init__(self, prior, world, rng=None, robust=True):
        hyps = initial_hypotheses(prior)
        self.filters = [EKF(p, world, robust=robust) for _, p in hyps]
        self.logw = np.array([lw for lw, _ in hyps])
        self.logw -= np.logaddexp.reduce(self.logw)

    def predict(self, u):
        for f in self.filters:
            f.predict(u)

    def update(self, z, ids=None):
        if len(z) == 0:
            return
        self.logw = self.logw + [f.update(z.copy(), ids) for f in self.filters]
        self.logw -= np.logaddexp.reduce(self.logw)
        self._prune()
        self._merge()

    def _prune(self):
        keep = np.flatnonzero(self.logw > self.logw.max() + PRUNE_BELOW)
        keep = keep[np.argsort(-self.logw[keep])][:MAX_HYPOTHESES]
        self.filters = [self.filters[i] for i in keep]
        self.logw = self.logw[keep] - np.logaddexp.reduce(self.logw[keep])

    def _merge(self):
        """Fold hypotheses that have converged onto the same pose into one."""
        x = np.array([f.x for f in self.filters])
        order = np.argsort(-self.logw)
        gone = np.zeros(len(x), bool)
        for i in order:
            if gone[i]:
                continue
            near = (np.hypot(*(x[:, :2] - x[i, :2]).T) < MERGE_POS) & \
                   (np.abs(wrap(x[:, 2] - x[i, 2])) < MERGE_HEADING) & ~gone
            near[i] = False
            if near.any():
                # The heavier one survives with the combined weight; they agree within 0.3 m.
                self.logw[i] = np.logaddexp.reduce(np.r_[self.logw[i], self.logw[near]])
                gone |= near
        if gone.any():
            keep = np.flatnonzero(~gone)
            self.filters = [self.filters[i] for i in keep]
            self.logw = self.logw[keep]

    @property
    def count(self):
        return len(self.filters)

    def estimate(self):
        """Mean and covariance of the whole mixture."""
        w = np.exp(self.logw - self.logw.max())
        w /= w.sum()
        xs = np.array([f.x for f in self.filters])
        mean = np.array([w @ xs[:, 0], w @ xs[:, 1], circular_mean(xs[:, 2], w)])
        d = xs - mean
        d[:, 2] = wrap(d[:, 2])
        cov = np.einsum("h,hij->ij", w, np.array([f.P for f in self.filters])) + (w[:, None] * d).T @ d
        return mean, cov
