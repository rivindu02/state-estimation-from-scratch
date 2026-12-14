import numpy as np
import pytest

from estimation import EKF, FILTERS, UKF, MultiEKF, ParticleFilter
from estimation.evaluate import replay, score
from estimation.models import (Prior, World, measure, measure_jacobian, motion,
                               motion_jacobians, wrap)
from estimation.pf import systematic_resample
from estimation.sim import make_run
from estimation.ukf import sigma_points

X = np.array([1.0, -2.0, 3.0])
U = np.array([0.8, -0.6])
LM = np.array([[4.0, 1.0], [-3.0, -2.5]])


def numeric_jacobian(f, x, eps=1e-6):
    world = World(LM, (-5, 5, -5, 5))
    return np.stack([world.innovation(f(x + e), f(x - e)) / (2 * eps) for e in np.eye(len(x)) * eps], -1)


def test_wrap():
    assert np.allclose(wrap(np.array([np.pi, -np.pi, 3 * np.pi, 0.1])), [-np.pi, -np.pi, -np.pi, 0.1])


def test_motion_jacobians_match_finite_differences():
    F, G = motion_jacobians(X, U, 0.1)
    eps = 1e-6
    num = lambda f, x: np.stack([(f(x + e) - f(x - e)) / (2 * eps) for e in np.eye(len(x)) * eps], -1)
    assert np.allclose(F, num(lambda x: motion(x, U, 0.1), X), atol=1e-6)
    assert np.allclose(G, num(lambda u: motion(X, u, 0.1), U), atol=1e-6)


def test_measure_jacobian_matches_finite_differences():
    assert np.allclose(measure_jacobian(X, LM), numeric_jacobian(lambda x: measure(x, LM), X), atol=1e-6)


def test_sigma_points_reproduce_mean_and_covariance():
    A = np.random.default_rng(0).normal(size=(4, 4))
    mean, cov = np.arange(4.0), A @ A.T + np.eye(4)
    pts, wm, wc = sigma_points(mean, cov)
    assert np.allclose(wm @ pts, mean)
    assert np.allclose((wc[:, None] * (pts - mean)).T @ (pts - mean), cov)


def test_systematic_resampling_is_proportional():
    w = np.array([0.1, 0.0, 0.6, 0.3])
    counts = np.bincount(systematic_resample(w, 1000, np.random.default_rng(0)), minlength=4)
    assert np.all(np.abs(counts - 1000 * w) <= 1)


def test_all_filters_agree_when_problem_is_almost_linear():
    """Tiny uncertainty makes every curve a straight line, so EKF, UKF and PF must match."""
    world = World(LM, (-5, 5, -5, 5))
    prior = Prior(X, np.diag([0.05, 0.05, 0.02]) ** 2)
    z = measure(X + [0.03, -0.02, 0.01], LM)
    out = []
    for f in (EKF(prior, world), UKF(prior, world), MultiEKF(prior, world),
              ParticleFilter(prior, world, np.random.default_rng(0), n_init=200_000, n_min=200_000)):
        f.predict(U)
        f.update(z.copy(), np.array([0, 1]))
        out.append(f.estimate())
    for x, P in out[1:]:
        assert np.allclose(x, out[0][0], atol=1e-3)
        assert np.allclose(np.sqrt(np.diag(P)), np.sqrt(np.diag(out[0][1])), rtol=0.03)


@pytest.mark.parametrize("name", FILTERS)
def test_uncertainty_grows_on_predict_and_shrinks_on_update(name):
    run = make_run("normal", 0)
    f = FILTERS[name](run.prior, run.world, np.random.default_rng(0))
    size = lambda: np.trace(f.estimate()[1][:2, :2])
    p0 = size()
    for _ in range(10):
        f.predict(np.array([1.0, 0.0]))
    p1 = size()
    # Readings at the pose the filter expects, so only the uncertainty should change.
    ids = np.arange(len(run.world.landmarks))
    f.update(run.world.measure(f.estimate()[0], run.world.landmarks), ids)
    assert p1 > p0 > size()


@pytest.mark.parametrize("name", FILTERS)
@pytest.mark.parametrize("scenario", ["normal", "wrong_start", "wrong_start_ble", "gps", "junk_readings"])
def test_tracks_and_is_consistent(name, scenario):
    scores = []
    for seed in range(5):
        run = make_run(scenario, seed)
        est, cov, _ = replay(FILTERS[name](run.prior, run.world, np.random.default_rng(seed)), run)
        scores.append(score(est, cov, run))
    assert not any(s["lost"] for s in scores)
    assert np.mean([s["coverage"] for s in scores]) > 0.85


def test_same_seed_gives_same_data():
    a, b = make_run("symmetric", 3), make_run("symmetric", 3)
    assert np.array_equal(a.odometry, b.odometry)
    assert all((p is None) == (q is None) and (p is None or np.array_equal(p[0], q[0]))
               for p, q in zip(a.readings, b.readings))


def test_gps_update_is_identical_for_ekf_and_ukf():
    """A GPS fix is linear in the state, so the UKF update must equal the Kalman update."""
    world = World(np.zeros((1, 2)), (-5, 5, -5, 5), sensor="position")
    prior = Prior(X, np.diag([1.0, 0.5, 0.3]) ** 2)
    out = []
    for f in (EKF(prior, world), UKF(prior, world)):
        f.update(np.array([[1.4, -2.3]]), np.array([0]))
        out.append(f.estimate())
    assert np.allclose(out[0][0], out[1][0]) and np.allclose(out[0][1], out[1][1])


@pytest.mark.parametrize("cls", [EKF, UKF])
def test_gate_ignores_one_junk_reading(cls):
    world = World(LM, (-5, 5, -5, 5))
    prior = Prior(X, np.diag([0.05, 0.05, 0.02]) ** 2)
    z = measure(X, LM)
    junk = z.copy()
    junk[1] = [9.0, 1.0]  # far from what the second landmark should give
    good, gated = cls(prior, world), cls(prior, world)
    good.update(z[:1].copy(), np.array([0]))
    gated.update(junk, np.array([0, 1]))
    assert np.allclose(good.estimate()[0], gated.estimate()[0])


@pytest.mark.parametrize("cls", [EKF, UKF])
def test_gate_opens_again_when_estimate_is_wrong(cls):
    """Told 0.3 m and 5 deg but 3 m and 60 deg off: at first every reading looks like junk."""
    for seed in range(5):
        run = make_run("overconfident", seed)
        est, cov, _ = replay(cls(run.prior, run.world), run)
        assert not score(est, cov, run)["lost"]


def test_multi_ekf_finds_the_true_side_of_the_symmetric_building():
    run = make_run("symmetric", 1)
    est, cov, _ = replay(MultiEKF(run.prior, run.world), run)
    assert not score(est, cov, run)["lost"]


def test_particle_filter_recovers_from_confident_wrong_start():
    run = make_run("overconfident", 0)
    est, cov, _ = replay(ParticleFilter(run.prior, run.world, np.random.default_rng(0)), run)
    assert not score(est, cov, run)["lost"]
