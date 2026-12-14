"""Figures for the comparison. Colour always means the same filter."""
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from estimation import FILTERS
from estimation.evaluate import CHI2_95_3DOF, dead_reckoning, replay
from estimation.sim import SCENARIOS, make_run

COLOR = {"EKF": "#257de0", "UKF": "#ec4647", "PF": "#00b894", "MHEKF": "#f2a600"}
STYLE = {"EKF": "-", "UKF": "--", "PF": "-.", "MHEKF": ":"}  # lines overlap, so never colour alone
MARK = {"EKF": "o", "UKF": "s", "PF": "^", "MHEKF": "D"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TITLES = {
    "normal": "Good start", "wrong_start": "Poor start, range + bearing",
    "wrong_start_ble": "Poor start, BLE range only", "overconfident": "Wrong start, told it is good",
    "symmetric": "Unknown start, symmetric building",
    "gps": "Poor start, GPS only", "biased_odometry": "Biased odometry, beacons",
    "junk_readings": "15% junk readings, beacons", "wrong_noise": "Noise 3x larger than assumed",
}

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 150,
})


def _save(fig, out, name):
    fig.savefig(out / name)
    plt.close(fig)


def _time_panels(scores, key, title, ylabel, out, name, decorate=None):
    fig, axes = plt.subplots(3, 4, figsize=(16, 10.5), layout="constrained", sharex=True)
    for ax, sc in zip(axes.flat, SCENARIOS):
        for f in FILTERS:
            v = np.maximum(np.array([s[key] for s in scores[sc][f]]), 1e-3)
            t = np.arange(v.shape[1]) * 0.1
            lo, mid, hi = np.percentile(v, [25, 50, 75], axis=0)
            ax.fill_between(t, lo, hi, color=COLOR[f], alpha=0.13, lw=0)
            ax.plot(t, mid, STYLE[f], color=COLOR[f], label=f)
        ax.set(title=TITLES[sc], yscale="log", xlabel="time (s)", ylabel=ylabel)
        ax.set_xlim(0, 60)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        lo, hi = ax.get_ylim()
        if hi / lo < 100:  # too few decades for readable ticks at powers of ten alone
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_tick_params(labelbottom=True)
        if decorate:
            decorate(ax)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    for ax in axes.flat[len(SCENARIOS):]:
        ax.axis("off")
    axes.flat[-1].legend(handles, labels, loc="center left", fontsize=12,
                         title="Line: median of runs\nBand: middle 50% of runs", alignment="left")
    fig.suptitle(title, x=0.01, ha="left", weight="bold", fontsize=13)
    _save(fig, out, name)


def error_over_time(scores, out):
    _time_panels(scores, "pos_error", "Position error over time", "position error (m)", out,
                 "error_over_time.png")


def consistency(scores, out):
    def limit(ax):
        ax.axhline(CHI2_95_3DOF, color=INK, lw=1, ls=":", label="95% limit for an honest filter")
    _time_panels(scores, "nees", "Error compared with claimed uncertainty (NEES)", "NEES", out,
                 "consistency.png", limit)


def _map(ax, world, truth=None):
    ax.scatter(*world.landmarks.T, marker="s", s=34, color=INK2, zorder=3, label="landmark")
    if truth is not None:
        ax.plot(*truth[:, :2].T, color=INK, lw=3.5, alpha=0.3, label="truth")
    ax.set(aspect="equal", xlabel="x (m)", ylabel="y (m)")


def trajectories(out, seed=1):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    for ax, sc in zip(axes, ("normal", "wrong_start_ble", "symmetric")):
        run = make_run(sc, seed)
        _map(ax, run.world, run.truth)
        ax.plot(*dead_reckoning(run)[:, :2].T, ":", color=INK2, lw=1.5, label="odometry only")
        for f, cls in FILTERS.items():
            est = replay(cls(run.prior, run.world, np.random.default_rng(seed)), run)[0]
            ax.plot(*est[:, :2].T, STYLE[f], color=COLOR[f], lw=1.6, label=f)
        ax.set_title(TITLES[sc])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=7)
    fig.suptitle("One recorded drive per scenario, same data for every filter", x=0.01, ha="left",
                 weight="bold", fontsize=13)
    _save(fig, out, "trajectories.png")


def _ellipse(ax, x, P, color):
    w, V = np.linalg.eigh(P[:2, :2])
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    size = 2 * np.sqrt(5.991 * np.maximum(w[::-1], 1e-9))
    ax.add_patch(Ellipse(x[:2], *size, angle=ang, fill=False, ec=color, lw=2))


def symmetric_belief(out, seed=1, moments=(0.5, 2.0, 15.0, 40.0)):
    run = make_run("symmetric", seed)
    filters = {f: c(run.prior, run.world, np.random.default_rng(seed)) for f, c in FILTERS.items()}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), layout="constrained", sharex=True, sharey=True)
    panels = iter(axes.flat)
    for t, (u, r) in enumerate(zip(run.odometry, run.readings), 1):
        for f in filters.values():
            f.predict(u)
            if r is not None:
                f.update(*r)
        if not any(abs(t * 0.1 - m) < 1e-6 for m in moments):
            continue
        ax = next(panels)
        _map(ax, run.world)
        pf = filters["PF"]
        pick = np.random.default_rng(0).choice(len(pf.X), 1500, p=pf.w)
        ax.scatter(*pf.X[pick, :2].T, s=5, color=COLOR["PF"], alpha=0.35, lw=0, label="PF particles")
        for f in ("EKF", "UKF"):
            x, P = filters[f].estimate()
            _ellipse(ax, x, P, COLOR[f])
            ax.plot(*x[:2], MARK[f], color=COLOR[f], mec="white", ms=9, ls="", label=f"{f} + 95% ellipse")
        mh = filters["MHEKF"]
        w = np.exp(mh.logw - mh.logw.max())
        for h, wi in zip(mh.filters, w):
            if wi > 0.01:
                _ellipse(ax, h.x, h.P, COLOR["MHEKF"])
        heavy = [h.x[:2] for h, wi in zip(mh.filters, w) if wi > 0.01]
        ax.plot(*np.array(heavy).T, MARK["MHEKF"], color=COLOR["MHEKF"], mec="white", ms=8, ls="",
                label="MHEKF hypotheses (weight > 1%)")
        ax.plot(*run.truth[t, :2], "o", color=INK, mfc="none", mew=2, ms=20, ls="", label="true position")
        ax.set(title=f"t = {t * 0.1:.1f} s, {len(pf.X):,} particles, {mh.count} hypothes{'is' if mh.count == 1 else 'es'}",
               xlim=(-14, 14), ylim=(-8, 8))
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center", ncols=6)
    fig.suptitle("What each filter believes in the symmetric building (one run in which every filter but EKF and UKF succeeds)", x=0.01, ha="left",
                 weight="bold", fontsize=13)
    _save(fig, out, "symmetric_belief.png")


def sweeps(sigmas, heading, counts, particles, mhekf_found, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for f, rows in heading.items():
        a.plot(sigmas, [100 * r["coverage"] for r in rows], STYLE[f], marker=MARK[f], ms=8, mec="white",
               color=COLOR[f], label=f)
    a.axhline(95, color=INK, lw=1, ls=(0, (1, 4)), label="ideal 95%")
    a.set(title="Range-only beacons: honesty against start heading error", xticks=sigmas,
          xlabel="start heading uncertainty, 1σ (deg)", ylabel="truth inside claimed 95% region (%)",
          ylim=(0, 103))
    a.legend(loc="lower left")
    found = [100 * (1 - r["lost"]) for r in particles]
    b.plot(counts, found, STYLE["PF"], marker=MARK["PF"], ms=8, mec="white", color=COLOR["PF"])
    for n, v in zip(counts, found):
        b.annotate(f"{v:.0f}%", (n, v), xytext=(0, -16), textcoords="offset points", ha="center")
    b.axhline(mhekf_found, color=COLOR["MHEKF"], ls=STYLE["MHEKF"], label=f"MHEKF, for comparison ({mhekf_found:.0f}%)")
    b.legend(loc="lower right")
    b.set(title="Symmetric building: PF success against particle count", xscale="log",
          xlabel="starting particles", ylabel="runs that end at true position (%)", ylim=(0, 105))
    b.set_xticks(counts, [f"{n // 1000}k" for n in counts])
    b.minorticks_off()
    _save(fig, out, "sweeps.png")
