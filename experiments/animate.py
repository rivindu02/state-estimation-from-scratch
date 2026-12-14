"""Animate one drive with every filter's belief, as MP4 and GIF.

    python experiments/animate.py                       # symmetric building
    python experiments/animate.py --scenario overconfident --seed 0
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

from estimation import FILTERS  # noqa: E402
from estimation.evaluate import pose_error  # noqa: E402
from estimation.sim import SCENARIOS, make_run  # noqa: E402
from experiments.plots import COLOR, INK, INK2, MARK, STYLE, TITLES, _ellipse  # noqa: E402

EVERY = 2  # simulation steps per video frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="symmetric")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fps", type=int, default=15)
    a = ap.parse_args()

    run = make_run(a.scenario, a.seed)
    filters = {f: c(run.prior, run.world, np.random.default_rng(a.seed)) for f, c in FILTERS.items()}
    x0, x1, y0, y1 = run.world.bounds
    pad = 2
    T = len(run.odometry)
    t_axis = np.arange(T + 1) * run.world.dt
    errors = {f: np.full(T + 1, np.nan) for f in FILTERS}
    paths = {f: [filters[f].estimate()[0]] for f in FILTERS}

    fig, (ax, ex) = plt.subplots(1, 2, figsize=(12.8, 5.4), width_ratios=[1.45, 1], layout="constrained")
    out = ROOT / "results" / f"{a.scenario}.mp4"
    writer = FFMpegWriter(fps=a.fps, bitrate=2400)
    with writer.saving(fig, str(out), dpi=100):
        for t in range(T + 1):
            if t > 0:
                reading = run.readings[t - 1]
                for f in filters.values():
                    f.predict(run.odometry[t - 1])
                    if reading is not None:
                        f.update(*reading)
            for name, f in filters.items():
                x, _ = f.estimate()
                paths[name].append(x)
                errors[name][t] = np.hypot(*pose_error(x, run.truth[t])[:2])
            if t % EVERY:
                continue
            ax.clear()
            ex.clear()
            ax.scatter(*run.world.landmarks.T, marker="s", s=40, color=INK2, zorder=3)
            ax.plot(*run.truth[: t + 1, :2].T, color=INK, lw=3, alpha=0.25)
            pf = filters["PF"]
            pick = np.random.default_rng(t).choice(len(pf.X), min(1500, len(pf.X)), p=pf.w)
            ax.scatter(*pf.X[pick, :2].T, s=4, color=COLOR["PF"], alpha=0.35, lw=0)
            for name in ("EKF", "UKF"):
                x, P = filters[name].estimate()
                _ellipse(ax, x, P, COLOR[name])
            mh = filters["MHEKF"]
            w = np.exp(mh.logw - mh.logw.max())
            for h, wi in zip(mh.filters, w):
                if wi > 0.01:
                    _ellipse(ax, h.x, h.P, COLOR["MHEKF"])
            for name in FILTERS:
                p = np.array(paths[name][-30:])
                ax.plot(*p[:, :2].T, STYLE[name], color=COLOR[name], lw=1.5)
                ax.plot(*p[-1, :2], MARK[name], color=COLOR[name], mec="white", ms=9, label=name)
            ax.plot(*run.truth[t, :2], "o", color=INK, mfc="none", mew=2, ms=18, label="true position")
            ax.set(xlim=(x0 - pad, x1 + pad), ylim=(y0 - pad, y1 + pad), aspect="equal",
                   title=f"{TITLES[a.scenario]}   t = {t * run.world.dt:4.1f} s   "
                         f"{len(pf.X):,} particles, {mh.count} hypothes{'is' if mh.count == 1 else 'es'}")
            ax.legend(loc="lower left", ncols=5, fontsize=8)
            for name in FILTERS:
                ex.plot(t_axis[: t + 1], np.maximum(errors[name][: t + 1], 1e-3), STYLE[name],
                        color=COLOR[name], label=name)
            ex.set(yscale="log", ylim=(0.02, 40), xlim=(0, T * run.world.dt), xlabel="time (s)",
                   ylabel="position error (m)", title="Position error")
            ex.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
            ex.yaxis.set_minor_formatter(NullFormatter())
            ex.legend(loc="upper right")
            writer.grab_frame()
    gif = out.with_suffix(".gif")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(out), "-vf",
                    "fps=10,scale=900:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];"
                    "[b][p]paletteuse=dither=bayer:bayer_scale=4", str(gif)], check=True)
    print(out, gif)


if __name__ == "__main__":
    main()
