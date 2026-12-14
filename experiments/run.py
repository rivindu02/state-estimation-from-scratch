"""Run every scenario through every filter on identical data, then write tables and plots.

    python experiments/run.py              # 100 runs per scenario
    python experiments/run.py --runs 20    # quick look
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one core per worker, fair timing

import argparse
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from estimation import FILTERS  # noqa: E402
from estimation.evaluate import replay, score  # noqa: E402
from estimation.sim import SCENARIOS, make_run  # noqa: E402
from experiments import plots  # noqa: E402

HEADING_SIGMAS = [5, 30, 60, 90, 120, 150, 180]
PARTICLE_COUNTS = [5_000, 15_000, 50_000, 150_000]


TRADE_OFF = ["junk_readings", "biased_odometry", "overconfident", "wrong_noise"]


def job(args):
    name, scenario, seed, heading_sigma, options = args
    run = make_run(scenario, seed, heading_sigma)
    filt = FILTERS[name](run.prior, run.world, np.random.default_rng(seed), **options)
    est, cov, _ = replay(filt, run)
    return score(est, cov, run)


def timing(scenario, name, runs=3):
    """Measured alone in this process, after the worker pool is closed."""
    steps = []
    for seed in range(runs):
        run = make_run(scenario, seed)
        steps.append(replay(FILTERS[name](run.prior, run.world, np.random.default_rng(seed)), run)[2])
    steps = np.array(steps) * 1e3
    return float(steps.mean()), float(steps.max())


def summarise(scores):
    col = lambda k: np.array([s[k] for s in scores])  # noqa: E731
    return {
        "rmse": float(np.median(col("rmse"))),
        "final_rmse": float(np.median(col("final_rmse"))),
        "lost": float(col("lost").mean()),
        "coverage": float(col("coverage").mean()),
        "nees_mean": float(col("nees").mean()),
        "nees_median": float(np.median(col("nees"))),
    }


def markdown(summary, runs):
    out = [f"# Results ({runs} runs per scenario, 60 s each)", "",
           "All filters run with junk handling on (outlier gate, or junk model in the PF).", "",
           "- RMSE: position error, median over runs. *Final* is the last 10 s.",
           "- Lost: share of runs with mean error above 1 m in the last 10 s.",
           "- Coverage: share of time the truth lies inside the claimed 95% region. Ideal 95%.",
           "- NEES: median over all steps of all runs. Ideal 2.37 (median of chi-square, 3 dof).",
           "- Time: one 0.1 s step on one CPU core, mean and worst.", ""]
    for scenario, title in SCENARIOS.items():
        out += [f"## `{scenario}`: {title}", "",
                "| Filter | RMSE (m) | Final RMSE (m) | Lost | Coverage | NEES | Mean step (ms) | Worst step (ms) |",
                "|---|---|---|---|---|---|---|---|"]
        for name in FILTERS:
            s = summary[scenario][name]
            out.append(f"| {name} | {s['rmse']:.2f} | {s['final_rmse']:.2f} | {s['lost']:.0%} | "
                       f"{s['coverage']:.0%} | {s['nees_median']:.3g} | {s['step_ms']:.2f} | "
                       f"{s['worst_step_ms']:.1f} |")
        out.append("")
    return "\n".join(out)


def trade_off_markdown(table):
    out = ["## Junk handling on or off", "",
           "Share of runs lost, with junk handling on / off. It saves the filters from junk",
           "readings but makes them ignore readings that are right while the filter is wrong.", "",
           "| Scenario | " + " | ".join(FILTERS) + " |", "|---|" + "---|" * len(FILTERS)]
    for sc in TRADE_OFF:
        cells = [f"{table[sc][f]['on']['lost']:.0%} / {table[sc][f]['off']['lost']:.0%}" for f in FILTERS]
        out.append(f"| `{sc}` | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    seeds = range(a.runs)

    with get_context("fork").Pool(a.workers) as pool:
        def batch(name, scenario, sigma=None, **options):
            return pool.map(job, [(name, scenario, s, sigma, options) for s in seeds], chunksize=1)

        scores = {sc: {f: batch(f, sc) for f in FILTERS} for sc in SCENARIOS}
        print("scenarios done", flush=True)
        heading = {f: [summarise(batch(f, "wrong_start_ble", sigma=h)) for h in HEADING_SIGMAS]
                   for f in FILTERS}
        particles = [summarise(batch("PF", "symmetric", n_init=n)) for n in PARTICLE_COUNTS]
        trade = {sc: {f: {"on": summarise(scores[sc][f]), "off": summarise(batch(f, sc, robust=False))}
                      for f in FILTERS} for sc in TRADE_OFF}
    print("sweeps done", flush=True)

    summary = {sc: {f: summarise(v) for f, v in by.items()} for sc, by in scores.items()}
    for sc in SCENARIOS:
        for f in FILTERS:
            s = summary[sc][f]
            s["step_ms"], s["worst_step_ms"] = timing(sc, f)

    (out / "summary.json").write_text(json.dumps({
        "runs": a.runs, "scenarios": summary,
        "heading_sweep": {"sigma_deg": HEADING_SIGMAS, **heading},
        "particle_sweep": {"n_init": PARTICLE_COUNTS, "PF": particles},
        "junk_handling": trade,
    }, indent=2))
    text = markdown(summary, a.runs) + "\n" + trade_off_markdown(trade)
    (out / "summary.md").write_text(text)
    plots.error_over_time(scores, out)
    plots.consistency(scores, out)
    plots.trajectories(out)
    plots.symmetric_belief(out)
    plots.sweeps(HEADING_SIGMAS, heading, PARTICLE_COUNTS, particles,
                 100 * (1 - summary["symmetric"]["MHEKF"]["lost"]), out)
    print(text)


if __name__ == "__main__":
    main()
