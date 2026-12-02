"""Run the Branin experiment and regenerate its five tables and three figures."""

import csv
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from optimizer import MAX_NFE, optimize, optimize_de, optimize_ga, optimize_pso


BRANIN_BOUNDS = ((-5.0, 10.0), (0.0, 15.0))
BRANIN_MIN_VALUE = 5 / (4 * np.pi)
BRANIN_MINIMA = ((-np.pi, 12.275), (np.pi, 2.275), (3 * np.pi, 2.475))


def branin(x):
    """Evaluate the Branin function at a point (or on a pair of arrays)."""
    x1, x2 = x
    residual = x2 - 5.1 / (4 * np.pi**2) * x1**2 + 5 / np.pi * x1 - 6
    return residual**2 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1) + 10


SEEDS = range(30)
PLOT_SEED = 0
POPULATION_SIZE = 24
MIGRATION_INTERVAL = 5
SUCCESS_TOLERANCE = 1e-4
PLOT_ERROR_FLOOR = 1e-15
METHODS = (
    ("GA", optimize_ga, "#226f91"),
    ("PSO", optimize_pso, "#a84323"),
    ("DE", optimize_de, "#347548"),
    ("Hybrid", optimize, "#6b4c93"),
)


def run_series(method, solve):
    rows = []
    plot_result = None
    params = {"population_size": POPULATION_SIZE}
    if method == "Hybrid":
        params["k"] = MIGRATION_INTERVAL

    for seed in SEEDS:
        started = perf_counter()
        result = solve(branin, BRANIN_BOUNDS, max_nfe=MAX_NFE, seed=seed, **params)
        elapsed = perf_counter() - started
        x1, x2 = result["x"]
        rows.append({
            "seed": seed,
            "x1": float(x1),
            "x2": float(x2),
            "f": result["f"],
            "absolute_error": abs(result["f"] - BRANIN_MIN_VALUE),
            "time_s": elapsed,
            "nfe": result["nfe"],
        })
        if seed == PLOT_SEED:
            plot_result = result
    return rows, plot_result


def summarize(rows):
    values = [row["f"] for row in rows]
    errors = np.asarray([row["absolute_error"] for row in rows])
    return {
        "best_f": min(values),
        "worst_f": max(values),
        "mean_absolute_error": float(np.mean(errors)),
        "median_absolute_error": float(np.median(errors)),
        "percent_error_le_1e-4": float(100 * np.mean(errors <= SUCCESS_TOLERANCE)),
        "mean_time_s": float(np.mean([row["time_s"] for row in rows])),
        "mean_nfe": float(np.mean([row["nfe"] for row in rows])),
    }


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_errors(path, results):
    names = [name for name, _, _ in METHODS]
    series = [
        np.maximum([row["absolute_error"] for row in results[name]], PLOT_ERROR_FLOOR)
        for name in names
    ]
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    boxes = ax.boxplot(series, patch_artist=True, medianprops={"color": "#172332"})
    ax.set_xticks(np.arange(1, len(names) + 1), names)
    for box, (_, _, color) in zip(boxes["boxes"], METHODS):
        box.set(facecolor=color, alpha=0.55)
    ax.set(
        title="Branin optimization error across 30 seeds per method",
        ylabel="Absolute objective error",
        yscale="log",
    )
    ax.axhline(SUCCESS_TOLERANCE, color="#414954", linestyle="--", label="Success threshold")
    ax.axhline(PLOT_ERROR_FLOOR, color="#a0a6ad", linestyle=":", label="Plot floor (1e-15)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_convergence(path, traces):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, sharey=True,
                             layout="constrained")
    fig.suptitle(f"Best Branin objective error by evaluation (seed {PLOT_SEED})")
    fig.supxlabel("Objective evaluations (NFE)")
    fig.supylabel("Absolute objective error")
    for ax, (name, _, color) in zip(axes.flat, METHODS):
        result = traces[name]
        errors = np.abs(np.asarray(result["history"]) - BRANIN_MIN_VALUE)
        ax.plot(np.arange(1, result["nfe"] + 1), np.maximum(errors, PLOT_ERROR_FLOOR),
                color=color, linewidth=1.8)
        for index, nfe in enumerate(result["switches"]):
            ax.axvline(nfe, color="#7b7187", linewidth=0.7, alpha=0.55,
                       label="Migration rounds" if index == 0 else None)
        ax.axhline(SUCCESS_TOLERANCE, color="#414954", linestyle="--", linewidth=0.8)
        ax.set(title=name, yscale="log", xlim=(0, MAX_NFE))
        ax.grid(axis="y", alpha=0.25)
        if result["switches"]:
            ax.legend(loc="upper right")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_trajectories(path, traces):
    x1, x2 = [np.linspace(lower, upper, 250) for lower, upper in BRANIN_BOUNDS]
    grid_x, grid_y = np.meshgrid(x1, x2)
    surface = branin((grid_x, grid_y))
    levels = BRANIN_MIN_VALUE + np.geomspace(0.02, 320, 19)
    minima_x, minima_y = np.asarray(BRANIN_MINIMA).T

    fig, axes = plt.subplots(2, 2, figsize=(9, 9), sharex=True, sharey=True,
                             layout="constrained")
    fig.suptitle(f"Trajectory of best-so-far positions (seed {PLOT_SEED})")
    fig.supxlabel("x₁")
    fig.supylabel("x₂")
    for ax, (name, _, color) in zip(axes.flat, METHODS):
        ax.contour(grid_x, grid_y, surface, levels=levels, colors="#adb8c6", linewidths=0.8)
        path_x, path_y = traces[name]["trajectory"].T
        ax.plot(path_x, path_y, ".-", color=color, markersize=3, linewidth=1.45,
                label="New record", zorder=3)
        ax.scatter(minima_x, minima_y, facecolors="none", edgecolors="#202c3a",
                   s=85, label="Known minima", zorder=4)
        ax.scatter(path_x[0], path_y[0], marker="s", color=color, edgecolors="white",
                   s=46, label="First point", zorder=5)
        ax.scatter(path_x[-1], path_y[-1], marker="*", color=color, edgecolors="white",
                   s=120, label="Final best", zorder=6)
        ax.set(title=name, aspect="equal", xlim=BRANIN_BOUNDS[0], ylim=BRANIN_BOUNDS[1])
    axes[0, 0].legend(loc="upper right", fontsize=8, framealpha=0.95)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    plt.switch_backend("Agg")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    output = Path(__file__).resolve().with_name("results")
    output.mkdir(exist_ok=True)
    results = {}
    traces = {}
    metrics = {}

    for name, solve, _ in METHODS:
        rows, trace = run_series(name, solve)
        results[name] = rows
        traces[name] = trace
        metrics[name] = summarize(rows)
        write_csv(output / f"{name.lower()}_runs.csv", rows[0].keys(), rows)
        print(f"{name}: {len(rows)} runs complete", flush=True)

    comparison = [
        {"metric": metric, **{name: values[metric] for name, values in metrics.items()}}
        for metric in metrics["Hybrid"]
    ]
    write_csv(output / "comparison.csv", ["metric", *metrics], comparison)
    plot_errors(output / "error_boxplots.png", results)
    plot_convergence(output / "convergence.png", traces)
    plot_trajectories(output / "trajectories.png", traces)


if __name__ == "__main__":
    main()
