"""Training-curve plotting for NEAT runs (headless-safe, matplotlib Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import neat  # noqa: E402


def fitness_history(stats: neat.StatisticsReporter) -> dict[str, list[float]]:
    """Extract per-generation best fitness, mean fitness and population std-dev."""
    return {
        "best": [float(g.fitness) for g in stats.most_fit_genomes],
        "mean": [float(v) for v in stats.get_fitness_mean()],
        "stdev": [float(v) for v in stats.get_fitness_stdev()],
    }


def plot_training_curve(
    stats: neat.StatisticsReporter,
    out_path: str | Path,
    title: str = "NEAT Flappy Bird: fitness per generation",
) -> Path:
    """Save a best/mean fitness curve (mean +/- 1 std band) and return the output path."""
    hist = fitness_history(stats)
    gens = list(range(len(hist["best"])))
    mean = hist["mean"]
    lo = [m - s for m, s in zip(mean, hist["stdev"])]
    hi = [m + s for m, s in zip(mean, hist["stdev"])]

    fig, ax = plt.subplots(figsize=(7, 4), dpi=140)
    ax.fill_between(gens, lo, hi, alpha=0.2, label="population mean ± 1 std")
    ax.plot(gens, mean, linewidth=1.8, label="population mean")
    ax.plot(gens, hist["best"], linewidth=2.2, label="best genome")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Fitness")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_seed_sweep(
    generations_to_solve: list[int],
    seeds: list[int],
    out_path: str | Path,
    max_generations: int,
    title: str = "NEAT Flappy Bird: generations to reach fitness threshold",
) -> Path:
    """Save a per-seed bar chart of generations needed to reach the fitness threshold."""
    fig, ax = plt.subplots(figsize=(7, 4), dpi=140)
    ax.bar([str(s) for s in seeds], generations_to_solve)
    ax.axhline(
        sum(generations_to_solve) / len(generations_to_solve),
        linestyle="--",
        linewidth=1.4,
        label="mean",
    )
    ax.set_ylim(0, max(max_generations, max(generations_to_solve)) + 1)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Generations")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
