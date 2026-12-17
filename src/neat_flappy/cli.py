"""Command-line interface for training, evaluating, and replaying NEAT policies."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

from neat_flappy.plotting import plot_seed_sweep, plot_training_curve
from neat_flappy.trainer import evaluate_network, load_network, train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neat-flappy",
        description="NEAT neuroevolution training and benchmark evaluation for Flappy Bird.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_p = subparsers.add_parser("train", help="Train a NEAT population.")
    train_p.add_argument("--config", default="config-feedforward.txt", help="Path to NEAT config.")
    train_p.add_argument("--generations", type=int, default=20, help="Number of generations.")
    train_p.add_argument("--seed", type=int, default=42, help="Random seed.")
    train_p.add_argument("--save-path", default="best.pickle", help="Output pickle path.")
    train_p.add_argument("--gui", action="store_true", help="Render live pygame window.")
    train_p.add_argument("--max-steps", type=int, default=2500, help="Max steps per generation.")
    train_p.add_argument("--max-score", type=int, default=50, help="Score cap per generation.")
    train_p.add_argument("--plot", default=None, help="Optional path for a fitness-curve PNG.")

    sweep_p = subparsers.add_parser(
        "sweep", help="Train across several seeds and report generations-to-solve."
    )
    sweep_p.add_argument("--config", default="config-feedforward.txt", help="Path to NEAT config.")
    sweep_p.add_argument("--seeds", type=int, default=10, help="Number of consecutive seeds.")
    sweep_p.add_argument("--seed-start", type=int, default=0, help="First seed.")
    sweep_p.add_argument("--generations", type=int, default=30, help="Generation budget per seed.")
    sweep_p.add_argument("--max-steps", type=int, default=2500, help="Max steps per generation.")
    sweep_p.add_argument("--max-score", type=int, default=50, help="Score cap per generation.")
    sweep_p.add_argument("--plot", default=None, help="Optional path for a bar-chart PNG.")
    sweep_p.add_argument("--json-out", default=None, help="Optional path for results JSON.")

    eval_p = subparsers.add_parser("eval", help="Benchmark a saved NEAT policy.")
    eval_p.add_argument(
        "--model", default="best.pickle", help="Path to pickled FeedForwardNetwork."
    )
    eval_p.add_argument("--episodes", type=int, default=10, help="Number of seeded episodes.")
    eval_p.add_argument("--seed", type=int, default=100, help="Base random seed.")
    eval_p.add_argument("--max-score", type=int, default=50, help="Score cap per episode.")
    eval_p.add_argument("--max-steps", type=int, default=5000, help="Step cap per episode.")

    replay_p = subparsers.add_parser("replay", help="Replay a saved NEAT policy.")
    replay_p.add_argument(
        "--model", default="best.pickle", help="Path to pickled FeedForwardNetwork."
    )
    replay_p.add_argument("--episodes", type=int, default=1, help="Number of episodes to replay.")
    replay_p.add_argument("--seed", type=int, default=42, help="Base random seed.")
    replay_p.add_argument("--headless", action="store_true", help="Run without opening a window.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        winner, stats = train(
            config_file=Path(args.config),
            generations=args.generations,
            seed=args.seed,
            save_path=Path(args.save_path),
            headless=not args.gui,
            max_steps_per_gen=args.max_steps,
            max_score_per_gen=args.max_score,
        )
        report = {
            "best_fitness": float(winner.fitness),
            "generations_completed": len(stats.most_fit_genomes),
            "saved_model": args.save_path,
        }
        if args.plot:
            report["fitness_plot"] = str(plot_training_curve(stats, args.plot))
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "sweep":
        seeds = list(range(args.seed_start, args.seed_start + args.seeds))
        rows = []
        with tempfile.TemporaryDirectory() as tmp:
            for sd in seeds:
                winner, stats = train(
                    config_file=Path(args.config),
                    generations=args.generations,
                    seed=sd,
                    save_path=Path(tmp) / f"seed_{sd}.pickle",
                    headless=True,
                    max_steps_per_gen=args.max_steps,
                    max_score_per_gen=args.max_score,
                )
                rows.append(
                    {
                        "seed": sd,
                        "generations_to_solve": len(stats.most_fit_genomes),
                        "best_fitness": float(winner.fitness),
                    }
                )
        gens = [r["generations_to_solve"] for r in rows]
        report = {
            "config": args.config,
            "generation_budget": args.generations,
            "runs": rows,
            "mean_generations": sum(gens) / len(gens),
            "max_generations": max(gens),
            "unsolved_runs": sum(1 for g in gens if g >= args.generations),
        }
        if args.plot:
            report["plot"] = str(plot_seed_sweep(gens, seeds, args.plot, args.generations))
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "eval":
        net = load_network(args.model)
        summary = evaluate_network(
            net,
            episodes=args.episodes,
            seed=args.seed,
            max_score=args.max_score,
            max_steps=args.max_steps,
            headless=True,
            render=False,
        )
        print(json.dumps(asdict(summary), indent=2))
        return 0

    if args.command == "replay":
        net = load_network(args.model)
        summary = evaluate_network(
            net,
            episodes=args.episodes,
            seed=args.seed,
            headless=args.headless,
            render=not args.headless,
        )
        print(json.dumps(asdict(summary), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
