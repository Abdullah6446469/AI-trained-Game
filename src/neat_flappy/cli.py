"""Command-line interface for training, evaluating, and replaying NEAT policies."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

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
        print(
            json.dumps(
                {
                    "best_fitness": float(winner.fitness),
                    "generations_completed": len(stats.most_fit_genomes),
                    "saved_model": args.save_path,
                },
                indent=2,
            )
        )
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
