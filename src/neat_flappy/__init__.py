"""NEAT neuroevolution environment and training harness for Flappy Bird."""

from neat_flappy.assets import WIN_HEIGHT, WIN_WIDTH, FlappyAssets, load_assets
from neat_flappy.game import Base, Bird, Pipe
from neat_flappy.trainer import (
    EpisodeResult,
    EvaluationSummary,
    evaluate_network,
    load_network,
    train,
)

__all__ = [
    "Base",
    "Bird",
    "EpisodeResult",
    "EvaluationSummary",
    "FlappyAssets",
    "Pipe",
    "WIN_HEIGHT",
    "WIN_WIDTH",
    "evaluate_network",
    "load_assets",
    "load_network",
    "train",
]
