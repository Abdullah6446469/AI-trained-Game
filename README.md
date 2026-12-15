# NEAT Flappy Bird AI

Modular neuroevolution (NEAT) training, deterministic evaluation, and replay harness for Flappy Bird built with `neat-python` and `pygame`.

> **Attribution:** Core Flappy Bird physics and NEAT baseline follow Tech With Tim's NEAT Flappy Bird implementation (`flappy_bird.py`), refactored into a testable Python package (`src/neat_flappy/`) with procedural sprite rendering fallback, headless CI execution, deterministic RNG seeding, and collision-loop fixes. An exploratory Unsloth Gemma 3 (4B) Colab notebook is preserved in `nb/Gemma3_(4B).ipynb`.

## Key Improvements

- **Zero-Crash Procedural Sprite Fallback (`src/neat_flappy/assets.py`)**: Automatically generates anti-aliased `pygame.Surface` sprites (background, animated bird frames, pipes, scrolling base) when `imgs/` PNG assets are not present.
- **Bug Fixes & Reproducibility (`src/neat_flappy/game.py`)**: Replaced in-loop list popping (`birds.pop(...)` during iteration) with safe index filtering, eliminated $O(N^2)$ `birds.index()` lookups, and seeded `random.Random` instances per episode/generation.
- **Headless Training & CLI (`src/neat_flappy/cli.py`)**: Supports `SDL_VIDEODRIVER=dummy` headless training, multi-episode seeded benchmarking (`eval`), and policy playback (`replay`).
- **Automated Quality Gates**: Configured `pyproject.toml`, `ruff` linting, `pytest` unit/smoke suite, and GitHub Actions CI.

## Architecture

- **Inputs (3)**: `[bird.y, |bird.y - top_pipe_y|, |bird.y - bottom_pipe_y|]`
- **Topology**: NEAT feedforward network (`tanh` activation, `pop_size = 50`, `fitness_threshold = 100`)
- **Output (1)**: Jump triggered when output `> 0.5`

## Quickstart

```bash
pip install -e ".[dev]"

# Benchmark the committed policy across 5 seeded episodes (headless)
python -m neat_flappy.cli eval --model best.pickle --episodes 5 --seed 42

# Train a new NEAT policy headlessly
python -m neat_flappy.cli train --config config-feedforward.txt --generations 20 --seed 42

# Replay interactively in a window
python -m neat_flappy.cli replay --model best.pickle --episodes 1
```

## Observed Benchmark (`best.pickle`)

Evaluated across 5 seeded headless episodes (`seed=42..46`, `max_score=50`, `max_steps=5000`):

- **Mean Score**: `26.20` (`std = 20.10`, `min = 1`, `max = 50`)
- **Mean Survival Steps**: `2004.0`
- **Score-Cap Episodes Reached (`50`)**: `2 / 5` (`seed=44`, `seed=45`)

## Testing

```bash
SDL_VIDEODRIVER=dummy pytest -v
ruff check src tests flappy_bird.py
```
