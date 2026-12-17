"""Tests for procedural asset loading, Flappy Bird physics, and NEAT training/evaluation."""

from __future__ import annotations

import random
from pathlib import Path

import neat

from neat_flappy.assets import FLOOR_Y, ensure_pygame_display, load_assets
from neat_flappy.game import Base, Bird, Pipe, is_out_of_bounds
from neat_flappy.plotting import fitness_history, plot_training_curve
from neat_flappy.trainer import evaluate_network, load_network, train


def test_procedural_assets_load_headless(tmp_path: Path) -> None:
    ensure_pygame_display(headless=True)
    assets = load_assets(tmp_path / "missing_imgs")
    assert assets.bg.get_size() == (600, 800)
    assert len(assets.birds) == 3
    assert assets.pipe.get_width() > 0
    assert assets.base.get_width() > 0


def test_bird_jump_and_gravity_kinematics() -> None:
    ensure_pygame_display(headless=True)
    assets = load_assets("missing_imgs")
    bird = Bird(230, 350, assets.birds)

    bird.jump()
    bird.move()
    assert bird.y < 350
    assert bird.tilt == Bird.MAX_ROTATION

    for _ in range(20):
        bird.move()
    assert bird.y > 350
    assert bird.tilt >= -90


def test_pipe_collision_and_seeded_determinism() -> None:
    ensure_pygame_display(headless=True)
    assets = load_assets("missing_imgs")

    p1 = Pipe(300, assets.pipe, rng=random.Random(123))
    p2 = Pipe(300, assets.pipe, rng=random.Random(123))
    assert p1.height == p2.height

    # Bird placed directly in top pipe region should collide
    bird = Bird(p1.x + 10, max(10, p1.height - 40), assets.birds)
    assert p1.collide(bird) is True

    # Bird centered inside the gap should not collide
    bird_safe = Bird(p1.x + 10, p1.height + Pipe.GAP // 2, assets.birds)
    assert p1.collide(bird_safe) is False


def test_base_scrolls_and_bounds_check() -> None:
    ensure_pygame_display(headless=True)
    assets = load_assets("missing_imgs")
    base = Base(FLOOR_Y, assets.base)
    x1_init = base.x1
    base.move()
    assert base.x1 < x1_init

    bird_low = Bird(100, FLOOR_Y, assets.birds)
    assert is_out_of_bounds(bird_low) is True

    bird_high = Bird(100, -100, assets.birds)
    assert is_out_of_bounds(bird_high) is True


def test_neat_training_and_evaluation_smoke(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    config_path = repo_root / "config-feedforward.txt"
    model_out = tmp_path / "trained.pickle"

    winner, stats = train(
        config_file=config_path,
        generations=2,
        seed=7,
        save_path=model_out,
        headless=True,
        max_steps_per_gen=180,
        max_score_per_gen=3,
    )
    assert model_out.is_file()
    assert len(stats.most_fit_genomes) >= 1
    assert winner.fitness is not None

    hist = fitness_history(stats)
    assert len(hist["best"]) == len(hist["mean"]) == len(hist["stdev"]) >= 1
    plot_path = plot_training_curve(stats, tmp_path / "curve.png")
    assert plot_path.is_file() and plot_path.stat().st_size > 0

    loaded = load_network(model_out)
    assert isinstance(loaded, neat.nn.FeedForwardNetwork)

    summary = evaluate_network(
        loaded,
        episodes=2,
        seed=99,
        max_score=3,
        max_steps=180,
        headless=True,
    )
    assert len(summary.episodes) == 2
    assert summary.mean_steps > 0


def test_cli_sweep_reports_per_seed_results(tmp_path: Path) -> None:
    import json

    from neat_flappy.cli import main

    repo_root = Path(__file__).resolve().parents[1]
    out_json = tmp_path / "sweep.json"
    out_png = tmp_path / "sweep.png"
    rc = main(
        [
            "sweep",
            "--config", str(repo_root / "config-feedforward.txt"),
            "--seeds", "2",
            "--generations", "3",
            "--max-steps", "150",
            "--max-score", "2",
            "--plot", str(out_png),
            "--json-out", str(out_json),
        ]
    )
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data["runs"]) == 2
    assert all(1 <= r["generations_to_solve"] <= 3 for r in data["runs"])
    assert out_png.is_file()
