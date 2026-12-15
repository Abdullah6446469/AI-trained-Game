"""NEAT training, deterministic multi-episode evaluation, and policy replay."""

from __future__ import annotations

import pickle
import random
from dataclasses import dataclass
from pathlib import Path

import neat
import numpy as np
import pygame

from neat_flappy.assets import FLOOR_Y, WIN_WIDTH, ensure_pygame_display, load_assets
from neat_flappy.game import Base, Bird, Pipe, draw_window, is_out_of_bounds


@dataclass(frozen=True)
class EpisodeResult:
    """Metrics recorded from a single policy evaluation episode."""

    seed: int
    score: int
    steps: int
    survived_limit: bool


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregate benchmark statistics across multiple evaluation episodes."""

    episodes: list[EpisodeResult]
    mean_score: float
    std_score: float
    min_score: int
    max_score: int
    mean_steps: float


def load_network(model_path: str | Path) -> neat.nn.FeedForwardNetwork:
    """Load a serialized ``neat.nn.FeedForwardNetwork`` from disk."""
    with Path(model_path).open("rb") as fh:
        net = pickle.load(fh)
    if not isinstance(net, neat.nn.FeedForwardNetwork):
        raise TypeError(f"Expected FeedForwardNetwork in {model_path}, got {type(net)!r}")
    return net


def evaluate_network(
    net: neat.nn.FeedForwardNetwork,
    episodes: int = 5,
    seed: int = 42,
    max_score: int = 50,
    max_steps: int = 5000,
    headless: bool = True,
    render: bool = False,
    fps: int = 30,
    imgs_dir: str | Path = "imgs",
) -> EvaluationSummary:
    """Evaluate a trained NEAT feedforward policy over ``episodes`` seeded rollouts."""
    win = ensure_pygame_display(headless=headless or not render)
    assets = load_assets(imgs_dir)
    clock = pygame.time.Clock()
    results: list[EpisodeResult] = []

    for ep in range(episodes):
        ep_seed = seed + ep
        rng = random.Random(ep_seed)
        bird = Bird(230, 350, assets.birds)
        base = Base(FLOOR_Y, assets.base)
        pipes = [Pipe(700, assets.pipe, rng=rng)]
        score = 0
        steps = 0

        while steps < max_steps and score < max_score:
            steps += 1
            if render and not headless:
                clock.tick(fps)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        raise SystemExit(0)

            pipe_ind = 0
            if len(pipes) > 1 and bird.x > pipes[0].x + pipes[0].pipe_top.get_width():
                pipe_ind = 1

            bird.move()
            target = pipes[pipe_ind]
            output = net.activate(
                (bird.y, abs(bird.y - target.height), abs(bird.y - target.bottom))
            )
            if output[0] > 0.5:
                bird.jump()

            base.move()

            rem: list[Pipe] = []
            add_pipe = False
            crashed = False
            for pipe in pipes:
                pipe.move()
                if pipe.collide(bird):
                    crashed = True
                    break
                if pipe.x + pipe.pipe_top.get_width() < 0:
                    rem.append(pipe)
                if not pipe.passed and pipe.x < bird.x:
                    pipe.passed = True
                    add_pipe = True

            if crashed or is_out_of_bounds(bird):
                break

            if add_pipe:
                score += 1
                pipes.append(Pipe(WIN_WIDTH, assets.pipe, rng=rng))

            for pipe in rem:
                pipes.remove(pipe)

            if render and not headless:
                draw_window(win, assets, [bird], pipes, base, score, gen=1, pipe_ind=pipe_ind)

        results.append(
            EpisodeResult(
                seed=ep_seed,
                score=score,
                steps=steps,
                survived_limit=(score >= max_score or steps >= max_steps),
            )
        )

    scores = np.array([r.score for r in results], dtype=float)
    steps_arr = np.array([r.steps for r in results], dtype=float)
    return EvaluationSummary(
        episodes=results,
        mean_score=float(scores.mean()),
        std_score=float(scores.std()),
        min_score=int(scores.min()),
        max_score=int(scores.max()),
        mean_steps=float(steps_arr.mean()),
    )


def train(
    config_file: str | Path,
    generations: int = 20,
    seed: int = 42,
    save_path: str | Path = "best.pickle",
    headless: bool = True,
    max_steps_per_gen: int = 2500,
    max_score_per_gen: int = 50,
    fps: int = 30,
    imgs_dir: str | Path = "imgs",
    draw_lines: bool = False,
) -> tuple[neat.DefaultGenome, neat.StatisticsReporter]:
    """Train a NEAT population to play Flappy Bird and save the winning network."""
    random.seed(seed)
    win = ensure_pygame_display(headless=headless)
    assets = load_assets(imgs_dir)
    clock = pygame.time.Clock()

    config = neat.config.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(config_file),
    )

    gen_counter = 0

    def eval_genomes(genomes: list[tuple[int, neat.DefaultGenome]], cfg: neat.Config) -> None:
        nonlocal gen_counter
        gen_counter += 1
        rng = random.Random(seed + gen_counter)

        nets: list[neat.nn.FeedForwardNetwork] = []
        birds: list[Bird] = []
        ge: list[neat.DefaultGenome] = []

        for _, genome in genomes:
            genome.fitness = 0.0
            nets.append(neat.nn.FeedForwardNetwork.create(genome, cfg))
            birds.append(Bird(230, 350, assets.birds))
            ge.append(genome)

        base = Base(FLOOR_Y, assets.base)
        pipes = [Pipe(700, assets.pipe, rng=rng)]
        score = 0
        steps = 0

        while birds and steps < max_steps_per_gen and score < max_score_per_gen:
            steps += 1
            if not headless:
                clock.tick(fps)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        raise SystemExit(0)

            pipe_ind = 0
            if len(pipes) > 1 and birds[0].x > pipes[0].x + pipes[0].pipe_top.get_width():
                pipe_ind = 1

            target = pipes[pipe_ind]
            for idx, bird in enumerate(birds):
                ge[idx].fitness += 0.1
                bird.move()
                output = nets[idx].activate(
                    (bird.y, abs(bird.y - target.height), abs(bird.y - target.bottom))
                )
                if output[0] > 0.5:
                    bird.jump()

            base.move()

            rem: list[Pipe] = []
            add_pipe = False
            dead_indices: set[int] = set()

            for pipe in pipes:
                pipe.move()
                for idx, bird in enumerate(birds):
                    if idx not in dead_indices and pipe.collide(bird):
                        ge[idx].fitness -= 1.0
                        dead_indices.add(idx)

                if pipe.x + pipe.pipe_top.get_width() < 0:
                    rem.append(pipe)
                if not pipe.passed and birds and pipe.x < birds[0].x:
                    pipe.passed = True
                    add_pipe = True

            for idx, bird in enumerate(birds):
                if idx not in dead_indices and is_out_of_bounds(bird):
                    dead_indices.add(idx)

            if dead_indices:
                alive_mask = [i for i in range(len(birds)) if i not in dead_indices]
                birds = [birds[i] for i in alive_mask]
                nets = [nets[i] for i in alive_mask]
                ge = [ge[i] for i in alive_mask]

            if add_pipe:
                score += 1
                for genome in ge:
                    genome.fitness += 5.0
                pipes.append(Pipe(WIN_WIDTH, assets.pipe, rng=rng))

            for pipe in rem:
                pipes.remove(pipe)

            if not headless:
                draw_window(
                    win,
                    assets,
                    birds,
                    pipes,
                    base,
                    score,
                    gen=gen_counter,
                    pipe_ind=pipe_ind,
                    draw_lines=draw_lines,
                )

    population = neat.Population(config)
    population.add_reporter(neat.StdOutReporter(False))
    stats = neat.StatisticsReporter()
    population.add_reporter(stats)

    winner = population.run(eval_genomes, generations)
    winner_net = neat.nn.FeedForwardNetwork.create(winner, config)

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        pickle.dump(winner_net, fh)

    return winner, stats
