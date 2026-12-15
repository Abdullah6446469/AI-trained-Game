"""Sprite asset loader with procedural rendering fallback when imgs/ is absent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pygame

WIN_WIDTH = 600
WIN_HEIGHT = 800
FLOOR_Y = 730


@dataclass(frozen=True)
class FlappyAssets:
    """Container for game surfaces used during rendering and mask collision."""

    bg: pygame.Surface
    base: pygame.Surface
    pipe: pygame.Surface
    birds: tuple[pygame.Surface, pygame.Surface, pygame.Surface]


def ensure_pygame_display(headless: bool = False) -> pygame.Surface:
    """Initialize pygame display/surface safely in either GUI or headless mode."""
    if headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    if not pygame.get_init():
        pygame.init()
    if not pygame.font.get_init():
        pygame.font.init()

    if headless:
        return pygame.Surface((WIN_WIDTH, WIN_HEIGHT))
    return pygame.display.set_mode((WIN_WIDTH, WIN_HEIGHT))


def _make_procedural_background() -> pygame.Surface:
    surf = pygame.Surface((WIN_WIDTH, WIN_HEIGHT))
    for y in range(WIN_HEIGHT):
        t = y / WIN_HEIGHT
        r = int(112 + (190 - 112) * t)
        g = int(197 + (235 - 197) * t)
        b = int(206 + (245 - 206) * t)
        pygame.draw.line(surf, (r, g, b), (0, y), (WIN_WIDTH, y))
    return surf


def _make_procedural_base() -> pygame.Surface:
    width, height = WIN_WIDTH + 80, WIN_HEIGHT - FLOOR_Y + 40
    surf = pygame.Surface((width, height), pygame.SRCALPHA)
    surf.fill((222, 216, 149))
    pygame.draw.rect(surf, (115, 191, 46), (0, 0, width, 18))
    pygame.draw.line(surf, (85, 140, 32), (0, 18), (width, 18), 3)
    for x in range(0, width, 32):
        pygame.draw.polygon(
            surf,
            (157, 224, 91),
            [(x, 2), (x + 16, 2), (x + 8, 16), (x - 8, 16)],
        )
    return surf


def _make_procedural_pipe() -> pygame.Surface:
    width, height = 84, 520
    surf = pygame.Surface((width, height), pygame.SRCALPHA)
    pygame.draw.rect(surf, (84, 175, 48), (6, 26, width - 12, height - 26))
    pygame.draw.rect(surf, (124, 214, 80), (12, 26, 16, height - 26))
    pygame.draw.rect(surf, (58, 130, 32), (width - 20, 26, 14, height - 26))
    pygame.draw.rect(surf, (44, 88, 24), (6, 26, width - 12, height - 26), 3)
    # Pipe lip
    pygame.draw.rect(surf, (94, 190, 54), (0, 0, width, 30), border_radius=4)
    pygame.draw.rect(surf, (44, 88, 24), (0, 0, width, 30), 3, border_radius=4)
    return surf


def _make_procedural_bird(wing_offset: int) -> pygame.Surface:
    w, h = 48, 36
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    # Body
    pygame.draw.ellipse(surf, (248, 204, 48), (4, 4, 36, 28))
    pygame.draw.ellipse(surf, (80, 60, 10), (4, 4, 36, 28), 2)
    # Eye
    pygame.draw.circle(surf, (255, 255, 255), (30, 13), 6)
    pygame.draw.circle(surf, (20, 20, 20), (32, 13), 3)
    # Beak
    pygame.draw.polygon(surf, (240, 110, 40), [(36, 16), (47, 20), (36, 24)])
    # Wing
    pygame.draw.ellipse(surf, (255, 240, 160), (10, 14 + wing_offset, 16, 10))
    pygame.draw.ellipse(surf, (120, 90, 20), (10, 14 + wing_offset, 16, 10), 2)
    return surf


def load_assets(imgs_dir: str | Path = "imgs") -> FlappyAssets:
    """Load sprite PNGs from ``imgs_dir`` if all files exist, else build procedural sprites."""
    imgs_path = Path(imgs_dir)
    required = [
        imgs_path / "pipe.png",
        imgs_path / "bg.png",
        imgs_path / "base.png",
        imgs_path / "bird1.png",
        imgs_path / "bird2.png",
        imgs_path / "bird3.png",
    ]
    if all(p.is_file() for p in required):
        pipe_img = pygame.transform.scale2x(pygame.image.load(str(imgs_path / "pipe.png")))
        bg_img = pygame.transform.scale(
            pygame.image.load(str(imgs_path / "bg.png")), (WIN_WIDTH, 900)
        )
        base_img = pygame.transform.scale2x(pygame.image.load(str(imgs_path / "base.png")))
        birds = tuple(
            pygame.transform.scale2x(pygame.image.load(str(imgs_path / f"bird{i}.png")))
            for i in range(1, 4)
        )
        return FlappyAssets(bg=bg_img, base=base_img, pipe=pipe_img, birds=birds)  # type: ignore[arg-type]

    return FlappyAssets(
        bg=_make_procedural_background(),
        base=_make_procedural_base(),
        pipe=_make_procedural_pipe(),
        birds=(
            _make_procedural_bird(-3),
            _make_procedural_bird(0),
            _make_procedural_bird(3),
        ),
    )
