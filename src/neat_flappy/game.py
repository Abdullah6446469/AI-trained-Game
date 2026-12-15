"""Core Flappy Bird physics, collision masks, and rendering utilities.

Physics & gameplay structure adapted from Tech With Tim's NEAT Flappy Bird base
and refactored for deterministic seeded evaluation, bug-free collision loops,
and headless CI execution.
"""

from __future__ import annotations

import random

import pygame

from neat_flappy.assets import FLOOR_Y, WIN_HEIGHT, WIN_WIDTH, FlappyAssets


class Bird:
    """Flappy Bird agent with parabolic jump dynamics and pixel-mask collision."""

    MAX_ROTATION = 25
    ROT_VEL = 20
    ANIMATION_TIME = 5

    def __init__(self, x: float, y: float, imgs: tuple[pygame.Surface, ...]) -> None:
        self.x = x
        self.y = y
        self.imgs = imgs
        self.tilt = 0.0
        self.tick_count = 0
        self.vel = 0.0
        self.height = self.y
        self.img_count = 0
        self.img = self.imgs[0]

    def jump(self) -> None:
        """Apply upward impulse and reset jump tick reference."""
        self.vel = -10.5
        self.tick_count = 0
        self.height = self.y

    def move(self) -> None:
        """Advance bird position and tilt by one simulation step."""
        self.tick_count += 1
        displacement = self.vel * self.tick_count + 0.5 * 3.0 * (self.tick_count**2)

        if displacement >= 16:
            displacement = 16
        elif displacement < 0:
            displacement -= 2

        self.y += displacement

        if displacement < 0 or self.y < self.height + 50:
            if self.tilt < self.MAX_ROTATION:
                self.tilt = self.MAX_ROTATION
        else:
            if self.tilt > -90:
                self.tilt -= self.ROT_VEL

    def draw(self, win: pygame.Surface) -> None:
        """Animate wing cycle and draw rotated bird sprite onto surface."""
        self.img_count += 1

        if self.img_count <= self.ANIMATION_TIME:
            self.img = self.imgs[0]
        elif self.img_count <= self.ANIMATION_TIME * 2:
            self.img = self.imgs[1]
        elif self.img_count <= self.ANIMATION_TIME * 3:
            self.img = self.imgs[2]
        elif self.img_count <= self.ANIMATION_TIME * 4:
            self.img = self.imgs[1]
        elif self.img_count >= self.ANIMATION_TIME * 4 + 1:
            self.img = self.imgs[0]
            self.img_count = 0

        if self.tilt <= -80:
            self.img = self.imgs[1]
            self.img_count = self.ANIMATION_TIME * 2

        blit_rotate_center(win, self.img, (self.x, self.y), self.tilt)

    def get_mask(self) -> pygame.mask.Mask:
        """Return pixel-alpha collision mask for the current bird sprite."""
        return pygame.mask.from_surface(self.img)


class Pipe:
    """Scrolling vertical pipe obstacle with configurable gap and RNG."""

    GAP = 200
    VEL = 5

    def __init__(
        self,
        x: float,
        pipe_img: pygame.Surface,
        rng: random.Random | None = None,
    ) -> None:
        self.x = x
        self.rng = rng or random.Random()
        self.height = 0
        self.top = 0
        self.bottom = 0
        self.pipe_top = pygame.transform.flip(pipe_img, False, True)
        self.pipe_bottom = pipe_img
        self.top_mask = pygame.mask.from_surface(self.pipe_top)
        self.bottom_mask = pygame.mask.from_surface(self.pipe_bottom)
        self.passed = False
        self.set_height()

    def set_height(self) -> None:
        """Sample a pipe gap height within playable bounds."""
        self.height = self.rng.randrange(50, 450)
        self.top = self.height - self.pipe_top.get_height()
        self.bottom = self.height + self.GAP

    def move(self) -> None:
        """Shift pipe left by horizontal scroll velocity."""
        self.x -= self.VEL

    def draw(self, win: pygame.Surface) -> None:
        """Blit top and bottom pipe sprites onto surface."""
        win.blit(self.pipe_top, (self.x, self.top))
        win.blit(self.pipe_bottom, (self.x, self.bottom))

    def collide(self, bird: Bird) -> bool:
        """Check pixel-perfect overlap between bird mask and either pipe segment."""
        bird_mask = bird.get_mask()
        top_offset = (round(self.x - bird.x), round(self.top - bird.y))
        bottom_offset = (round(self.x - bird.x), round(self.bottom - bird.y))

        b_point = bird_mask.overlap(self.bottom_mask, bottom_offset)
        t_point = bird_mask.overlap(self.top_mask, top_offset)
        return bool(b_point or t_point)


class Base:
    """Scrolling ground plane rendered below the playfield."""

    VEL = 5

    def __init__(self, y: float, base_img: pygame.Surface) -> None:
        self.y = y
        self.img = base_img
        self.width = base_img.get_width()
        self.x1 = 0.0
        self.x2 = float(self.width)

    def move(self) -> None:
        """Advance dual ground tiles seamlessly."""
        self.x1 -= self.VEL
        self.x2 -= self.VEL
        if self.x1 + self.width < 0:
            self.x1 = self.x2 + self.width
        if self.x2 + self.width < 0:
            self.x2 = self.x1 + self.width

    def draw(self, win: pygame.Surface) -> None:
        """Draw both ground segments."""
        win.blit(self.img, (self.x1, self.y))
        win.blit(self.img, (self.x2, self.y))


def blit_rotate_center(
    surf: pygame.Surface,
    image: pygame.Surface,
    topleft: tuple[float, float],
    angle: float,
) -> None:
    """Rotate sprite around its bounding center and blit onto ``surf``."""
    rotated_image = pygame.transform.rotate(image, angle)
    new_rect = rotated_image.get_rect(center=image.get_rect(topleft=topleft).center)
    surf.blit(rotated_image, new_rect.topleft)


def draw_window(
    win: pygame.Surface,
    assets: FlappyAssets,
    birds: list[Bird],
    pipes: list[Pipe],
    base: Base,
    score: int,
    gen: int,
    pipe_ind: int,
    draw_lines: bool = False,
) -> None:
    """Render playfield, active birds, pipes, and score/generation HUD."""
    stat_font = pygame.font.SysFont("arial", 36, bold=True)
    win.blit(assets.bg, (0, 0))

    for pipe in pipes:
        pipe.draw(win)
    base.draw(win)

    for bird in birds:
        if draw_lines and pipes and pipe_ind < len(pipes):
            target = pipes[pipe_ind]
            bx = bird.x + bird.img.get_width() / 2
            by = bird.y + bird.img.get_height() / 2
            px = target.x + target.pipe_top.get_width() / 2
            pygame.draw.line(win, (220, 40, 40), (bx, by), (px, target.height), 2)
            pygame.draw.line(win, (220, 40, 40), (bx, by), (px, target.bottom), 2)
        bird.draw(win)

    score_label = stat_font.render(f"Score: {score}", True, (255, 255, 255))
    win.blit(score_label, (WIN_WIDTH - score_label.get_width() - 15, 10))

    gen_label = stat_font.render(f"Gen: {max(gen, 1)}", True, (255, 255, 255))
    win.blit(gen_label, (10, 10))

    alive_label = stat_font.render(f"Alive: {len(birds)}", True, (255, 255, 255))
    win.blit(alive_label, (10, 50))

    pygame.display.update()


def is_out_of_bounds(bird: Bird) -> bool:
    """Return True if the bird hits the ground plane or flies above the ceiling."""
    return bird.y + bird.img.get_height() - 10 >= FLOOR_Y or bird.y < -50


__all__ = [
    "FLOOR_Y",
    "WIN_HEIGHT",
    "WIN_WIDTH",
    "Base",
    "Bird",
    "Pipe",
    "blit_rotate_center",
    "draw_window",
    "is_out_of_bounds",
]
