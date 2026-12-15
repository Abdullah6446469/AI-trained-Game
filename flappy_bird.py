"""Entrypoint wrapper preserving backward compatibility with `python flappy_bird.py`."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neat_flappy.cli import main  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) == 1:
        raise SystemExit(main(["train", "--config", "config-feedforward.txt", "--gui"]))
    raise SystemExit(main())
