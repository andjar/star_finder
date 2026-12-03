"""Launch the star_finder Gaia DR4 Mission Control Web Dashboard (http://127.0.0.1:8765)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from star_finder.cli import main

if __name__ == "__main__":
    argv = ["dashboard", *sys.argv[1:]]
    raise SystemExit(main(argv))
