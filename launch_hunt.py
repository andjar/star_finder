"""Run the low-disk (--stream-prune) highest-odds Gaia DR4 hunter from the command line."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from star_finder.cli import main

if __name__ == "__main__":
    argv = ["hunt", *sys.argv[1:]]
    raise SystemExit(main(argv))
