from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from star_finder.exotic_hunt import run_exotic_dr4_hunt


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 40-sector zero-disk Rare-Exotic Gaia DR4 hunt.")
    parser.add_argument("--run-dir", default="runs/dr4_exotic_hunt_wave2_120s")
    parser.add_argument("--sectors", type=int, default=120)
    parser.add_argument("--skip-sectors", type=int, default=46)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-disk-mb", type=float, default=80.0)
    args = parser.parse_args()
    run_exotic_dr4_hunt(
        run_dir=Path(args.run_dir),
        max_sectors=args.sectors,
        skip_sectors=args.skip_sectors,
        workers=args.workers,
        max_disk_mb=args.max_disk_mb,
    )


if __name__ == "__main__":
    main()
