from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from star_finder.blind_hunt import run_blind_astrometry_hunt


def main() -> None:
    parser = argparse.ArgumentParser(description="Track B: Zero-disk Blind Astrometry Exoplanet/Face-On Compact Hunter.")
    parser.add_argument("--run-dir", default="runs/dr4_blind_exo_compact_80s")
    parser.add_argument("--regions", type=int, default=80)
    parser.add_argument("--skip-regions", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-per-sector", type=int, default=30)
    parser.add_argument("--max-disk-mb", type=float, default=50.0)
    args = parser.parse_args()
    run_blind_astrometry_hunt(
        run_dir=Path(args.run_dir),
        max_regions=args.regions,
        skip_regions=args.skip_regions,
        workers=args.workers,
        max_targets_per_sector=args.max_per_sector,
        max_disk_mb=args.max_disk_mb,
    )


if __name__ == "__main__":
    main()
