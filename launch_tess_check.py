from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from star_finder.tess_check import run_tess_audit

if __name__ == "__main__":
    run_tess_audit(Path("runs/dr4_joint_3d_hunt"))
