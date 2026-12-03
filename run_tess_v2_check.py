"""Run zero-disk NASA TESS light-curve verification on the new Wave 3 + Track B v2.0
flagship targets that have public TESS observations (to check for short-period eclipsing
inner binaries / hierarchical triples).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from star_finder.tess_check import analyze_tess_target

V2_TESS_SIDS = {
    "2168097777341080832",
    "3329576570482488192",
    "1929152425781479808",
    "1375772827723138944",
    "1991597092737686016",
}


def main() -> None:
    v2_root = Path("runs/zenodo_upload_ready_v2")
    rows = json.loads((v2_root / "catalog_joint_3d_orbits_v2.json").read_text(encoding="utf-8"))
    out_dir = v2_root / "tess_verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for rec in rows:
        sid = str(rec["source_id"])
        if sid not in V2_TESS_SIDS:
            continue
        src_run = Path(rec["source_run"])
        dpath = src_run / "findings" / sid / f"{sid}_dossier.json"
        dossier = json.loads(dpath.read_text(encoding="utf-8")) if dpath.exists() else {}
        res = analyze_tess_target(rec, dossier, out_dir)
        results.append(res)
        print(
            f"[TESS v2] DR4 {sid} (TIC {res.get('tic_id')}) | LCs={res.get('n_lightcurves')} "
            f"(sectors={res.get('sectors')}) | rms={res.get('rms_ppm')} ppm | {res.get('verdict', res.get('status'))}",
            flush=True,
        )
    (out_dir / "tess_v2_audit.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
