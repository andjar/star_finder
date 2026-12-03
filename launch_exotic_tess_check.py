from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from star_finder.tess_check import analyze_tess_target

run_dir = Path("runs/dr4_exotic_hunt_40s")
catalog = json.loads((run_dir / "rare_exotics_catalog.json").read_text(encoding="utf-8"))
out_dir = run_dir / "tess_verification"
out_dir.mkdir(parents=True, exist_ok=True)

results = []
for rec in catalog:
    sid = str(rec["source_id"])
    tess_cnt = int(rec.get("mast", {}).get("tess_obs_count") or 0)
    if tess_cnt <= 0:
        continue
    dossier_path = run_dir / "findings" / sid / f"{sid}_dossier.json"
    dossier = json.loads(dossier_path.read_text(encoding="utf-8")) if dossier_path.exists() else {}
    res = analyze_tess_target(rec, dossier, out_dir)
    results.append(res)
    print(
        f"[EXOTIC TESS] DR4 {sid} (TIC {res.get('tic_id')}) [{rec['science_tag']}] | "
        f"i={rec['inc_deg']:.1f}°, M2={rec['m2_min_msun']:.2f} Msun | "
        f"LCs={res.get('n_lightcurves')} (sectors {res.get('sectors')}) | "
        f"conj_covered={len(res.get('covered_conjunctions', []))} | {res.get('verdict', res.get('status'))}",
        flush=True,
    )

(out_dir / "exotic_tess_audit.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
