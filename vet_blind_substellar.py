"""Live Harvard SIMBAD + Harvard VizieR Gaia DR3 I/357 + ESA DR4 NssAccelerationAstro
novelty audit for all non-saturated (G >= 6) Track B astrometry-only exoplanet and
brown dwarf candidates from Blind Wave 1 (80s) + Blind Wave 2 (250s).

Outputs: runs/zenodo_upload_ready_v2/vetted_blind_substellar.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from finalize_submission import check_gaia_dr3_nss, check_simbad_for_ids
from vet_v2_candidates import (
    DR3_ASTROMETRIC_MARKERS,
    SIMBAD_KNOWN_BINARY_OTYPES,
    _check_dr4_accel_for_records,
)

# Already excluded: HD 8673 b (known calibration benchmark) and 1033016020682107264 (caught as diluted a0/a1=0.29 in joint MCMC)
PRE_EXCLUDE = {"317350357498173312", "1033016020682107264"}


def main() -> None:
    cands: list[dict[str, Any]] = []
    for camp, rdir in (
        ("Blind Wave 1", Path("runs/dr4_blind_exo_compact_80s")),
        ("Blind Wave 2", Path("runs/dr4_blind_exo_compact_wave2_overnight")),
    ):
        rows = json.loads((rdir / "blind_discoveries_catalog.json").read_text(encoding="utf-8"))
        for r in rows:
            sid = str(r["source_id"])
            if sid in PRE_EXCLUDE:
                continue
            if r.get("science_tag") not in ("BLIND_EXOPLANET_CANDIDATE", "BLIND_BROWN_DWARF_CANDIDATE"):
                continue
            if float(r.get("g_mag") or 99) < 6.0:
                continue
            rec = dict(r)
            rec["source_run"] = str(rdir)
            rec["campaign"] = camp
            cands.append(rec)

    coords_by_id: dict[str, tuple[float, float]] = {}
    for r in cands:
        sid = str(r["source_id"])
        dpath = Path(r["source_run"]) / "findings" / sid / f"{sid}_dossier.json"
        if dpath.exists():
            dos = json.loads(dpath.read_text(encoding="utf-8"))
            dm = dos.get("metadata", {})
            if "ra_deg" in dm and "dec_deg" in dm:
                coords_by_id[sid] = (float(dm["ra_deg"]), float(dm["dec_deg"]))
                r["ra_deg"] = round(float(dm["ra_deg"]), 6)
                r["dec_deg"] = round(float(dm["dec_deg"]), 6)
            r["dossier_summary"] = {
                "n_ast_transits": len(dos.get("epoch_summary", {}).get("obs_times", [])) or int(dm.get("n_epochs") or 0),
                "host_mass_msun": float(dm.get("host_mass_msun") or r.get("m1_msun") or 1.0),
                "host_mass_err_msun": float(dm.get("host_mass_err_msun") or 0.12),
                "posterior_summary": dos.get("posterior_summary"),
            }

    print(f"Vetting {len(cands)} non-saturated Track B astrometry-only exoplanet/BD candidates...", flush=True)
    sess = requests.Session()
    sess.headers["User-Agent"] = "star_finder/2.0 (blind-substellar-audit)"
    sim_ok, sim_hits = check_simbad_for_ids(cands, coords_by_id, sess)
    dr3_ok, dr3_hits = check_gaia_dr3_nss([str(r["source_id"]) for r in cands], sess)
    if not (sim_ok and dr3_ok):
        raise RuntimeError(f"Live novelty check failed: sim_ok={sim_ok}, dr3_ok={dr3_ok}")

    dr4_accel = _check_dr4_accel_for_records(cands)
    verified: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for r in cands:
        sid = str(r["source_id"])
        dr3_sol = dr3_hits.get(sid, "")
        sim_info = sim_hits.get(sid)
        is_dr3_ast = any(m in dr3_sol for m in DR3_ASTROMETRIC_MARKERS)
        is_simbad_known = bool(sim_info and str(sim_info.get("otype") or "") in SIMBAD_KNOWN_BINARY_OTYPES)
        in_accel = sid in dr4_accel

        r["novelty_audit"] = {
            "simbad_checked": True,
            "simbad_match": sim_info,
            "gaia_dr3_nss_checked": True,
            "gaia_dr3_nss_match": dr3_sol or None,
            "dr4_nss_two_body_orbit": False,
            "dr4_nss_two_body_orbit_supp": False,
            "dr4_nss_multiple_orbits": False,
            "dr4_nss_acceleration_astro": in_accel,
            "dr4_nss_status": "NssAccelerationAstro only" if in_accel else "Absent from all DR4 astrometric NSS tables",
        }
        if is_dr3_ast or is_simbad_known:
            reason = f"DR3_AST={dr3_sol}" if is_dr3_ast else f"SIMBAD_KNOWN={sim_info}"
            r["exclude_reason"] = reason
            excluded.append(r)
            print(f"  [EXCLUDE] {sid} ({r['science_tag']}) -> {reason}")
        else:
            verified.append(r)
            sim_txt = f"{sim_info['main_id']} ({sim_info['otype']}, {sim_info['nbref']} refs)" if sim_info else "Not in SIMBAD"
            print(
                f"  [NOVEL]   {sid:19s} | {r['science_tag']:28s} | G={r['g_mag']:5.2f} | d={r['dist_pc']:5.1f}pc | "
                f"P={r['p_ast_days']:6.1f}d | M2={r['m2_min_mjup']:5.1f}MJ | r={r['pos_corr_r']} | "
                f"{'DR4_Accel' if in_accel else 'DR4_Clean':9s} | DR3={dr3_sol or 'None':14s} | {sim_txt}"
            )

    out_path = Path("runs/zenodo_upload_ready_v2/vetted_blind_substellar.json")
    out_path.write_text(json.dumps({"verified_novel": verified, "excluded": excluded}, indent=2), encoding="utf-8")
    print(f"\nDONE! Verified Novel: {len(verified)} | Excluded: {len(excluded)} -> {out_path}")


if __name__ == "__main__":
    main()
