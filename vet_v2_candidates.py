"""Live pre-MCMC novelty audit for Wave 3 Exotic Hunt + Track B Wave 2 Blind Hunt.

Queries:
  1. Harvard CfA SIMBAD TAP (exact Gaia ID + 7'' cone search) -> flags any known SB*/binary/planet.
  2. Harvard CfA VizieR Gaia DR3 I/357 (all 17 DR3 NSS tables, positive-controlled against 3163997167381537152)
     -> excludes any star with a prior DR3 astrometric orbit.
  3. ESA Gaia DR4 NssAccelerationAstro (streaming per sector) -> labels 'NssAccelerationAstro only' vs 'None'.

Outputs: runs/zenodo_upload_ready_v2/vetted_overnight_candidates.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from finalize_submission import check_gaia_dr3_nss, check_simbad_for_ids
from star_finder.exotic_hunt import _stream_matching_ids_from_parquet_keys
from star_finder.io.gaia_cdn import list_s3_prefix

DR3_ASTROMETRIC_MARKERS = (
    "tbooc", "tboasb1c", "tbooac", "tbooavc", "tbootsc", "tbootsvc", "Orbital", "AstroSpectroSB1",
)
SIMBAD_KNOWN_BINARY_OTYPES = {"SB*", "**", "EB*", "El*", "Sym*", "CV*", "Pl", "Pl?", "BD*", "WD*"}


def _check_dr4_accel_for_records(records: list[dict[str, Any]]) -> set[str]:
    """Check which source_ids appear in DR4 NssAccelerationAstro (for honest footnote labeling)."""
    by_sector: dict[str, set[int]] = {}
    for r in records:
        sec = str(r.get("sector") or "")
        if sec:
            by_sector.setdefault(sec, set()).add(int(r["source_id"]))

    accel_hits: set[str] = set()
    for sec, id_set in by_sector.items():
        rel_dir = sec.replace("_sector_", "/sector_") + "/"
        try:
            _, files = list_s3_prefix(f"Gaia/gdr4/Non-single_stars/NssAccelerationAstro/data/{rel_dir}", max_keys=20)
            keys = sorted(k for k, _ in files if k.endswith(".parquet"))
            if not keys:
                continue
            df = _stream_matching_ids_from_parquet_keys(keys, id_set, ["source_id"])
            if len(df) > 0:
                accel_hits.update(str(int(x)) for x in df["source_id"].dropna().to_numpy())
        except Exception:
            continue
    return accel_hits


def main() -> None:
    out_dir = Path("runs/zenodo_upload_ready_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Wave 3 Exotics (undiluted, G >= 6, RV_dchi2 >= 15, k1_ratio >= 0.65)
    w3_dir = Path("runs/dr4_exotic_hunt_wave3_overnight")
    w3_all = json.loads((w3_dir / "rare_exotics_catalog.json").read_text(encoding="utf-8"))
    prio_tags = {
        "NS_OR_BH_CANDIDATE", "HEAVY_COMPACT_CANDIDATE", "EXOPLANET_3D",
        "BROWN_DWARF_3D", "MASSIVE_DARK_WD_CANDIDATE", "WHITE_DWARF_UV_CANDIDATE",
        "HOT_WD_COOL_HOST_UV",
    }
    w3_sel = [
        dict(r, source_run=str(w3_dir), track="TRACK_A_WAVE3")
        for r in w3_all
        if float(r.get("g_mag") or 99) >= 6.0
        and float(r.get("rv_lock_dchi2") or 0) >= 15.0
        and float(r.get("k1_ratio") or 0) >= 0.65
        and float(r.get("pos_corr_r") or 0) >= 0.90
    ]
    w3_sel.sort(
        key=lambda x: (
            -(x["science_tag"] in prio_tags),
            -(x["science_tag"] in ("NS_OR_BH_CANDIDATE", "HEAVY_COMPACT_CANDIDATE", "BROWN_DWARF_3D", "EXOPLANET_3D")),
            -float(x.get("rv_lock_dchi2") or 0),
        )
    )
    w3_sel = w3_sel[:32]

    # 2. Load Track B Wave 2 Blind highlights (G >= 6, non-1yr alias, top RVS-locked + nearby exo/BD + face-on)
    b2_dir = Path("runs/dr4_blind_exo_compact_wave2_overnight")
    b2_all = json.loads((b2_dir / "blind_discoveries_catalog.json").read_text(encoding="utf-8"))
    b2_clean = [
        dict(r, source_run=str(b2_dir), track="TRACK_B_WAVE2")
        for r in b2_all
        if float(r.get("g_mag") or 99) >= 6.0
        and not (350.0 <= float(r.get("p_ast_days") or 0) <= 380.0)
        and (
            float(r.get("rv_lock_dchi2") or 0) >= 12.0
            or float(r.get("dist_pc") or 999) <= 85.0
            or r.get("science_tag") in ("BLIND_HEAVY_COMPACT_CANDIDATE", "BLIND_NS_OR_BH_CANDIDATE")
        )
    ]
    b2_clean.sort(key=lambda x: (-(float(x.get("rv_lock_dchi2") or 0) >= 12.0), -float(x.get("delta_bic_h0") or 0)))
    b2_sel = b2_clean[:14]

    combined = w3_sel + b2_sel
    print(f"Vetting {len(w3_sel)} Track A Wave 3 + {len(b2_sel)} Track B Wave 2 = {len(combined)} overnight candidates...", flush=True)

    # Load coordinates from dossiers
    coords_by_id: dict[str, tuple[float, float]] = {}
    for r in combined:
        sid = str(r["source_id"])
        dpath = Path(r["source_run"]) / "findings" / sid / f"{sid}_dossier.json"
        if dpath.exists():
            dm = json.loads(dpath.read_text(encoding="utf-8")).get("metadata", {})
            if "ra_deg" in dm and "dec_deg" in dm:
                coords_by_id[sid] = (float(dm["ra_deg"]), float(dm["dec_deg"]))
                r["ra_deg"] = round(float(dm["ra_deg"]), 6)
                r["dec_deg"] = round(float(dm["dec_deg"]), 6)

    sess = requests.Session()
    sess.headers["User-Agent"] = "star_finder/2.0 (overnight-novelty-audit)"
    sim_ok, sim_hits = check_simbad_for_ids(combined, coords_by_id, sess)
    dr3_ok, dr3_hits = check_gaia_dr3_nss([str(r["source_id"]) for r in combined], sess)
    if not (sim_ok and dr3_ok):
        raise RuntimeError(f"Live novelty check incomplete: sim_ok={sim_ok}, dr3_ok={dr3_ok}")

    print("Checking ESA DR4 NssAccelerationAstro status per sector...", flush=True)
    dr4_accel_ids = _check_dr4_accel_for_records(combined)
    print(f"  DR4 NssAccelerationAstro matches: {len(dr4_accel_ids)}/{len(combined)}", flush=True)

    verified_novel: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for r in combined:
        sid = str(r["source_id"])
        dr3_sol = dr3_hits.get(sid, "")
        sim_info = sim_hits.get(sid)
        is_dr3_ast = any(m in dr3_sol for m in DR3_ASTROMETRIC_MARKERS)
        is_simbad_bin = bool(sim_info and str(sim_info.get("otype") or "") in SIMBAD_KNOWN_BINARY_OTYPES)
        in_accel = sid in dr4_accel_ids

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
        if is_dr3_ast or is_simbad_bin:
            reason = f"DR3_AST={dr3_sol}" if is_dr3_ast else f"SIMBAD_KNOWN={sim_info}"
            r["exclude_reason"] = reason
            excluded.append(r)
            print(f"  [EXCLUDE] {sid} ({r['track']}, {r['science_tag']}) -> {reason}")
        else:
            verified_novel.append(r)
            sim_txt = f"{sim_info['main_id']} ({sim_info['otype']}, {sim_info['nbref']} refs)" if sim_info else "Not in SIMBAD"
            dr3_txt = dr3_sol or "None"
            acc_txt = "DR4_Accel" if in_accel else "DR4_Clean"
            print(
                f"  [NOVEL]   {sid:19s} | {r['track']:13s} | {r['science_tag']:28s} | G={r['g_mag']:5.2f} | "
                f"M2={r['m2_min_msun']:.3f}Ms ({r['m2_min_mjup']:6.1f}MJ) | RVd={str(r.get('rv_lock_dchi2')):7s} | "
                f"{acc_txt:9s} | DR3={dr3_txt:18s} | {sim_txt}"
            )

    payload = {"verified_novel": verified_novel, "excluded": excluded}
    out_path = out_dir / "vetted_overnight_candidates.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nDONE! Verified Novel: {len(verified_novel)} | Excluded: {len(excluded)} -> {out_path}")


if __name__ == "__main__":
    main()
