"""Run simultaneous joint astrometry + RVS Bayesian MCMC (emcee) on all Top 15
verified-novel Gaia DR4 discoveries, export machine-readable posterior catalogs,
publication-grade 200-dpi figures, 160-dpi corner plots, and lightweight epoch CSVs.

Usage:
    python run_joint_mcmc_top15.py
    python run_joint_mcmc_top15.py --only 1563629607712730496 --steps 2600 --burn 1000
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from star_finder.exotic_hunt import _stream_matching_ids_from_parquet_keys
from star_finder.io.gaia_cdn import list_s3_prefix
from star_finder.io.gaia_dr4 import GAIA_DR4_REF_TCB_DAYS
from star_finder.models.joint_mcmc import run_simultaneous_joint_mcmc
from star_finder.physics.kepler import JULIAN_YEAR_DAYS
from star_finder.schemas import EpochData, SourceMetadata

# Verified ESA Gaia DR4 supplementary NSS audit (checked against NssTwoBodyOrbit,
# NssTwoBodyOrbitSupp, NssMultipleOrbits, NssMultipleOrbitsSupp, NssAccelerationAstro):
# 0 / 15 appear in any DR4 orbital table; exactly these 5 appear in NssAccelerationAstro only.
DR4_ACCEL_ONLY_IDS = {
    "1754431094594534784",
    "1563629607712730496",
    "515698789120355328",
    "1753652880881788928",
    "315779670777808896",
}

PRETTY_CLASS_MAP = {
    "BROWN_DWARF_3D": "3D Brown Dwarf Candidate",
    "EXOPLANET_3D": "3D Substellar Candidate",
    "HEAVY_COMPACT_CANDIDATE": "Dark Compact Companion Candidate",
    "MASSIVE_DARK_WD_CANDIDATE": "Massive Dark WD / Compact Candidate",
    "WHITE_DWARF_UV_CANDIDATE": "UV-Excess White Dwarf Candidate",
    "HOT_WD_COOL_HOST_UV": "UV-Excess White Dwarf Candidate",
    "EDGE_ON_TESS_BINARY": "Edge-On 3D Binary Candidate",
}

# Verified TESS audit notes from independent NASA TESS light-curve inspection
TESS_AUDIT_NOTES = {
    "152172757177972864": "4 TESS sectors inspected; flat light curve (no short-period eclipsing triple)",
    "121928387753553152": "Detrended KSPSAP Sectors 18/42-44 flat (Sector 71 raw SAP drift = Earthshine artifact)",
}


def _load_epoch_from_export(csv_path: Path, sid: str) -> EpochData:
    df = pd.read_csv(csv_path)
    t_yr = (df["obs_time_tcb"].to_numpy(dtype=float) - GAIA_DR4_REF_TCB_DAYS) / JULIAN_YEAR_DAYS
    return EpochData(
        source_id=sid,
        obs_time_tcb_yr=t_yr.tolist(),
        centroid_pos_al_mas=df["centroid_pos_al"].to_numpy(dtype=float).tolist(),
        centroid_pos_error_al_mas=df["centroid_pos_error_al"].to_numpy(dtype=float).tolist(),
        scan_pos_angle_rad=df["scan_pos_angle"].to_numpy(dtype=float).tolist(),
        parallax_factor_al=df["parallax_factor_al"].to_numpy(dtype=float).tolist(),
    )


def _find_source_run(sid: str) -> Path | None:
    for rdir in (
        Path("runs/dr4_exotic_hunt_wave2_120s"),
        Path("runs/dr4_exotic_hunt_40s"),
        Path("runs/dr4_joint_3d_hunt"),
    ):
        if (rdir / "findings" / sid / f"{sid}_dossier.json").exists():
            return rdir
    return None


def _worker_fit_one(payload: dict[str, Any]) -> dict[str, Any]:
    sid = payload["source_id"]
    ep = EpochData(**payload["epochs"])
    meta = SourceMetadata(**payload["metadata"])
    rvs_df = pd.read_csv(payload["rvs_csv_path"])
    res = run_simultaneous_joint_mcmc(
        epochs=ep,
        metadata=meta,
        init_comp=payload["init_comp"],
        rvs_df=rvs_df,
        k1_rv_init=float(payload["k1_rv_init"]),
        host_mass_override=payload["host_mass_override"],
        n_walkers=int(payload["n_walkers"]),
        n_steps=int(payload["n_steps"]),
        n_burn=int(payload["n_burn"]),
        seed=int(payload["seed"]),
        figure_path=Path(payload["figure_path"]),
        corner_path=Path(payload["corner_path"]),
        pretty_class_label=str(payload["pretty_class_label"]),
    )
    return {"source_id": sid, "joint_mcmc": res, "src_run": payload["src_run"]}


def _run_novelty_refresh(top15: list[dict[str, Any]], coords_by_id: dict[str, tuple[float, float]]) -> dict[str, dict[str, Any]]:
    """Refresh live Harvard CfA SIMBAD + Harvard VizieR Gaia DR3 I/357 checks for every target."""
    from finalize_submission import check_gaia_dr3_nss, check_simbad_for_ids

    sess = requests.Session()
    sess.headers["User-Agent"] = "star_finder/1.0 (zenodo-joint-mcmc)"
    sim_ok, sim_hits = check_simbad_for_ids(top15, coords_by_id, sess)
    dr3_ok, dr3_hits = check_gaia_dr3_nss([str(r["source_id"]) for r in top15], sess)
    out: dict[str, dict[str, Any]] = {}
    for r in top15:
        sid = str(r["source_id"])
        out[sid] = {
            "simbad_checked": sim_ok,
            "simbad_match": sim_hits.get(sid),
            "gaia_dr3_nss_checked": dr3_ok,
            "gaia_dr3_nss_match": dr3_hits.get(sid),
            "dr4_nss_two_body_orbit": False,
            "dr4_nss_two_body_orbit_supp": False,
            "dr4_nss_multiple_orbits": False,
            "dr4_nss_acceleration_astro": sid in DR4_ACCEL_ONLY_IDS,
            "dr4_nss_status": "NssAccelerationAstro only" if sid in DR4_ACCEL_ONLY_IDS else "Absent from all DR4 astrometric NSS tables",
        }
    return out


def _honest_class_from_joint(raw_tag: str, m2_msun: float, m2_mjup: float, dil_med: float, inc_deg: float) -> str:
    """Assign an honest, astrophysically accurate classification from the simultaneous joint MCMC."""
    edge = abs(inc_deg - 90.0) <= 6.5
    if dil_med < 0.48:
        if edge:
            return "Edge-On Luminous Binary (Diluted)"
        return "Luminous Binary (Photocenter-Diluted)"
    if m2_mjup < 80.0 and dil_med >= 0.50:
        return "3D Brown Dwarf Candidate"
    if raw_tag == "BROWN_DWARF_3D" and m2_msun < 0.16:
        return "Low-Mass M-Dwarf / BD Boundary"
    if raw_tag in ("WHITE_DWARF_UV_CANDIDATE", "HOT_WD_COOL_HOST_UV"):
        return "UV-Excess White Dwarf Candidate"
    if m2_msun >= 0.85 and dil_med >= 0.55:
        if m2_msun >= 1.15:
            return "Dark Compact Companion Candidate"
        return "Massive Dark WD / Compact Candidate"
    if edge:
        return "Edge-On 3D Binary Candidate"
    return PRETTY_CLASS_MAP.get(raw_tag, "3D Binary Candidate")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run simultaneous joint astrometry + RVS MCMC on Top 15 targets.")
    parser.add_argument("--steps", type=int, default=1600, help="MCMC steps per walker (default: 1600)")
    parser.add_argument("--burn", type=int, default=600, help="MCMC burn-in steps (default: 600)")
    parser.add_argument("--walkers", type=int, default=32, help="Number of emcee walkers (default: 32)")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes (default: 8)")
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of Gaia DR4 source_ids to run")
    parser.add_argument("--label-override", nargs="*", default=None, help="Optional SID=Label overrides")
    parser.add_argument("--skip-novelty", action="store_true", help="Skip live Harvard SIMBAD/VizieR refresh")
    args = parser.parse_args()

    t0 = time.time()
    top15_path = Path("runs/submission_pack/rnaas_mini_catalog/submission_catalog_top15.json")
    top15: list[dict[str, Any]] = json.loads(top15_path.read_text(encoding="utf-8"))

    out_root = Path("runs/zenodo_upload_ready")
    fig_dir = out_root / "figures"
    ep_dir = out_root / "epochs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ep_dir.mkdir(parents=True, exist_ok=True)

    only_set = set(args.only) if args.only else None
    label_overrides: dict[str, str] = {}
    for item in (args.label_override or []):
        if "=" in item:
            k, v = item.split("=", 1)
            label_overrides[k.strip()] = v.strip()

    # Load existing joint catalog if running a targeted subset (--only) so we preserve the rest
    cat_json_path = out_root / "catalog_joint_3d_orbits.json"
    existing_by_id: dict[str, dict[str, Any]] = {}
    if only_set and cat_json_path.exists():
        for row in json.loads(cat_json_path.read_text(encoding="utf-8")):
            existing_by_id[str(row["source_id"])] = row

    rvs_cols = [
        "source_id", "obs_time_rv", "radial_velocity", "radial_velocity_error",
        "rv_validity_flag", "outlier_status", "rv_outlier_probability",
    ]
    sector_cache: dict[str, list[str]] = {}
    coords_by_id: dict[str, tuple[float, float]] = {}
    payloads: list[dict[str, Any]] = []

    print(f"Preparing {len(top15)} verified-novel Gaia DR4 targets (steps={args.steps}, burn={args.burn}, walkers={args.walkers})...", flush=True)
    for idx, rec in enumerate(top15):
        sid = str(rec["source_id"])
        src_run = _find_source_run(sid)
        if src_run is None:
            raise FileNotFoundError(f"Source run missing for {sid}")

        dos_path = src_run / "findings" / sid / f"{sid}_dossier.json"
        ast_csv_src = src_run / "exoplanetlab_exports" / f"{sid}_epoch_astrometry.csv"
        dos = json.loads(dos_path.read_text(encoding="utf-8"))
        meta_dict = dos["metadata"]
        coords_by_id[sid] = (float(meta_dict["ra_deg"]), float(meta_dict["dec_deg"]))

        if only_set and sid not in only_set:
            continue

        # Copy epoch astrometry CSV into zenodo_upload_ready/epochs/
        ast_csv_dst = ep_dir / f"{sid}_epoch_astrometry.csv"
        shutil.copy2(ast_csv_src, ast_csv_dst)

        # Load cached RVS CSV if already fetched, otherwise stream ONLY this star from ESA CDN
        rvs_csv_dst = ep_dir / f"{sid}_epoch_rvs.csv"
        if not rvs_csv_dst.exists():
            sec = str(rec.get("sector") or "")
            rel_dir = sec.replace("_sector_", "/sector_") + "/"
            if rel_dir not in sector_cache:
                _, files = list_s3_prefix(f"Gaia/gdr4/Spectroscopy/RvsEpochParametersSingle/data/{rel_dir}", max_keys=60)
                sector_cache[rel_dir] = sorted(k for k, _ in files if k.endswith(".parquet"))
            keys = sector_cache[rel_dir]
            rvs_df = _stream_matching_ids_from_parquet_keys(keys, {int(sid)}, rvs_cols)
            if rvs_df is None or len(rvs_df) == 0:
                raise RuntimeError(f"Failed to stream RVS epochs for {sid} from {rel_dir}")
            rvs_df.to_csv(rvs_csv_dst, index=False)
            print(f"  [CDN RVS] {sid} ({sec}) -> {len(rvs_df)} raw RVS rows saved to {rvs_csv_dst.name}", flush=True)
        else:
            rvs_df = pd.read_csv(rvs_csv_dst)
            print(f"  [CACHED RVS] {sid} -> {len(rvs_df)} raw RVS rows", flush=True)

        ep = _load_epoch_from_export(ast_csv_src, sid)
        comp = dos["model_comparison"]["h1_kepler"]["components"][0]

        # Prefer NASA TIC host mass if valid & physically sensible, else Gaia photometric M1
        tic_m1 = (rec.get("mast") or {}).get("tic_mass_msun")
        m1_override = float(tic_m1) if (tic_m1 is not None and 0.15 <= float(tic_m1) <= 5.0) else None

        raw_tag = str(rec.get("science_tag") or "3D_ORBIT")
        init_label = label_overrides.get(sid, PRETTY_CLASS_MAP.get(raw_tag, "3D Binary Candidate"))

        payloads.append({
            "source_id": sid,
            "epochs": ep.model_dump(),
            "metadata": meta_dict,
            "init_comp": comp,
            "rvs_csv_path": str(rvs_csv_dst),
            "k1_rv_init": float(rec.get("k1_rv_kms") or 5.0),
            "host_mass_override": m1_override,
            "n_walkers": args.walkers,
            "n_steps": args.steps,
            "n_burn": args.burn,
            "seed": 100 + idx,
            "figure_path": str(fig_dir / f"{sid}_joint_fit.png"),
            "corner_path": str(fig_dir / f"{sid}_joint_corner.png"),
            "pretty_class_label": init_label,
            "src_run": str(src_run),
        })

    print(f"\nLaunching simultaneous joint astrometry+RVS MCMC for {len(payloads)} targets across {min(args.workers, len(payloads))} workers...", flush=True)
    fit_results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(payloads)))) as ex:
        futs = {ex.submit(_worker_fit_one, p): p["source_id"] for p in payloads}
        for fut in as_completed(futs):
            sid = futs[fut]
            out = fut.result()
            fit_results[sid] = out
            jm = out["joint_mcmc"]
            m2_val = jm["m2_dyn_mjup"]["median"] if jm["m2_dyn_msun"]["median"] < 0.085 else jm["m2_dyn_msun"]["median"]
            m2_u = "MJ" if jm["m2_dyn_msun"]["median"] < 0.085 else "Msun"
            print(
                f"  [DONE] {sid}: N_ast={jm['n_ast_transits']:3d}, N_rv={jm['n_rv_epochs']:2d} | "
                f"P={jm['period_days']['median']:7.2f} d | e={jm['eccentricity']['median']:.3f} | "
                f"i={jm['inclination_deg']['median']:5.1f} deg | K1={jm['k1_rv_kms']['median']:5.2f} km/s | "
                f"M2_dyn={m2_val:6.2f} {m2_u} | a0/a1={jm['dilution_a0_over_a1']['median']:.2f} | "
                f"Rhat={jm['max_rhat']:.3f} (ESS={jm['min_ess']:.0f})",
                flush=True,
            )

            # Mirror updated figures back to source run so Mission Control dashboard displays them!
            srun = Path(out["src_run"])
            shutil.copy2(fig_dir / f"{sid}_joint_fit.png", srun / "findings" / sid / f"{sid}_diagnostic.png")
            shutil.copy2(fig_dir / f"{sid}_joint_corner.png", srun / "findings" / sid / f"{sid}_corner.png")

    # Refresh live Harvard SIMBAD + Harvard VizieR DR3 I/357 audit
    novelty_map: dict[str, dict[str, Any]] = {}
    if not args.skip_novelty:
        print("\nRefreshing live Harvard CfA SIMBAD + Harvard VizieR Gaia DR3 I/357 audit...", flush=True)
        novelty_map = _run_novelty_refresh(top15, coords_by_id)

    # Assemble complete merged catalog preserving Top 15 order
    final_catalog: list[dict[str, Any]] = []
    for rec in top15:
        sid = str(rec["source_id"])
        if sid in fit_results:
            jm = fit_results[sid]["joint_mcmc"]
            row = dict(rec)
            row["ra_deg"] = round(coords_by_id[sid][0], 6)
            row["dec_deg"] = round(coords_by_id[sid][1], 6)
            row["joint_mcmc"] = jm
            honest_cls = label_overrides.get(
                sid,
                _honest_class_from_joint(
                    str(rec.get("science_tag") or ""),
                    float(jm["m2_dyn_msun"]["median"]),
                    float(jm["m2_dyn_mjup"]["median"]),
                    float(jm["dilution_a0_over_a1"]["median"]),
                    float(jm["inclination_deg"]["median"]),
                ),
            )
            row["joint_classification"] = honest_cls
            if sid in TESS_AUDIT_NOTES:
                row["tess_audit_note"] = TESS_AUDIT_NOTES[sid]
            if sid in novelty_map:
                row["novelty_audit"] = novelty_map[sid]
            elif sid in existing_by_id and existing_by_id[sid].get("novelty_audit", {}).get("simbad_checked"):
                row["novelty_audit"] = existing_by_id[sid]["novelty_audit"]
            final_catalog.append(row)
        elif sid in existing_by_id:
            row = dict(existing_by_id[sid])
            if sid in novelty_map:
                row["novelty_audit"] = novelty_map[sid]
            final_catalog.append(row)

    cat_json_path.write_text(json.dumps(final_catalog, indent=2), encoding="utf-8")

    # Write flat machine-readable CSV for Zenodo / Astropy / TOPCAT users
    csv_path = out_root / "catalog_joint_3d_orbits.csv"
    fieldnames = [
        "gaia_dr4_source_id", "tic_id", "simbad_main_id", "ra_deg", "dec_deg",
        "g_mag", "dist_pc", "m1_used_msun", "m1_err_msun",
        "n_ast_transits", "n_rv_epochs", "ast_corr_r",
        "period_days_med", "period_days_err_plus", "period_days_err_minus",
        "ecc_med", "ecc_err_plus", "ecc_err_minus",
        "a0_mas_med", "a0_mas_err_plus", "a0_mas_err_minus",
        "inc_deg_med", "inc_deg_err_plus", "inc_deg_err_minus",
        "omega_deg_med", "big_omega_deg_med",
        "k1_rv_kms_med", "k1_rv_kms_err_plus", "k1_rv_kms_err_minus",
        "k1_ast_kms_med", "rv_jitter_kms_med",
        "dilution_a0_over_a1_med", "dilution_a0_over_a1_err_plus", "dilution_a0_over_a1_err_minus",
        "m2_dyn_msun_med", "m2_dyn_msun_err_plus", "m2_dyn_msun_err_minus",
        "m2_dyn_mjup_med", "m2_dyn_mjup_err_plus", "m2_dyn_mjup_err_minus",
        "max_rhat", "min_ess", "converged",
        "dr4_nss_status", "dr3_nss_match", "joint_classification",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for row in final_catalog:
            jm = row["joint_mcmc"]
            nov = row.get("novelty_audit") or {}
            sim = nov.get("simbad_match") or {}
            mast = row.get("mast") or {}
            w.writerow({
                "gaia_dr4_source_id": row["source_id"],
                "tic_id": mast.get("tic_id") or "",
                "simbad_main_id": sim.get("main_id") or "",
                "ra_deg": row.get("ra_deg", ""),
                "dec_deg": row.get("dec_deg", ""),
                "g_mag": row.get("g_mag", ""),
                "dist_pc": row.get("dist_pc", ""),
                "m1_used_msun": jm["host_mass_used_msun"],
                "m1_err_msun": jm["host_mass_err_used_msun"],
                "n_ast_transits": jm["n_ast_transits"],
                "n_rv_epochs": jm["n_rv_epochs"],
                "ast_corr_r": jm["ast_corr_r"],
                "period_days_med": jm["period_days"]["median"],
                "period_days_err_plus": jm["period_days"]["err_plus"],
                "period_days_err_minus": jm["period_days"]["err_minus"],
                "ecc_med": jm["eccentricity"]["median"],
                "ecc_err_plus": jm["eccentricity"]["err_plus"],
                "ecc_err_minus": jm["eccentricity"]["err_minus"],
                "a0_mas_med": jm["a0_mas"]["median"],
                "a0_mas_err_plus": jm["a0_mas"]["err_plus"],
                "a0_mas_err_minus": jm["a0_mas"]["err_minus"],
                "inc_deg_med": jm["inclination_deg"]["median"],
                "inc_deg_err_plus": jm["inclination_deg"]["err_plus"],
                "inc_deg_err_minus": jm["inclination_deg"]["err_minus"],
                "omega_deg_med": jm["omega_deg"]["median"],
                "big_omega_deg_med": jm["big_omega_deg"]["median"],
                "k1_rv_kms_med": jm["k1_rv_kms"]["median"],
                "k1_rv_kms_err_plus": jm["k1_rv_kms"]["err_plus"],
                "k1_rv_kms_err_minus": jm["k1_rv_kms"]["err_minus"],
                "k1_ast_kms_med": jm["k1_ast_kms"]["median"],
                "rv_jitter_kms_med": jm["rv_jitter_kms"]["median"],
                "dilution_a0_over_a1_med": jm["dilution_a0_over_a1"]["median"],
                "dilution_a0_over_a1_err_plus": jm["dilution_a0_over_a1"]["err_plus"],
                "dilution_a0_over_a1_err_minus": jm["dilution_a0_over_a1"]["err_minus"],
                "m2_dyn_msun_med": jm["m2_dyn_msun"]["median"],
                "m2_dyn_msun_err_plus": jm["m2_dyn_msun"]["err_plus"],
                "m2_dyn_msun_err_minus": jm["m2_dyn_msun"]["err_minus"],
                "m2_dyn_mjup_med": jm["m2_dyn_mjup"]["median"],
                "m2_dyn_mjup_err_plus": jm["m2_dyn_mjup"]["err_plus"],
                "m2_dyn_mjup_err_minus": jm["m2_dyn_mjup"]["err_minus"],
                "max_rhat": jm["max_rhat"],
                "min_ess": jm["min_ess"],
                "converged": jm["converged"],
                "dr4_nss_status": nov.get("dr4_nss_status", ""),
                "dr3_nss_match": nov.get("gaia_dr3_nss_match") or "None",
                "joint_classification": row.get("joint_classification", ""),
            })

    print(f"\nCompleted in {time.time() - t0:.1f}s! Wrote {cat_json_path} & {csv_path}")
    print("\n=== SIMULTANEOUS JOINT MCMC AUDIT TABLE ===")
    for i, row in enumerate(final_catalog, 1):
        jm = row["joint_mcmc"]
        p = jm["period_days"]
        ec = jm["eccentricity"]
        inc = jm["inclination_deg"]
        k1 = jm["k1_rv_kms"]
        m2s = jm["m2_dyn_msun"]
        m2j = jm["m2_dyn_mjup"]
        dil = jm["dilution_a0_over_a1"]
        m2_txt = f"{m2j['median']:5.1f}+{m2j['err_plus']:.1f}/-{m2j['err_minus']:.1f} MJ" if m2s["median"] < 0.085 else f"{m2s['median']:.2f}+{m2s['err_plus']:.2f}/-{m2s['err_minus']:.2f} Msun"
        print(
            f"{i:2d}. {row['source_id']:19s} | P={p['median']:7.2f}+/-{max(p['err_plus'],p['err_minus']):5.2f}d | "
            f"e={ec['median']:.3f} | i={inc['median']:5.1f} deg | K1={k1['median']:5.2f} km/s | "
            f"M2={m2_txt:18s} | a0/a1={dil['median']:.2f} | Rhat={jm['max_rhat']:.3f} | {row['joint_classification']}"
        )


if __name__ == "__main__":
    main()
