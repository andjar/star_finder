"""Run simultaneous joint astrometry + RVS Bayesian MCMC (emcee) on the 19 newly
verified-novel Wave 3 + Track B Wave 2 flagship candidates, merge them with the
10 dark-consistent Waves 1-2 joint MCMC posteriors, and export the v2.0 catalog
under runs/zenodo_upload_ready_v2/.

Usage:
    python run_joint_mcmc_v2.py
    python run_joint_mcmc_v2.py --only 4046066042842894848 --steps 3200 --burn 1200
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

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from run_joint_mcmc_top15 import (
    PRETTY_CLASS_MAP,
    _honest_class_from_joint,
    _load_epoch_from_export,
    _worker_fit_one,
)
from star_finder.exotic_hunt import _stream_matching_ids_from_parquet_keys
from star_finder.io.gaia_cdn import list_s3_prefix

# 10 verified-novel, dark-consistent targets carried over from Waves 1-2 (already converged!)
CARRYOVER_V1_IDS = [
    "224549037792719616",
    "152172757177972864",
    "121928387753553152",
    "1088876468413417984",
    "1263491490568880896",
    "315779670777808896",
    "1362692311548464256",
    "1563629607712730496",
    "515698789120355328",
    "1102758455550081920",
]

# 19 highest-impact newly verified-novel targets from Wave 3 + Track B Wave 2
NEW_V2_TARGET_IDS = [
    # Wave 3 Dark Compact Candidates (5)
    "3487173252878920832",
    "3758380199734920960",
    "4051628330348563840",
    "1865168854871575936",
    "3329576570482488192",
    # Wave 3 Massive Dark WD Candidates (6)
    "4046066042842894848",
    "3293973701075631488",
    "2168097777341080832",
    "2912947807716539648",
    "4044371553605262080",
    "2518407610777517312",
    # Wave 3 GALEX UV-Excess WD Candidates (3)
    "2791675003769950592",
    "2647108882782701824",
    "1991597092737686016",
    # Track B Wave 2 Blind RVS-Locked Highlights (5)
    "1929152425781479808",
    "1911195442392085888",
    "1375772827723138944",
    "1817326389521386112",
    "1033016020682107264",
]

BLIND_PRETTY_MAP = {
    "BLIND_WHITE_DWARF_UV_CANDIDATE": "UV-Excess White Dwarf Candidate",
    "BLIND_HOT_WD_COOL_HOST_UV": "UV-Excess White Dwarf Candidate",
    "BLIND_HEAVY_COMPACT_CANDIDATE": "Dark Compact Companion Candidate",
    "BLIND_NS_OR_BH_CANDIDATE": "Dark Compact Companion Candidate",
    "BLIND_BROWN_DWARF_CANDIDATE": "3D Brown Dwarf Candidate",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run simultaneous joint MCMC on Wave 3 + Track B Wave 2 v2.0 targets.")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--burn", type=int, default=750)
    parser.add_argument("--walkers", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--label-override", nargs="*", default=None)
    args = parser.parse_args()

    t0 = time.time()
    v1_root = Path("runs/zenodo_upload_ready")
    v2_root = Path("runs/zenodo_upload_ready_v2")
    fig_dir = v2_root / "figures"
    ep_dir = v2_root / "epochs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ep_dir.mkdir(parents=True, exist_ok=True)

    only_set = set(args.only) if args.only else None
    label_overrides: dict[str, str] = {}
    for item in (args.label_override or []):
        if "=" in item:
            k, v = item.split("=", 1)
            label_overrides[k.strip()] = v.strip()

    # Load vetted Wave 3 + Track B Wave 2 records
    vetted = json.loads((v2_root / "vetted_overnight_candidates.json").read_text(encoding="utf-8"))
    vetted_by_id = {str(r["source_id"]): r for r in vetted["verified_novel"]}

    # Load existing v2 catalog if running --only subset
    cat_json_path = v2_root / "catalog_joint_3d_orbits_v2.json"
    existing_v2: dict[str, dict[str, Any]] = {}
    if only_set and cat_json_path.exists():
        for row in json.loads(cat_json_path.read_text(encoding="utf-8")):
            existing_v2[str(row["source_id"])] = row

    # Carry over the 10 verified-novel Waves 1-2 records + figures + epochs cleanly
    v1_rows = json.loads((v1_root / "catalog_joint_3d_orbits.json").read_text(encoding="utf-8"))
    v1_by_id = {str(r["source_id"]): r for r in v1_rows}
    carryover_rows: list[dict[str, Any]] = []
    for sid in CARRYOVER_V1_IDS:
        row = dict(v1_by_id[sid])
        row.setdefault("campaign", "Waves 1-2")
        carryover_rows.append(row)
        for src, dst in (
            (v1_root / "figures" / f"{sid}_joint_fit.png", fig_dir / f"{sid}_joint_fit.png"),
            (v1_root / "figures" / f"{sid}_joint_corner.png", fig_dir / f"{sid}_joint_corner.png"),
            (v1_root / "epochs" / f"{sid}_epoch_astrometry.csv", ep_dir / f"{sid}_epoch_astrometry.csv"),
            (v1_root / "epochs" / f"{sid}_epoch_rvs.csv", ep_dir / f"{sid}_epoch_rvs.csv"),
        ):
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)

    # Stream raw RVS epochs for the 19 new targets (cached locally in epochs/)
    rvs_cols = [
        "source_id", "obs_time_rv", "radial_velocity", "radial_velocity_error",
        "rv_validity_flag", "outlier_status", "rv_outlier_probability",
    ]
    sector_cache: dict[str, list[str]] = {}
    payloads: list[dict[str, Any]] = []
    skipped_low_rv: list[str] = []

    print(f"Preparing {len(NEW_V2_TARGET_IDS)} newly verified-novel Wave 3 + Track B targets...", flush=True)
    for idx, sid in enumerate(NEW_V2_TARGET_IDS):
        if only_set and sid not in only_set:
            continue
        rec = vetted_by_id[sid]
        src_run = Path(rec["source_run"])
        dos_path = src_run / "findings" / sid / f"{sid}_dossier.json"
        ast_csv_src = src_run / "exoplanetlab_exports" / f"{sid}_epoch_astrometry.csv"
        dos = json.loads(dos_path.read_text(encoding="utf-8"))
        meta_dict = dos["metadata"]

        ast_csv_dst = ep_dir / f"{sid}_epoch_astrometry.csv"
        shutil.copy2(ast_csv_src, ast_csv_dst)

        rvs_csv_dst = ep_dir / f"{sid}_epoch_rvs.csv"
        if not rvs_csv_dst.exists():
            sec = str(rec.get("sector") or "")
            rel_dir = sec.replace("_sector_", "/sector_") + "/"
            if rel_dir not in sector_cache:
                _, files = list_s3_prefix(f"Gaia/gdr4/Spectroscopy/RvsEpochParametersSingle/data/{rel_dir}", max_keys=60)
                sector_cache[rel_dir] = sorted(k for k, _ in files if k.endswith(".parquet"))
            keys = sector_cache[rel_dir]
            rvs_df = _stream_matching_ids_from_parquet_keys(keys, {int(sid)}, rvs_cols)
            if rvs_df is None or len(rvs_df) < 5:
                print(f"  [SKIP LOW RVS] {sid} ({sec}) -> only {0 if rvs_df is None else len(rvs_df)} raw RVS rows", flush=True)
                skipped_low_rv.append(sid)
                continue
            rvs_df.to_csv(rvs_csv_dst, index=False)
            print(f"  [CDN RVS] {sid} ({sec}) -> {len(rvs_df)} raw RVS rows saved", flush=True)
        else:
            rvs_df = pd.read_csv(rvs_csv_dst)
            print(f"  [CACHED RVS] {sid} -> {len(rvs_df)} raw RVS rows", flush=True)

        ep = _load_epoch_from_export(ast_csv_src, sid)
        comp = dos["model_comparison"]["h1_kepler"]["components"][0]

        tic_m1 = (rec.get("mast") or {}).get("tic_mass_msun")
        m1_override = float(tic_m1) if (tic_m1 is not None and 0.15 <= float(tic_m1) <= 5.0) else None
        raw_tag = str(rec.get("science_tag") or "3D_ORBIT")
        init_label = label_overrides.get(
            sid,
            PRETTY_CLASS_MAP.get(raw_tag, BLIND_PRETTY_MAP.get(raw_tag, "3D Binary Candidate")),
        )
        k1_init = float(rec.get("k1_rv_kms") or rec.get("k1_ast_kms") or 5.0)

        payloads.append({
            "source_id": sid,
            "epochs": ep.model_dump(),
            "metadata": meta_dict,
            "init_comp": comp,
            "rvs_csv_path": str(rvs_csv_dst),
            "k1_rv_init": k1_init,
            "host_mass_override": m1_override,
            "n_walkers": args.walkers,
            "n_steps": args.steps,
            "n_burn": args.burn,
            "seed": 300 + idx,
            "figure_path": str(fig_dir / f"{sid}_joint_fit.png"),
            "corner_path": str(fig_dir / f"{sid}_joint_corner.png"),
            "pretty_class_label": init_label,
            "src_run": str(src_run),
        })

    print(f"\nRunning simultaneous joint astrometry+RVS MCMC for {len(payloads)} targets across {min(args.workers, max(1, len(payloads)))} workers...", flush=True)
    fit_results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(payloads)))) as ex:
        futs = {ex.submit(_worker_fit_one, p): p["source_id"] for p in payloads}
        for fut in as_completed(futs):
            sid = futs[fut]
            try:
                out = fut.result()
            except Exception as exc:
                print(f"  [FAIL] {sid}: {exc}", flush=True)
                continue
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
            # Mirror upgraded joint figures back to source run for Mission Control!
            srun = Path(out["src_run"])
            shutil.copy2(fig_dir / f"{sid}_joint_fit.png", srun / "findings" / sid / f"{sid}_diagnostic.png")
            shutil.copy2(fig_dir / f"{sid}_joint_corner.png", srun / "findings" / sid / f"{sid}_corner.png")

    # Assemble merged v2.0 catalog
    merged_rows: list[dict[str, Any]] = list(carryover_rows)
    for sid in NEW_V2_TARGET_IDS:
        if sid in fit_results:
            rec = dict(vetted_by_id[sid])
            jm = fit_results[sid]["joint_mcmc"]
            rec["joint_mcmc"] = jm
            rec["campaign"] = "Wave 3" if rec.get("track") == "TRACK_A_WAVE3" else "Blind Wave 2"
            raw_tag = str(rec.get("science_tag") or "").replace("BLIND_", "")
            honest_cls = label_overrides.get(
                sid,
                _honest_class_from_joint(
                    raw_tag,
                    float(jm["m2_dyn_msun"]["median"]),
                    float(jm["m2_dyn_mjup"]["median"]),
                    float(jm["dilution_a0_over_a1"]["median"]),
                    float(jm["inclination_deg"]["median"]),
                ),
            )
            rec["joint_classification"] = honest_cls
            merged_rows.append(rec)
        elif sid in existing_v2:
            merged_rows.append(existing_v2[sid])

    cat_json_path.write_text(json.dumps(merged_rows, indent=2), encoding="utf-8")

    # Also write flat CSV immediately
    csv_path = v2_root / "catalog_joint_3d_orbits_v2.csv"
    fieldnames = [
        "gaia_dr4_source_id", "campaign", "tic_id", "simbad_main_id", "ra_deg", "dec_deg",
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
        "galex_uv_excess", "tess_obs_count",
        "dr4_nss_status", "dr3_nss_match", "joint_classification",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for row in merged_rows:
            jm = row["joint_mcmc"]
            nov = row.get("novelty_audit") or {}
            sim = nov.get("simbad_match") or {}
            mast = row.get("mast") or {}
            w.writerow({
                "gaia_dr4_source_id": row["source_id"],
                "campaign": row.get("campaign", ""),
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
                "galex_uv_excess": bool(mast.get("galex_uv_excess")),
                "tess_obs_count": int(mast.get("tess_obs_count") or 0),
                "dr4_nss_status": nov.get("dr4_nss_status", ""),
                "dr3_nss_match": nov.get("gaia_dr3_nss_match") or "None",
                "joint_classification": row.get("joint_classification", ""),
            })

    print(f"\nCompleted in {time.time() - t0:.1f}s! Total v2.0 joint MCMC rows: {len(merged_rows)} (skipped low RVS: {skipped_low_rv})")
    print("\n=== v2.0 SIMULTANEOUS JOINT MCMC AUDIT TABLE ===")
    for i, row in enumerate(merged_rows, 1):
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
            f"{i:2d}. {row['source_id']:19s} [{row.get('campaign',''):12s}] | N={jm['n_ast_transits']:3d}/{jm['n_rv_epochs']:2d} | "
            f"P={p['median']:7.2f}d | e={ec['median']:.2f} | i={inc['median']:5.1f} | K1={k1['median']:5.1f} | "
            f"M2={m2_txt:18s} | a0/a1={dil['median']:.2f} | Rhat={jm['max_rhat']:.3f} | {row['joint_classification']}"
        )


if __name__ == "__main__":
    main()
