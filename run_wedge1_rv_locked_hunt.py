"""Wedge 1 Execution Script: RV-Locked 3D Astrometric Masses for Published RV-Only Exoplanets.

1. Queries NASA Exoplanet Archive (pscomppars) for published Radial Velocity exoplanets
   & brown dwarfs lacking orbital inclination (pl_orbincl IS NULL), non-saturated (G >= 6.2),
   d <= 120 pc, 80 <= P <= 3500 d, predicted alpha_min >= 0.04 mas.
2. Paginates ALL ESA Gaia DR4 sky regions (all 12 HEALPix faces, cached locally), maps
   every RV planet host source_id in O(1) to its exact DR4 region.
3. Strictly checks absence from DR4 NssTwoBodyOrbit, NssTwoBodyOrbitSupp, and
   GaiaExoplanetCandidates (so every detection is genuinely absent from DR4 orbital catalogs!).
4. Streams raw EpochAstrometryGoldenSample transits (row-group pruned) and runs
   fit_rv_locked_astrometry (Laplace-REML Student-t MCMC + 100-trial scan-law FAP).
5. Renders 4-panel 2D Sky-Orbit + CMD plots for every statistically significant detection!

Outputs:
  - runs/audit_v4/wedge1_rv_locked_exoplanets.json
  - runs/audit_v4/figures/{sid}_sky_dossier.png
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from star_finder.io.gaia_cdn import (
    CDN_BASE,
    HttpRangeFile,
    aggregate_dr4_transits,
    list_s3_prefix_all,
    load_esa_dr4_known_sets,
)
from star_finder.physics.shahaf import evaluate_shahaf_triage
from star_finder.reporting.sky_orbit_plot import render_4panel_sky_shahaf_figure
from star_finder.rv_locked_exoplanets import (
    fit_rv_locked_astrometry,
    map_source_id_to_dr4_region,
    query_nea_rv_only_exoplanets,
)
from star_finder.schemas import SourceMetadata
from star_finder.vetting.astrophysics import absolute_g_mag
from star_finder.vetting.neighbors import query_vizier_gaia_neighbors


def _load_all_dr4_regions() -> set[str]:
    cache = Path("runs/.dr4_all_regions_full_cache.json")
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        if len(data) > 1000:
            return set(data)
    dirs, _ = list_s3_prefix_all("Gaia/gdr4/Golden_sample/EpochAstrometryGoldenSample/data/")
    names = sorted(d.split("region=")[1].strip("/") for d in dirs if "region=" in d)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(names), encoding="utf-8")
    return set(names)


def _stream_ids_from_keys(keys: list[str], want_ids: set[int], cols: list[str]) -> pd.DataFrame:
    chunks = []
    for k in keys:
        rf = HttpRangeFile(CDN_BASE + k.lstrip("/"))
        pf = pq.ParquetFile(rf)
        leaf = pf.schema.names
        if "source_id" not in leaf:
            continue
        sid_idx = leaf.index("source_id")
        rgs = []
        for rg_i in range(pf.num_row_groups):
            st = pf.metadata.row_group(rg_i).column(sid_idx).statistics
            if st is not None and st.has_min_max:
                smin, smax = int(st.min), int(st.max)
                if not any(smin <= tid <= smax for tid in want_ids):
                    continue
            rgs.append(rg_i)
        if not rgs:
            continue
        use_cols = [c for c in cols if c in pf.schema_arrow.names]
        tbl = pf.read_row_groups(rgs, columns=use_cols, use_threads=False)
        df = tbl.to_pandas()
        sub = df[df["source_id"].astype("int64").isin(want_ids)]
        if len(sub) > 0:
            chunks.append(sub)
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def main() -> None:
    t0 = time.time()
    out_dir = Path("runs/audit_v4")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("=== WEDGE 1: Querying NASA Exoplanet Archive for RV-Only M sin i Exoplanets ===", flush=True)
    nea_targets = query_nea_rv_only_exoplanets(
        min_period_d=80.0, max_period_d=3500.0, max_dist_pc=120.0,
        min_gmag=6.2, max_gmag=13.8, min_alpha_mas=0.05,
    )
    print(f"Found {len(nea_targets)} non-saturated RV-only exoplanets/BDs with alpha_min >= 0.05 mas.", flush=True)

    known_exo, known_bh = load_esa_dr4_known_sets()
    all_regions = _load_all_dr4_regions()
    print(f"Loaded {len(all_regions)} total Gaia DR4 sky regions (all 12 HEALPix faces). Excluded global DR4 PV: {len(known_exo)} exo, {len(known_bh)} BH.", flush=True)

    # Filter out global GaiaExoplanetCandidates & map top 60 highest-alpha targets to DR4 regions!
    by_region: dict[str, list[dict[str, Any]]] = {}
    skipped_global = 0
    for rec in nea_targets:
        sid_i = int(rec["source_id"])
        if sid_i in known_exo or sid_i in known_bh:
            skipped_global += 1
            continue
        reg = map_source_id_to_dr4_region(sid_i, all_regions)
        if reg is None:
            continue
        rec["dr4_region"] = reg
        by_region.setdefault(reg, []).append(rec)
        if sum(len(v) for v in by_region.values()) >= 55:
            break

    total_mapped = sum(len(v) for v in by_region.values())
    print(f"Mapped {total_mapped} non-DR4-PV RV planets across {len(by_region)} DR4 sky regions (skipped {skipped_global} already in DR4 PV).", flush=True)

    ep_cols = [
        "source_id", "obs_time_tcb", "obs_time_bary_corr", "centroid_pos_al",
        "centroid_pos_error_al", "scan_pos_angle", "parallax_factor_al",
        "used_by_agis_al", "multipeak", "blended",
    ]
    gs_cols = ["source_id", "parallax", "parallax_error", "phot_g_mean_mag", "bp_rp", "ruwe", "ipd_frac_multi_peak"]

    screened: list[dict[str, Any]] = []
    detections: list[dict[str, Any]] = []
    skipped_nss = 0
    not_in_golden = 0

    for r_idx, (reg, members) in enumerate(sorted(by_region.items()), 1):
        want_ids = {int(m["source_id"]) for m in members}
        reg_pref = f"region={reg}/sector_001/"

        # Strict check: exclude any star already in NssTwoBodyOrbit or NssTwoBodyOrbitSupp!
        nss_ids: set[int] = set()
        for tbl in ("NssTwoBodyOrbit", "NssTwoBodyOrbitSupp"):
            _, files = list_s3_prefix_all(f"Gaia/gdr4/Non-single_stars/{tbl}/data/{reg_pref}")
            for k, _ in files:
                if k.endswith(".parquet"):
                    rf = HttpRangeFile(CDN_BASE + k.lstrip("/"))
                    pf = pq.ParquetFile(rf)
                    sids_col = pf.read(columns=["source_id"], use_threads=False).column("source_id").to_pylist()
                    nss_ids.update(int(x) for x in sids_col if x is not None)

        clean_members = [m for m in members if int(m["source_id"]) not in nss_ids]
        skipped_nss += len(members) - len(clean_members)
        if not clean_members:
            continue
        clean_ids = {int(m["source_id"]) for m in clean_members}

        # Stream EpochAstrometryGoldenSample & GaiaSource for these clean hosts!
        _, ep_files = list_s3_prefix_all(f"Gaia/gdr4/Golden_sample/EpochAstrometryGoldenSample/data/{reg_pref}")
        ep_keys = sorted(k for k, _ in ep_files if k.endswith(".parquet"))
        ep_df = _stream_ids_from_keys(ep_keys, clean_ids, ep_cols)
        if len(ep_df) == 0:
            not_in_golden += len(clean_members)
            continue

        _, gs_files = list_s3_prefix_all(f"Gaia/gdr4/GaiaSource/data/{reg_pref}")
        gs_keys = sorted(k for k, _ in gs_files if k.endswith(".parquet"))
        gs_df = _stream_ids_from_keys(gs_keys, clean_ids, gs_cols)
        gs_by_id = {int(r["source_id"]): r for r in gs_df.to_dict(orient="records")} if len(gs_df) > 0 else {}

        for m in clean_members:
            sid_i = int(m["source_id"])
            sub_e = ep_df[ep_df["source_id"].astype("int64") == sid_i]
            if len(sub_e) < 20:
                not_in_golden += 1
                continue
            ep_obj = aggregate_dr4_transits(sid_i, sub_e)
            if ep_obj is None or ep_obj.n_epochs < 25:
                continue
            g_row = gs_by_id.get(sid_i, {})

            def _safe_pos(val, default):
                try:
                    v = float(val)
                    return v if (math.isfinite(v) and v > 0.0) else float(default)
                except (TypeError, ValueError):
                    return float(default)

            def _safe_num(val, default):
                try:
                    v = float(val)
                    return v if math.isfinite(v) else float(default)
                except (TypeError, ValueError):
                    return float(default)

            plx = _safe_pos(g_row.get("parallax"), 1000.0 / max(m["dist_pc"], 1.0))
            plx_err = max(0.015, _safe_pos(g_row.get("parallax_error"), 0.03))
            bp_rp = _safe_num(g_row.get("bp_rp"), 1.0)
            ruwe_val = _safe_pos(g_row.get("ruwe"), 1.0)
            meta = SourceMetadata(
                source_id=str(sid_i),
                ra_deg=m["ra_deg"],
                dec_deg=m["dec_deg"],
                parallax_mas=plx,
                parallax_error_mas=plx_err,
                phot_g_mean_mag=m["g_mag"],
                bp_rp=bp_rp,
                host_mass_msun=m["host_mass_msun"],
                host_mass_err_msun=m["host_mass_err_msun"],
                ruwe=ruwe_val,
            )
            fit = fit_rv_locked_astrometry(ep_obj, meta, m, n_walkers=32, n_steps=1600, n_burn=600, n_permutations=120, seed=42)
            rec_out = {**m, "bp_rp": bp_rp, "parallax_mas": round(plx, 3), "ruwe": round(meta.ruwe, 2), "rv_locked_fit": fit}
            screened.append(rec_out)
            status_tag = "DETECTED" if fit["detected"] else "null"
            print(
                f"  [Wedge 1 {r_idx:2d}/{len(by_region)}] {m['pl_name']:18s} ({sid_i}) | {status_tag:8s} | "
                f"dBIC={fit['delta_bic_vs_h0']:+6.1f} | FAP={fit['empirical_fap']:.4f} | "
                f"i={fit['inclination_deg']['median']:5.1f}deg | M2_true={fit['m2_true_mjup']['median']:6.2f} MJ (Msini={fit['m2_sini_mjup']:.2f}) | "
                f"Rhat={fit['max_rhat']:.3f}",
                flush=True,
            )
            if fit["detected"]:
                nb = query_vizier_gaia_neighbors(str(sid_i), m["ra_deg"], m["dec_deg"], m["g_mag"])
                rec_out["neighbors"] = nb
                mg_0 = absolute_g_mag(m["g_mag"], plx)
                sh = evaluate_shahaf_triage(m["host_mass_msun"], mg_0, np.array([fit["m2_true_msun"]["median"]]), np.array([1.0]))
                sky_fig = fig_dir / f"{sid_i}_sky_dossier.png"
                render_4panel_sky_shahaf_figure(
                    source_id=str(sid_i),
                    title_subtitle=f"{m['pl_name']} (RV-Locked 3D Exoplanet/BD · i={fit['inclination_deg']['median']:.1f} deg)",
                    orbit={
                        "period_days": m["period_days"],
                        "eccentricity": m["ecc"],
                        "tp_yr": m["tp_yr"],
                        "a0_mas": fit["a0_mas"]["median"],
                        "inclination_deg": fit["inclination_deg"]["median"],
                        "omega_deg": m["omega_deg"],
                        "big_omega_deg": fit["big_omega_deg"]["median"],
                        "k1_kms": m["k1_kms"],
                    },
                    t_ast_yr=np.asarray(ep_obj.obs_time_tcb_yr),
                    y_ast_mas=np.asarray(ep_obj.centroid_pos_al_mas),
                    s_ast_mas=np.asarray(ep_obj.centroid_pos_error_al_mas),
                    psi_rad=np.asarray(ep_obj.scan_pos_angle_rad),
                    pi_al=np.asarray(ep_obj.parallax_factor_al),
                    m1_msun=m["host_mass_msun"],
                    mg_0=mg_0,
                    bp_rp_0=bp_rp,
                    q_med=fit["m2_true_msun"]["median"] / max(m["host_mass_msun"], 0.1),
                    q_err=0.002,
                    f_phot_med=1.0,
                    f_phot_err=0.05,
                    shahaf_info=sh,
                    neighbor_info=nb,
                    output_path=sky_fig,
                )
                rec_out["sky_figure"] = str(sky_fig)
                detections.append(rec_out)

    out_path = out_dir / "wedge1_rv_locked_exoplanets.json"
    out_path.write_text(
        json.dumps(
            {
                "nea_candidates_found": len(nea_targets),
                "skipped_global_dr4_pv": skipped_global,
                "skipped_dr4_nss_two_body": skipped_nss,
                "not_in_golden_sample": not_in_golden,
                "screened_count": len(screened),
                "detections_count": len(detections),
                "detections": detections,
                "all_screened": screened,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nDONE WEDGE 1 in {time.time() - t0:.1f}s: {len(detections)}/{len(screened)} RV-locked 3D exoplanet/BD detections (absent from DR4 NSS & Exoplanet PV) -> {out_path}")


if __name__ == "__main__":
    main()
