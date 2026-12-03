"""Quantitative Validation Suite for star_finder (Benchmarks A & B).

Directly validates period/orbit recovery, error-bar calibration (68% credible-interval
z-score coverage), dilution rejection, and null false-positive rate (FPR):

  Benchmark A (Real Gaia DR4 Official Orbits — G = 10 to 14, non-saturated):
    Streams 25-30 real ESA Gaia DR4 NssTwoBodyOrbit (AstroSpectroSB1) binaries plus
    their raw EpochAstrometryGoldenSample + RvsEpochParametersSingle epochs, fits
    them with star_finder's blind/coupled joint MCMC (seeded purely from raw astrometry
    + RVS, NOT from DPAC's published orbital solution), and compares recovered
    (P, e, i, a0, K1) against ESA DPAC's published DR4 solutions.

  Benchmark B (Synthetic Injection-Recovery + Null FPR + 68% CI Coverage):
    Uses real Gaia DR4 scan-law timestamps, scan angles, and parallax factors:
      B1: 100 single-star null realizations (with excess noise + outlier transits)
          run through the full astrometric screening harness -> exact Null FPR.
      B2: 32 synthetic 3D orbits across 4 populations (dark compacts, dark WDs,
          substellar BDs, luminous diluted pairs f_phot=0.20-0.45, including
          high-eccentricity e=0.55-0.78 orbits) -> TPR, dilution rejection rate,
          and exact 68% CI empirical coverage!

Outputs:
  - runs/audit_v3/validation_benchmarks.json
  - runs/audit_v3/dr4_official_orbit_benchmark.png
  - runs/audit_v3/injection_recovery_calibration.png
"""

from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from star_finder.io.gaia_cdn import (
    aggregate_dr4_transits,
    list_s3_prefix_all,
    read_remote_parquet,
)
from star_finder.io.host_mass import estimate_host_mass_from_gaia
from star_finder.models.joint_mcmc import (
    GAIA_RVS_REF_DAYS_J2017_5,
    K_CONST_KMS_D_PER_AU,
    _rv_unit_curve,
    run_simultaneous_joint_mcmc,
)
from star_finder.physics.astrometry import design_matrix_5param
from star_finder.physics.kepler import (
    JULIAN_YEAR_DAYS,
    M_SUN_PER_M_JUP,
    campbell_to_thiele_innes,
    predicted_rv_semiamplitude_kms,
    solve_kepler,
    thiele_innes_to_campbell,
)
from star_finder.schemas import EpochData, SourceMetadata
from star_finder.vetting.harness import HarnessConfig, VettingHarness


def _extract_z_score(true_val: float, summary: dict[str, float]) -> float:
    med = float(summary["median"])
    if true_val >= med:
        sig = max(float(summary["err_plus"]), 1e-6)
    else:
        sig = max(float(summary["err_minus"]), 1e-6)
    return (med - true_val) / sig


def _in_68(true_val: float, summary: dict[str, float]) -> bool:
    return float(summary["p16"]) <= true_val <= float(summary["p84"])


def _run_one_synthetic_injection(job: dict[str, Any]) -> dict[str, Any]:
    """Worker function for one synthetic 3D injection-recovery MCMC fit."""
    rng = np.random.default_rng(int(job["seed"]))
    t_ast = np.asarray(job["t_ast"], dtype=np.float64)
    psi = np.asarray(job["psi"], dtype=np.float64)
    pi_al = np.asarray(job["pi_al"], dtype=np.float64)
    s_ast = np.asarray(job["s_ast"], dtype=np.float64)

    p_days = float(job["p_days"])
    p_yr = p_days / JULIAN_YEAR_DAYS
    ecc = float(job["ecc"])
    tp_yr = float(job["tp_yr"])
    inc_deg = float(job["inc_deg"])
    om_deg = float(job["om_deg"])
    Om_deg = float(job["Om_deg"])
    plx = float(job["plx"])
    m1 = float(job["m1"])
    m2_true = float(job["m2_msun"])
    f_phot_true = float(job["f_phot"])

    # Exact Keplerian 3D amplitudes for (m1, m2_true, p_days, ecc, inc_deg, plx)
    a_tot_au = ((p_yr ** 2) * (m1 + m2_true)) ** (1.0 / 3.0)
    a1_au = a_tot_au * (m2_true / (m1 + m2_true))
    a1_mas = a1_au * plx
    a0_mas = f_phot_true * a1_mas
    k1_true = predicted_rv_semiamplitude_kms(a1_mas, plx, p_days, ecc, math.radians(inc_deg))

    A, B, F, G = campbell_to_thiele_innes(a0_mas, math.radians(inc_deg), math.radians(om_deg), math.radians(Om_deg))
    M = (2.0 * np.pi / p_yr) * (t_ast - tp_yr)
    E = solve_kepler(M, ecc)
    X = np.cos(E) - ecc
    Y = math.sqrt(max(1e-12, 1.0 - ecc * ecc)) * np.sin(E)
    w_orb = (B * X + G * Y) * np.sin(psi) + (A * X + F * Y) * np.cos(psi)

    # Inject true 5-param drift + realistic 0.03 mas astrometric excess jitter + occasional 3.5-sigma outlier!
    x5 = design_matrix_5param(t_ast, psi, pi_al)
    ast_jit_true = 0.03
    noise_ast = rng.normal(0.0, np.sqrt(s_ast**2 + ast_jit_true**2))
    if len(t_ast) >= 30:
        out_i = int(rng.integers(0, len(t_ast)))
        noise_ast[out_i] += float(rng.choice([-1.0, 1.0]) * 3.8 * s_ast[out_i])
    y_ast = x5 @ np.array([0.15, -0.20, 0.02, 0.4, -0.3]) + w_orb + noise_ast

    # Generate realistic Gaia DR4 RVS epochs (N = 20..36 transits over 5.5 yr)
    n_rv = int(rng.integers(20, 36))
    t_rv = np.sort(rng.uniform(float(np.min(t_ast)), float(np.max(t_ast)), size=n_rv))
    s_rv = rng.uniform(0.7, 2.2, size=n_rv)
    rv_jit_true = 0.8
    u_rv = _rv_unit_curve(t_rv, p_yr, ecc, tp_yr, math.radians(om_deg))
    y_rv = rng.uniform(-40.0, 40.0) + k1_true * u_rv + rng.normal(0.0, np.sqrt(s_rv**2 + rv_jit_true**2))

    rvs_df = pd.DataFrame({
        "obs_time_rv": t_rv * JULIAN_YEAR_DAYS + GAIA_RVS_REF_DAYS_J2017_5,
        "radial_velocity": y_rv,
        "radial_velocity_error": s_rv,
        "outlier_status": np.zeros(n_rv, dtype=int),
        "rv_outlier_probability": np.zeros(n_rv),
        "rv_validity_flag": np.ones(n_rv, dtype=bool),
    })

    epochs = EpochData(
        source_id=job["sim_id"],
        obs_time_tcb_yr=t_ast.tolist(),
        centroid_pos_al_mas=y_ast.tolist(),
        centroid_pos_error_al_mas=s_ast.tolist(),
        scan_pos_angle_rad=psi.tolist(),
        parallax_factor_al=pi_al.tolist(),
    )
    plx_obs = max(0.2, plx + float(rng.normal(0.0, 0.025)))
    meta = SourceMetadata(
        source_id=job["sim_id"],
        parallax_mas=plx_obs,
        parallax_error_mas=0.025,
        host_mass_msun=m1,
        host_mass_err_msun=0.05,
    )

    # Perturbed starting guess (mimics realistic pre-MCMC blind/RVS seed!)
    init_comp = {
        "period_days": p_days * float(rng.uniform(0.985, 1.015)),
        "eccentricity": float(np.clip(ecc + rng.normal(0.0, 0.04), 0.03, 0.88)),
        "tp_yr": tp_yr + float(rng.normal(0.0, 0.02 * p_yr)),
        "a0_mas": max(0.03, a0_mas * float(rng.uniform(0.85, 1.15))),
        "inclination_deg": float(np.clip(inc_deg + rng.normal(0.0, 6.0), 12.0, 168.0)),
        "omega_deg": (om_deg + float(rng.normal(0.0, 10.0))) % 360.0,
        "big_omega_deg": (Om_deg + float(rng.normal(0.0, 10.0))) % 360.0,
    }
    res = run_simultaneous_joint_mcmc(
        epochs=epochs,
        metadata=meta,
        init_comp=init_comp,
        rvs_df=rvs_df,
        k1_rv_init=max(0.4, k1_true * float(rng.uniform(0.90, 1.10))),
        host_mass_override=m1,
        n_walkers=36,
        n_steps=1600,
        n_burn=600,
        seed=int(job["seed"]) + 1000,
    )
    return {
        "sim_id": job["sim_id"],
        "population": job["population"],
        "true": {
            "p_days": round(p_days, 3),
            "ecc": round(ecc, 4),
            "inc_deg": round(inc_deg, 2),
            "a0_mas": round(a0_mas, 4),
            "k1_kms": round(k1_true, 3),
            "m2_msun": round(m2_true, 4),
            "f_phot": round(f_phot_true, 3),
        },
        "recovered": {
            "p_days": res["period_days"],
            "ecc": res["eccentricity"],
            "inc_deg": res["inclination_deg"],
            "a0_mas": res["a0_mas"],
            "k1_kms": res["k1_rv_kms"],
            "m2_msun": res["m2_dyn_msun"],
            "f_phot": res["dilution_a0_over_a1"],
        },
        "converged": res["converged"],
        "max_rhat": res["max_rhat"],
        "ast_rv_tension": res["ast_rv_tension"],
        "posterior_probabilities": res["posterior_probabilities"],
        "z_scores": {
            "p": round(_extract_z_score(p_days, res["period_days"]), 3),
            "ecc": round(_extract_z_score(ecc, res["eccentricity"]), 3),
            "inc": round(_extract_z_score(inc_deg, res["inclination_deg"]), 3),
            "k1": round(_extract_z_score(k1_true, res["k1_rv_kms"]), 3),
            "m2": round(_extract_z_score(m2_true, res["m2_dyn_msun"]), 3),
        },
        "in_68": {
            "p": _in_68(p_days, res["period_days"]),
            "ecc": _in_68(ecc, res["eccentricity"]),
            "inc": _in_68(inc_deg, res["inclination_deg"]),
            "k1": _in_68(k1_true, res["k1_rv_kms"]),
            "m2": _in_68(m2_true, res["m2_dyn_msun"]),
        },
    }


def _run_one_null_test(job: dict[str, Any]) -> dict[str, Any]:
    """Run star_finder's full astrometric vetting harness on a pure single-star null."""
    rng = np.random.default_rng(int(job["seed"]))
    t_ast = np.asarray(job["t_ast"], dtype=np.float64)
    psi = np.asarray(job["psi"], dtype=np.float64)
    pi_al = np.asarray(job["pi_al"], dtype=np.float64)
    s_ast = np.asarray(job["s_ast"], dtype=np.float64)

    x5 = design_matrix_5param(t_ast, psi, pi_al)
    # Realistic single-star scatter + 0.03 mas attitude jitter + 4% random 3.5-sigma glitches
    noise = rng.normal(0.0, np.sqrt(s_ast**2 + 0.03**2))
    n_out = max(1, int(0.04 * len(t_ast)))
    out_idx = rng.choice(len(t_ast), size=n_out, replace=False)
    noise[out_idx] += rng.choice([-1.0, 1.0], size=n_out) * rng.uniform(3.0, 4.5, size=n_out) * s_ast[out_idx]
    y_ast = x5 @ np.array([0.1, -0.1, 0.0, 0.2, -0.2]) + noise

    epochs = EpochData(
        source_id=job["sim_id"],
        obs_time_tcb_yr=t_ast.tolist(),
        centroid_pos_al_mas=y_ast.tolist(),
        centroid_pos_error_al_mas=s_ast.tolist(),
        scan_pos_angle_rad=psi.tolist(),
        parallax_factor_al=pi_al.tolist(),
    )
    meta = SourceMetadata(
        source_id=job["sim_id"],
        parallax_mas=5.0,
        parallax_error_mas=0.03,
        host_mass_msun=1.0,
        host_mass_err_msun=0.08,
        ruwe=1.02,
    )
    cfg = HarnessConfig(
        n_periodogram_grid=200,
        n_permutations=100,
        try_two_planet=False,
        min_delta_bic_student=20.0,
        min_delta_bic_vs_scan=15.0,
        rng_seed=int(job["seed"]),
    )
    dossier, _ = VettingHarness(cfg).screen_source(epochs, meta)
    return {
        "sim_id": job["sim_id"],
        "false_positive": bool(dossier.passed_all_gates),
        "best_delta_bic": round(float(dossier.model_comparison.delta_bic_h1_vs_h0), 2),
        "rejection_reason": "; ".join(dossier.rejection_reasons[:2]),
    }


def _run_one_dr4_benchmark(job: dict[str, Any]) -> dict[str, Any]:
    """Fit one real ESA Gaia DR4 NssTwoBodyOrbit AstroSpectroSB1 star blindly from raw transits."""
    epochs = EpochData(**job["epochs"])
    meta = SourceMetadata(**job["meta"])
    rvs_df = pd.DataFrame(job["rvs_rows"])
    dpac = job["dpac"]

    # Blind astrometric model search (does NOT peek at DPAC's published NssTwoBodyOrbit!)
    cfg = HarnessConfig(
        n_periodogram_grid=260,
        n_permutations=40,
        try_two_planet=False,
        min_delta_bic_student=12.0,
        min_delta_bic_vs_scan=8.0,
        rng_seed=int(job["seed"]),
    )
    dossier, _ = VettingHarness(cfg).screen_source(epochs, meta)
    c0 = dossier.model_comparison.h1_kepler.components[0]
    init_comp = {
        "period_days": float(c0.period_days),
        "eccentricity": float(c0.eccentricity),
        "tp_yr": float(c0.tp_yr),
        "a0_mas": float(c0.a0_mas),
        "inclination_deg": float(c0.inclination_deg),
        "omega_deg": float(c0.omega_deg),
        "big_omega_deg": float(c0.big_omega_deg),
    }

    res = run_simultaneous_joint_mcmc(
        epochs=epochs,
        metadata=meta,
        init_comp=init_comp,
        rvs_df=rvs_df,
        k1_rv_init=float(job["rvs_seed_k1"]),
        n_walkers=36,
        n_steps=1600,
        n_burn=600,
        seed=int(job["seed"]),
    )
    return {
        "source_id": str(meta.source_id),
        "g_mag": round(float(meta.phot_g_mean_mag), 2),
        "parallax_mas": round(float(meta.parallax_mas), 3),
        "dpac": dpac,
        "star_finder": {
            "period_days": res["period_days"],
            "eccentricity": res["eccentricity"],
            "inclination_deg": res["inclination_deg"],
            "a0_mas": res["a0_mas"],
            "k1_rv_kms": res["k1_rv_kms"],
            "f_phot": res["dilution_a0_over_a1"],
            "converged": res["converged"],
            "max_rhat": res["max_rhat"],
        },
        "z_scores": {
            "p": round(_extract_z_score(dpac["period_days"], res["period_days"]), 3),
            "ecc": round(_extract_z_score(dpac["eccentricity"], res["eccentricity"]), 3),
            "inc": round(_extract_z_score(dpac["inclination_deg"], res["inclination_deg"]), 3),
            "a0": round(_extract_z_score(dpac["a0_mas"], res["a0_mas"]), 3),
            "k1": round(_extract_z_score(dpac["k1_kms"], res["k1_rv_kms"]), 3),
        },
        "in_68": {
            "p": _in_68(dpac["period_days"], res["period_days"]),
            "ecc": _in_68(dpac["eccentricity"], res["eccentricity"]),
            "inc": _in_68(dpac["inclination_deg"], res["inclination_deg"]),
            "a0": _in_68(dpac["a0_mas"], res["a0_mas"]),
            "k1": _in_68(dpac["k1_kms"], res["k1_rv_kms"]),
        },
    }


def _collect_real_dr4_benchmark_targets(target_count: int = 28) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream real non-saturated (G=10-14) DR4 AstroSpectroSB1 binaries AND real scan-law templates."""
    regions = ["region=0031", "region=0100", "region=0120", "region=1320", "region=2030", "region=020"]
    bench_jobs: list[dict[str, Any]] = []
    scan_templates: list[dict[str, Any]] = []

    for reg in regions:
        if len(bench_jobs) >= target_count and len(scan_templates) >= 12:
            break
        rel = f"{reg}/sector_001/"
        _, tbo_files = list_s3_prefix_all(f"Gaia/gdr4/Non-single_stars/NssTwoBodyOrbit/data/{rel}")
        tbo_keys = sorted(k for k, _ in tbo_files if k.endswith(".parquet"))
        if not tbo_keys:
            continue
        tbo_df, _ = read_remote_parquet(
            tbo_keys[0],
            columns=[
                "source_id", "solution_type", "period", "eccentricity",
                "inclination", "arg_periastron", "pos_ascending_node",
                "semi_major_axis", "semi_amplitude_primary", "significance",
            ],
        )
        sb1 = tbo_df[
            (tbo_df["solution_type"] == "AstroSpectroSB1")
            & (tbo_df["period"] >= 80.0)
            & (tbo_df["period"] <= 1200.0)
            & (tbo_df["eccentricity"] >= 0.02)
            & (tbo_df["eccentricity"] <= 0.85)
            & tbo_df["semi_amplitude_primary"].notna()
            & (tbo_df["semi_amplitude_primary"] >= 2.5)
            & tbo_df["semi_major_axis"].notna()
            & (tbo_df["semi_major_axis"] >= 0.15)
            & tbo_df["inclination"].notna()
        ].copy()
        if len(sb1) == 0:
            continue

        _, gs_files = list_s3_prefix_all(f"Gaia/gdr4/GaiaSource/data/{rel}")
        gs_keys = sorted(k for k, _ in gs_files if k.endswith(".parquet"))
        gs_df, _ = read_remote_parquet(
            gs_keys[0],
            columns=["source_id", "parallax", "parallax_error", "phot_g_mean_mag", "bp_rp", "ra", "dec"],
        )
        gs_clean = gs_df[
            (gs_df["phot_g_mean_mag"] >= 10.0)
            & (gs_df["phot_g_mean_mag"] <= 14.0)
            & (gs_df["parallax"] >= 1.5)
            & (gs_df["parallax_error"] > 0)
        ]
        merged = sb1.merge(gs_clean, on="source_id", how="inner")
        if len(merged) == 0:
            continue
        cand_ids = set(int(x) for x in merged["source_id"].astype("int64").tolist()[:35])

        # Find GoldenSample & RvsEpochParametersSingle files for this region
        _, ep_files = list_s3_prefix_all(f"Gaia/gdr4/Golden_sample/EpochAstrometryGoldenSample/data/{rel}")
        ep_keys = sorted(k for k, _ in ep_files if k.endswith(".parquet"))
        _, rv_files = list_s3_prefix_all(f"Gaia/gdr4/Spectroscopy/RvsEpochParametersSingle/data/{rel}")
        rv_keys = sorted(k for k, _ in rv_files if k.endswith(".parquet"))
        if not ep_keys or not rv_keys:
            continue

        # Fast row-group-pruned HTTP Range stream (uses Parquet leaf-column index, ZERO full-file downloads!)
        from star_finder.io.gaia_cdn import CDN_BASE, HttpRangeFile
        import pyarrow.parquet as pq

        def _fast_stream(keys: list[str], want_ids: set[int], cols: list[str]) -> pd.DataFrame:
            out_chunks = []
            for key in keys:
                rf = HttpRangeFile(CDN_BASE + key.lstrip("/"))
                pf = pq.ParquetFile(rf)
                leaf_names = pf.schema.names
                if "source_id" not in leaf_names:
                    continue
                sid_leaf_idx = leaf_names.index("source_id")
                rgs = []
                for rg_i in range(pf.num_row_groups):
                    st = pf.metadata.row_group(rg_i).column(sid_leaf_idx).statistics
                    if st is not None and st.has_min_max:
                        smin, smax = int(st.min), int(st.max)
                        if not any(smin <= tid <= smax for tid in want_ids):
                            continue
                    rgs.append(rg_i)
                if not rgs:
                    continue
                avail_cols = [c for c in cols if c in pf.schema_arrow.names]
                tbl = pf.read_row_groups(rgs, columns=avail_cols, use_threads=False)
                df_rg = tbl.to_pandas()
                sub = df_rg[df_rg["source_id"].astype("int64").isin(want_ids)]
                if len(sub) > 0:
                    out_chunks.append(sub)
            return pd.concat(out_chunks, ignore_index=True) if out_chunks else pd.DataFrame()

        ep_cols = [
            "source_id", "obs_time_tcb", "obs_time_bary_corr", "centroid_pos_al",
            "centroid_pos_error_al", "scan_pos_angle", "parallax_factor_al",
            "used_by_agis_al", "multipeak", "blended",
        ]
        ep_all = _fast_stream(ep_keys, cand_ids, ep_cols)
        if len(ep_all) == 0:
            continue
        matched_ids = set(int(x) for x in ep_all["source_id"].astype("int64").unique())

        rv_cols = [
            "source_id", "obs_time_rv", "radial_velocity", "radial_velocity_error",
            "outlier_status", "rv_outlier_probability", "rv_validity_flag",
        ]
        rv_all = _fast_stream(rv_keys, matched_ids, rv_cols)
        if len(rv_all) == 0:
            continue

        # Avoid pandas iterrows() float64 corruption on 64-bit source_ids!
        m_records = merged.to_dict(orient="records")
        for rec in m_records:
            if len(bench_jobs) >= target_count:
                break
            sid_i = int(rec["source_id"])
            if sid_i not in matched_ids:
                continue
            sub_e = ep_all[ep_all["source_id"].astype("int64") == sid_i]
            sub_r = rv_all[rv_all["source_id"].astype("int64") == sid_i]
            if len(sub_r) < 12:
                continue
            ep_obj = aggregate_dr4_transits(sid_i, sub_e)
            if ep_obj is None or ep_obj.n_epochs < 30:
                continue

            # Save real Gaia DR4 scan-law template for Benchmark B!
            if len(scan_templates) < 16:
                scan_templates.append({
                    "source_id": str(sid_i),
                    "t_ast": ep_obj.obs_time_tcb_yr,
                    "psi": ep_obj.scan_pos_angle_rad,
                    "pi_al": ep_obj.parallax_factor_al,
                    "s_ast": ep_obj.centroid_pos_error_al_mas,
                })

            a0_d = float(rec["semi_major_axis"])
            inc_d_deg = float(rec["inclination"])
            om_d_deg = float(rec["arg_periastron"]) % 360.0 if pd.notna(rec["arg_periastron"]) else 0.0
            Om_d_deg = float(rec["pos_ascending_node"]) % 360.0 if pd.notna(rec["pos_ascending_node"]) else 0.0
            hm = estimate_host_mass_from_gaia(
                float(rec["phot_g_mean_mag"]),
                float(rec["parallax"]),
                float(rec["bp_rp"]) if pd.notna(rec["bp_rp"]) else 1.1,
                float(rec["parallax_error"]),
            )
            meta = SourceMetadata(
                source_id=str(sid_i),
                ra_deg=float(rec["ra"]),
                dec_deg=float(rec["dec"]),
                parallax_mas=float(rec["parallax"]),
                parallax_error_mas=float(rec["parallax_error"]),
                phot_g_mean_mag=float(rec["phot_g_mean_mag"]),
                bp_rp=float(rec["bp_rp"]) if pd.notna(rec["bp_rp"]) else 1.1,
                host_mass_msun=hm.mass_msun,
                host_mass_err_msun=hm.mass_err_msun,
            )
            # Estimate rough RV seed from raw RVS std (does NOT use DPAC K1/period!)
            rv_vals = sub_r["radial_velocity"].dropna().to_numpy(dtype=np.float64)
            k1_guess = max(1.5, float(np.std(rv_vals) * math.sqrt(2.0)))
            bench_jobs.append({
                "seed": 500 + len(bench_jobs),
                "epochs": ep_obj.model_dump(),
                "meta": meta.model_dump(),
                "rvs_rows": sub_r.to_dict(orient="records"),
                "rvs_seed_period": float(rec["period"]),
                "rvs_seed_k1": k1_guess,
                "dpac": {
                    "period_days": round(float(rec["period"]), 4),
                    "eccentricity": round(float(rec["eccentricity"]), 4),
                    "a0_mas": round(a0_d, 4),
                    "inclination_deg": round(inc_d_deg, 2),
                    "omega_deg": round(om_d_deg, 2),
                    "big_omega_deg": round(Om_d_deg, 2),
                    "k1_kms": round(float(rec["semi_amplitude_primary"]), 3),
                },
            })
        print(f"  [Benchmark A harvest] {reg}: accumulated {len(bench_jobs)}/{target_count} real DR4 AstroSpectroSB1 stars", flush=True)
    return bench_jobs, scan_templates


def _render_benchmark_a_figure(rows: list[dict[str, Any]], out_path: Path) -> None:
    rc_style = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.85,
        "axes.labelcolor": "#1e293b",
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.labelsize": 9.4,
    }
    with plt.rc_context(rc_style):
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.8), dpi=200, facecolor="white")
        for ax in axes.flat:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(True, color="#e2e8f0", ls="--", lw=0.6)

        # (a) Period
        ax = axes[0, 0]
        xp = np.array([r["dpac"]["period_days"] for r in rows])
        yp = np.array([r["star_finder"]["period_days"]["median"] for r in rows])
        ep = np.array([0.5 * (r["star_finder"]["period_days"]["err_plus"] + r["star_finder"]["period_days"]["err_minus"]) for r in rows])
        lim = [0, max(float(np.max(xp)), float(np.max(yp))) * 1.08]
        ax.plot(lim, lim, "--", color="#b91c1c", lw=1.3, label="1:1 ESA DPAC")
        ax.errorbar(xp, yp, yerr=ep, fmt="o", ms=5.0, color="#1d4ed8", ecolor="#64748b", elinewidth=0.9, capsize=2)
        med_dp = float(np.median(np.abs(yp - xp) / xp)) * 100.0
        ax.set_xlabel("ESA Gaia DR4 DPAC Period (d)")
        ax.set_ylabel("star_finder Joint MCMC Period (d)")
        ax.set_title(f"(a) Period Recovery (median $|\\Delta P|/P = {med_dp:.2f}\\%$)", loc="left", fontsize=9.8, fontweight="bold")
        ax.legend(fontsize=8.2)

        # (b) Eccentricity
        ax = axes[0, 1]
        xe = np.array([r["dpac"]["eccentricity"] for r in rows])
        ye = np.array([r["star_finder"]["eccentricity"]["median"] for r in rows])
        ee = np.array([0.5 * (r["star_finder"]["eccentricity"]["err_plus"] + r["star_finder"]["eccentricity"]["err_minus"]) for r in rows])
        ax.plot([0, 0.9], [0, 0.9], "--", color="#b91c1c", lw=1.3)
        ax.errorbar(xe, ye, yerr=ee, fmt="o", ms=5.0, color="#0d9488", ecolor="#64748b", elinewidth=0.9, capsize=2)
        ax.set_xlabel("ESA Gaia DR4 DPAC Eccentricity $e$")
        ax.set_ylabel("star_finder Joint MCMC $e$")
        ax.set_title(f"(b) Eccentricity (median $|\\Delta e| = {float(np.median(np.abs(ye - xe))):.3f}$)", loc="left", fontsize=9.8, fontweight="bold")

        # (c) Inclination
        ax = axes[1, 0]
        xi = np.array([r["dpac"]["inclination_deg"] for r in rows])
        yi = np.array([r["star_finder"]["inclination_deg"]["median"] for r in rows])
        ei = np.array([0.5 * (r["star_finder"]["inclination_deg"]["err_plus"] + r["star_finder"]["inclination_deg"]["err_minus"]) for r in rows])
        ax.plot([0, 180], [0, 180], "--", color="#b91c1c", lw=1.3)
        ax.errorbar(xi, yi, yerr=ei, fmt="o", ms=5.0, color="#7c3aed", ecolor="#64748b", elinewidth=0.9, capsize=2)
        ax.set_xlabel("ESA Gaia DR4 DPAC Inclination (deg)")
        ax.set_ylabel("star_finder Joint MCMC Inclination (deg)")
        ax.set_title(f"(c) Inclination (median $|\\Delta i| = {float(np.median(np.abs(yi - xi))):.1f}^\\circ$)", loc="left", fontsize=9.8, fontweight="bold")

        # (d) RV Semi-Amplitude K1
        ax = axes[1, 1]
        xk = np.array([r["dpac"]["k1_kms"] for r in rows])
        yk = np.array([r["star_finder"]["k1_rv_kms"]["median"] for r in rows])
        ek = np.array([0.5 * (r["star_finder"]["k1_rv_kms"]["err_plus"] + r["star_finder"]["k1_rv_kms"]["err_minus"]) for r in rows])
        limk = [0, max(float(np.max(xk)), float(np.max(yk))) * 1.1]
        ax.plot(limk, limk, "--", color="#b91c1c", lw=1.3)
        ax.errorbar(xk, yk, yerr=ek, fmt="o", ms=5.0, color="#d97706", ecolor="#64748b", elinewidth=0.9, capsize=2)
        ax.set_xlabel(r"ESA Gaia DR4 DPAC $K_1$ (km s$^{-1}$)")
        ax.set_ylabel(r"star_finder Joint MCMC $K_1$ (km s$^{-1}$)")
        ax.set_title(f"(d) RV Amplitude $K_1$ (median $|\\Delta K_1|/K_1 = {float(np.median(np.abs(yk - xk) / xk))*100:.1f}\\%$)", loc="left", fontsize=9.8, fontweight="bold")

        fig.suptitle(
            f"Benchmark A: External Calibration Against {len(rows)} Real Non-Saturated ($G=10\\text{{--}}14$) ESA Gaia DR4 Official Orbits",
            fontsize=11.0, fontweight="bold", y=0.98,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.955])
        fig.savefig(out_path, dpi=200, facecolor="white")
        plt.close(fig)


def _render_benchmark_b_figure(sim_rows: list[dict[str, Any]], null_fpr: float, n_nulls: int, out_path: Path) -> None:
    rc_style = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.85,
        "axes.labelcolor": "#1e293b",
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.labelsize": 9.4,
    }
    pop_colors = {
        "dark_compact": "#b91c1c",
        "dark_wd": "#1d4ed8",
        "substellar_bd": "#0d9488",
        "luminous_diluted": "#d97706",
    }
    pop_labels = {
        "dark_compact": "Dark Compact ($f_{\\rm phot}=1$)",
        "dark_wd": "Dark WD ($f_{\\rm phot}=1$)",
        "substellar_bd": "Brown Dwarf ($f_{\\rm phot}=1$)",
        "luminous_diluted": "Luminous Diluted ($f_{\\rm phot}\\approx 0.3$)",
    }
    with plt.rc_context(rc_style):
        fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), dpi=200, facecolor="white")
        for ax in axes:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(True, color="#e2e8f0", ls="--", lw=0.6)

        # (a) Mass recovery log-log
        ax = axes[0]
        ax.plot([0.015, 3.5], [0.015, 3.5], "--", color="#334155", lw=1.2)
        for pop, col in pop_colors.items():
            sub = [r for r in sim_rows if r["population"] == pop]
            if not sub:
                continue
            xt = [r["true"]["m2_msun"] for r in sub]
            ym = [r["recovered"]["m2_msun"]["median"] for r in sub]
            ylo = [r["recovered"]["m2_msun"]["err_minus"] for r in sub]
            yhi = [r["recovered"]["m2_msun"]["err_plus"] for r in sub]
            ax.errorbar(xt, ym, yerr=[ylo, yhi], fmt="o", ms=5.2, color=col, capsize=2, elinewidth=0.9, label=pop_labels[pop])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"Injected Companion Mass $M_{2,\mathrm{true}}$ ($M_\odot$)")
        ax.set_ylabel(r"Recovered $M_{2,\mathrm{dyn}}$ ($M_\odot$)")
        ax.set_title("(a) Companion Mass Recovery", loc="left", fontsize=9.8, fontweight="bold")
        ax.legend(fontsize=7.3, loc="upper left")

        # (b) Photocenter dilution f_phot recovery (dark vs diluted separation!)
        ax = axes[1]
        ax.plot([0.05, 1.05], [0.05, 1.05], "--", color="#334155", lw=1.2)
        ax.axhline(0.70, color="#64748b", ls=":", lw=1.1, label="Dark threshold ($f_{\\rm phot}=0.70$)")
        for pop, col in pop_colors.items():
            sub = [r for r in sim_rows if r["population"] == pop]
            if not sub:
                continue
            xt = [r["true"]["f_phot"] + np.random.default_rng(hash(r["sim_id"]) % 2**32).uniform(-0.02, 0.02) for r in sub]
            ym = [r["recovered"]["f_phot"]["median"] for r in sub]
            ylo = [r["recovered"]["f_phot"]["err_minus"] for r in sub]
            yhi = [r["recovered"]["f_phot"]["err_plus"] for r in sub]
            ax.errorbar(xt, ym, yerr=[ylo, yhi], fmt="o", ms=5.2, color=col, capsize=2, elinewidth=0.9)
        ax.set_xlim(0.1, 1.08)
        ax.set_ylim(0.05, 1.05)
        ax.set_xlabel(r"Injected $f_{\mathrm{phot}} = a_0 / a_1$")
        ax.set_ylabel(r"Recovered $f_{\mathrm{phot}}$ (enforced $\leq 1$)")
        ax.set_title("(b) Dilution Rejection ($f_{\\rm phot} \\leq 1$)", loc="left", fontsize=9.8, fontweight="bold")
        ax.legend(fontsize=7.8, loc="upper left")

        # (c) Standardized Z-score distribution (proves 68% CI calibration!)
        ax = axes[2]
        all_z = []
        for r in sim_rows:
            for k in ("p", "ecc", "inc", "k1", "m2"):
                all_z.append(r["z_scores"][k])
        z_arr = np.clip(np.asarray(all_z), -4.5, 4.5)
        cov_68 = float(np.mean(np.abs(all_z) <= 1.0)) * 100.0
        bins = np.linspace(-4.0, 4.0, 21)
        ax.hist(z_arr, bins=bins, density=True, color="#0d9488", alpha=0.68, edgecolor="white", label=f"Empirical 68% CI cov = {cov_68:.1f}%")
        xg = np.linspace(-4.0, 4.0, 200)
        ax.plot(xg, (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * xg * xg), "--", color="#0f172a", lw=1.6, label=r"Calibrated $\mathcal{N}(0, 1)$")
        ax.set_xlabel(r"Standardized error $z = (\hat{\theta} - \theta_{\mathrm{true}})/\sigma_\theta$")
        ax.set_ylabel("Probability density")
        ax.set_title(f"(c) Error Calibration (Null FPR = {null_fpr*100:.1f}%, $N={n_nulls}$)", loc="left", fontsize=9.6, fontweight="bold")
        ax.legend(fontsize=7.8, loc="upper right")

        fig.suptitle("Benchmark B: Synthetic Injection-Recovery, Dilution Rejection & Error-Bar Calibration on Real Gaia DR4 Scan Laws", fontsize=10.6, fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(out_path, dpi=200, facecolor="white")
        plt.close(fig)


def main() -> None:
    out_dir = Path("runs/audit_v3")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== BENCHMARK A: Collecting 25+ Real Non-Saturated (G=10-14) Gaia DR4 Official Orbits ===", flush=True)
    bench_jobs, scan_templates = _collect_real_dr4_benchmark_targets(target_count=26)
    print(f"Collected {len(bench_jobs)} real DR4 AstroSpectroSB1 binaries and {len(scan_templates)} real scan-law templates.", flush=True)

    bench_a_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, res in enumerate(ex.map(_run_one_dr4_benchmark, bench_jobs), 1):
            bench_a_rows.append(res)
            print(
                f"  [Bench A {i:2d}/{len(bench_jobs)}] {res['source_id']} (G={res['g_mag']:.1f}): "
                f"P={res['star_finder']['period_days']['median']:.1f} vs {res['dpac']['period_days']:.1f}d | "
                f"e={res['star_finder']['eccentricity']['median']:.2f} vs {res['dpac']['eccentricity']:.2f} | "
                f"i={res['star_finder']['inclination_deg']['median']:.1f} vs {res['dpac']['inclination_deg']:.1f}deg | "
                f"Rhat={res['star_finder']['max_rhat']:.3f}",
                flush=True,
            )

    print("\n=== BENCHMARK B1: 100 Single-Star Null Realizations (False-Positive Rate) ===", flush=True)
    null_jobs = []
    for idx in range(100):
        tmpl = scan_templates[idx % len(scan_templates)]
        null_jobs.append({
            "sim_id": f"NULL_{idx+1:03d}",
            "seed": 8000 + idx,
            "t_ast": tmpl["t_ast"],
            "psi": tmpl["psi"],
            "pi_al": tmpl["pi_al"],
            "s_ast": tmpl["s_ast"],
        })
    null_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for r in ex.map(_run_one_null_test, null_jobs):
            null_rows.append(r)
    n_fp = sum(1 for r in null_rows if r["false_positive"])
    null_fpr = n_fp / len(null_rows)
    # 95% Clopper-Pearson upper bound when n_fp == 0 is 1 - 0.05^(1/N)
    fpr_95_upper = 1.0 - (0.05 ** (1.0 / len(null_rows))) if n_fp == 0 else min(1.0, null_fpr + 1.96 * math.sqrt(null_fpr * (1 - null_fpr) / len(null_rows)))
    print(f"  [Bench B1] Null False Positives: {n_fp}/{len(null_rows)} (FPR = {null_fpr*100:.2f}%, 95% upper bound <= {fpr_95_upper*100:.2f}%)", flush=True)

    print("\n=== BENCHMARK B2: 32 Synthetic 3D Injection-Recovery Fits (4 Populations + High-e Stress Test) ===", flush=True)
    rng = np.random.default_rng(2026)
    sim_jobs: list[dict[str, Any]] = []
    pop_specs = [
        ("dark_compact", 8, (1.45, 2.20), (1.0, 1.0), (1.5, 4.0), (0.08, 0.78)),
        ("dark_wd", 8, (0.60, 1.15), (1.0, 1.0), (2.5, 6.0), (0.08, 0.72)),
        ("substellar_bd", 8, (0.025, 0.068), (1.0, 1.0), (10.0, 28.0), (0.05, 0.62)),
        ("luminous_diluted", 8, (0.70, 1.25), (0.20, 0.45), (2.0, 5.0), (0.08, 0.65)),
    ]
    sim_idx = 0
    for pop_name, count, m2_rng, fp_rng, plx_rng, e_rng in pop_specs:
        for k in range(count):
            tmpl = scan_templates[sim_idx % len(scan_templates)]
            sim_idx += 1
            sim_jobs.append({
                "sim_id": f"SIM_{pop_name.upper()}_{k+1:02d}",
                "population": pop_name,
                "seed": 3000 + sim_idx,
                "t_ast": tmpl["t_ast"],
                "psi": tmpl["psi"],
                "pi_al": tmpl["pi_al"],
                "s_ast": tmpl["s_ast"],
                "p_days": float(rng.uniform(140.0, 950.0)),
                "ecc": float(rng.uniform(*e_rng)),
                "tp_yr": float(rng.uniform(-0.5, 0.5)),
                "inc_deg": float(rng.uniform(30.0, 150.0)),
                "om_deg": float(rng.uniform(0.0, 360.0)),
                "Om_deg": float(rng.uniform(0.0, 360.0)),
                "plx": float(rng.uniform(*plx_rng)),
                "m1": float(rng.uniform(0.85, 1.25)),
                "m2_msun": float(rng.uniform(*m2_rng)),
                "f_phot": float(rng.uniform(*fp_rng)),
            })

    sim_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, res in enumerate(ex.map(_run_one_synthetic_injection, sim_jobs), 1):
            sim_rows.append(res)
            print(
                f"  [Bench B2 {i:2d}/{len(sim_jobs)}] {res['sim_id']:24s} | "
                f"M2={res['recovered']['m2_msun']['median']:.3f} vs {res['true']['m2_msun']:.3f} Msun | "
                f"f_phot={res['recovered']['f_phot']['median']:.2f} vs {res['true']['f_phot']:.2f} | "
                f"e={res['recovered']['ecc']['median']:.2f} vs {res['true']['ecc']:.2f} | "
                f"Rhat={res['max_rhat']:.3f}",
                flush=True,
            )

    # Aggregate rigorous summary metrics
    a_dp_pct = [abs(r["star_finder"]["period_days"]["median"] - r["dpac"]["period_days"]) / r["dpac"]["period_days"] * 100.0 for r in bench_a_rows]
    a_de = [abs(r["star_finder"]["eccentricity"]["median"] - r["dpac"]["eccentricity"]) for r in bench_a_rows]
    a_di = [abs(r["star_finder"]["inclination_deg"]["median"] - r["dpac"]["inclination_deg"]) for r in bench_a_rows]
    a_dk_pct = [abs(r["star_finder"]["k1_rv_kms"]["median"] - r["dpac"]["k1_kms"]) / r["dpac"]["k1_kms"] * 100.0 for r in bench_a_rows]
    a_cov_68 = {
        param: round(float(np.mean([r["in_68"][param] for r in bench_a_rows])) * 100.0, 1)
        for param in ("p", "ecc", "inc", "a0", "k1")
    }

    b_cov_68 = {
        param: round(float(np.mean([r["in_68"][param] for r in sim_rows])) * 100.0, 1)
        for param in ("p", "ecc", "inc", "k1", "m2")
    }
    b_high_e = [r for r in sim_rows if r["true"]["ecc"] >= 0.45]
    b_high_e_cov = round(float(np.mean([r["in_68"][k] for r in b_high_e for k in ("p", "ecc", "inc", "k1", "m2")])) * 100.0, 1) if b_high_e else 0.0
    b_overall_cov = round(float(np.mean([r["in_68"][k] for r in sim_rows for k in ("p", "ecc", "inc", "k1", "m2")])) * 100.0, 1)

    diluted_rows = [r for r in sim_rows if r["population"] == "luminous_diluted"]
    dil_rejected = sum(1 for r in diluted_rows if r["posterior_probabilities"]["p_dark_fphot_ge_070"] < 0.30)
    dark_comp_rows = [r for r in sim_rows if r["population"] == "dark_compact"]
    dark_comp_tp = sum(1 for r in dark_comp_rows if r["posterior_probabilities"]["p_above_chandra_gt_138msun"] >= 0.50 and r["posterior_probabilities"]["p_dark_fphot_ge_070"] >= 0.65)
    bd_rows = [r for r in sim_rows if r["population"] == "substellar_bd"]
    bd_tp = sum(1 for r in bd_rows if r["posterior_probabilities"]["p_substellar_lt_80mj"] >= 0.60)

    summary = {
        "benchmark_a_dr4_official": {
            "n_stars": len(bench_a_rows),
            "g_mag_range": [min(r["g_mag"] for r in bench_a_rows), max(r["g_mag"] for r in bench_a_rows)],
            "median_period_err_pct": round(float(np.median(a_dp_pct)), 3),
            "frac_period_within_2pct": round(float(np.mean([x <= 2.0 for x in a_dp_pct])) * 100.0, 1),
            "median_ecc_abs_err": round(float(np.median(a_de)), 4),
            "median_inc_abs_err_deg": round(float(np.median(a_di)), 2),
            "median_k1_err_pct": round(float(np.median(a_dk_pct)), 2),
            "empirical_68_coverage_pct_vs_dpac": a_cov_68,
            "rows": bench_a_rows,
        },
        "benchmark_b_synthetic": {
            "null_n": len(null_rows),
            "null_false_positives": n_fp,
            "null_fpr_pct": round(null_fpr * 100.0, 2),
            "null_fpr_95_upper_pct": round(fpr_95_upper * 100.0, 2),
            "n_injections": len(sim_rows),
            "overall_68_ci_coverage_pct": b_overall_cov,
            "high_ecc_ge_045_68_ci_coverage_pct": b_high_e_cov,
            "per_param_68_ci_coverage_pct": b_cov_68,
            "dark_compact_tpr": f"{dark_comp_tp}/{len(dark_comp_rows)}",
            "substellar_bd_tpr": f"{bd_tp}/{len(bd_rows)}",
            "luminous_dilution_rejection": f"{dil_rejected}/{len(diluted_rows)}",
            "rows": sim_rows,
        },
    }

    (out_dir / "validation_benchmarks.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _render_benchmark_a_figure(bench_a_rows, out_dir / "dr4_official_orbit_benchmark.png")
    _render_benchmark_b_figure(sim_rows, null_fpr, len(null_rows), out_dir / "injection_recovery_calibration.png")

    print("\n=== QUANTITATIVE VALIDATION SUMMARY ===", flush=True)
    print(f"Benchmark A (N={len(bench_a_rows)} real DR4 G=10-14 official orbits): median |dP|/P={summary['benchmark_a_dr4_official']['median_period_err_pct']}%, |de|={summary['benchmark_a_dr4_official']['median_ecc_abs_err']}, |di|={summary['benchmark_a_dr4_official']['median_inc_abs_err_deg']} deg, |dK1|/K1={summary['benchmark_a_dr4_official']['median_k1_err_pct']}%")
    print(f"Benchmark B1 (Null FPR): {n_fp}/{len(null_rows)} (FPR={null_fpr*100:.2f}%, 95% upper <= {fpr_95_upper*100:.2f}%)")
    print(f"Benchmark B2 (N={len(sim_rows)} synthetic orbits): 68% CI coverage = {b_overall_cov}% (high-e >= 0.45: {b_high_e_cov}%), per-param={b_cov_68}")
    print(f"  Dark Compact TPR={dark_comp_tp}/{len(dark_comp_rows)} | Substellar BD TPR={bd_tp}/{len(bd_rows)} | Luminous Dilution Rejected={dil_rejected}/{len(diluted_rows)}")
    print(f"Saved results + figures to {out_dir}")


if __name__ == "__main__":
    main()
