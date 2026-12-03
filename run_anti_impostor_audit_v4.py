"""Run v4.0 state-of-the-art anti-impostor audit across all 32 current catalog systems:

  1. 5-arcsec Gaia neighbor contamination & GSP-Phot extinction/logg (VizieR I/355)
  2. 2MASS JHKs + AllWISE W1/W2 NIR excess & APOGEE/LAMOST/GALAH public archival spectra
  3. Shahaf et al. (2019, 2023) Class I / II / III triple-star exclusion triage on all 23 dual systems
  4. Real 4D Laplace-REML + astrometric-jitter MCMC + H1-vs-H_acc7/H_acc9 closed-orbit test
     on all 9 astrometry-only Track B candidates (replacing placeholder error bars and
     demoting unclosed parabolic arcs to Long-Period Astrometric Accelerators!)
  5. Renders the new 200-dpi 4-panel 2D Sky-Plane Orbit + Shahaf Exclusion + CMD/SED figures!

Outputs:
  - runs/audit_v4/anti_impostor_audit_32.json
  - runs/audit_v4/figures/{sid}_sky_dossier.png
"""

from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from star_finder.io.gaia_dr4 import GAIA_DR4_REF_TCB_DAYS
from star_finder.models.fitter import run_model_competition
from star_finder.models.joint_mcmc import _clean_rvs_dataframe
from star_finder.models.posterior import run_mcmc_posterior
from star_finder.physics.kepler import JULIAN_YEAR_DAYS
from star_finder.physics.shahaf import evaluate_shahaf_triage
from star_finder.reporting.sky_orbit_plot import render_4panel_sky_shahaf_figure
from star_finder.schemas import EpochData, SourceMetadata
from star_finder.vetting.archival_spectra import query_sed_and_archival_spectra
from star_finder.vetting.astrophysics import absolute_g_mag
from star_finder.vetting.neighbors import query_vizier_gaia_neighbors


def _load_ast_csv(csv_path: Path, sid: str) -> EpochData:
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


def _find_dossier(sid: str) -> tuple[dict[str, Any], Path]:
    for rdir in (
        Path("runs/dr4_exotic_hunt_wave3_overnight"),
        Path("runs/dr4_exotic_hunt_wave2_120s"),
        Path("runs/dr4_exotic_hunt_40s"),
        Path("runs/dr4_joint_3d_hunt"),
        Path("runs/dr4_blind_exo_compact_wave2_overnight"),
        Path("runs/dr4_blind_exo_compact_80s"),
    ):
        p = rdir / "findings" / sid / f"{sid}_dossier.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8")), rdir
    raise FileNotFoundError(f"Dossier not found for {sid}")


def _audit_one_external(case: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    sid = str(case["source_id"])
    sess = requests.Session()
    sess.headers["User-Agent"] = "star_finder/4.0 (anti-impostor-audit)"
    dos, _ = _find_dossier(sid)
    bp_rp = float(dos.get("metadata", {}).get("bp_rp", 1.1))

    nb = query_vizier_gaia_neighbors(sid, float(case["ra_deg"]), float(case["dec_deg"]), float(case["g_mag"]), session=sess)
    gsp = nb.get("gspphot") or {}
    sed = query_sed_and_archival_spectra(
        float(case["ra_deg"]), float(case["dec_deg"]), float(case["g_mag"]), bp_rp,
        ag_gspphot=gsp.get("ag_gspphot"), ebpminrp_gspphot=gsp.get("ebpminrp_gspphot"),
        session=sess,
    )
    return sid, {"neighbors": nb, "gspphot": gsp, "sed_and_spectra": sed, "bp_rp": bp_rp}


def main() -> None:
    t0 = time.time()
    out_dir = Path("runs/audit_v4")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    cases = json.loads(Path("site/data/flagship_cases.json").read_text(encoding="utf-8"))
    print(f"Running v4.0 Anti-Impostor Audit (5\" neighbors, GSP-Phot A_G, 2MASS/WISE, APOGEE/LAMOST/GALAH) on {len(cases)} cases...", flush=True)

    ext_by_sid: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for i, (sid, res) in enumerate(ex.map(_audit_one_external, cases), 1):
            ext_by_sid[sid] = res
            nb = res["neighbors"]
            sed = res["sed_and_spectra"]
            gsp = res["gspphot"] or {}
            sp_list = [s["survey"] for s in sed.get("archival_spectra") or []]
            print(
                f"  [Ext {i:2d}/{len(cases)}] {sid:19s} | 5\"={nb['status']:12s} (N={nb['n_neighbors_5arcsec']}) | "
                f"A_G={str(gsp.get('ag_gspphot')):5s} | NIR_exc={str(sed.get('nir_excess_mag')):6s} | "
                f"Spectra={','.join(sp_list) or 'None'}",
                flush=True,
            )

    # Now compute Shahaf triple-triage + 4-panel 2D sky-orbit plots for all 23 dual cases,
    # and run closed-orbit H1-vs-H_acc + 4D REML MCMC for all 9 astrometry-only cases!
    v3_epochs = Path("runs/zenodo_upload_ready_v3/epochs")
    audit_results: dict[str, dict[str, Any]] = {}
    rng = np.random.default_rng(2026)

    for c in cases:
        sid = str(c["source_id"])
        ext = ext_by_sid[sid]
        gsp = ext["gspphot"] or {}
        nb = ext["neighbors"]
        sed = ext["sed_and_spectra"]
        dos, src_run = _find_dossier(sid)
        dm = dos["metadata"]
        bp_rp = float(ext["bp_rp"])
        ag = float(gsp.get("ag_gspphot") or 0.0)
        ebr = float(gsp.get("ebpminrp_gspphot") or 0.0)
        plx = float(dm["parallax_mas"])
        mg_0 = absolute_g_mag(float(c["g_mag"]), plx) - ag
        bp_rp_0 = bp_rp - ebr

        if c["evidence_tier"] == "dual_ast_rvs":
            jm = c["joint_mcmc"]
            m1 = float(jm["host_mass_used_msun"])
            m2_med = float(jm["m2_dyn_msun"]["median"])
            m2_err = 0.5 * (float(jm["m2_dyn_msun"]["err_plus"]) + float(jm["m2_dyn_msun"]["err_minus"]))
            fp_med = float(jm["dilution_a0_over_a1"]["median"])
            fp_err = 0.5 * (float(jm["dilution_a0_over_a1"]["err_plus"]) + float(jm["dilution_a0_over_a1"]["err_minus"]))

            # Draw synthetic posterior ensemble matching the calibrated marginal summary for Shahaf triage
            m2_draws = np.maximum(0.005, rng.normal(m2_med, max(m2_err, 0.01), size=2500))
            fp_draws = np.clip(rng.normal(fp_med, max(fp_err, 0.015), size=2500), 0.02, 1.0)
            shahaf = evaluate_shahaf_triage(m1, mg_0, m2_draws, fp_draws)

            # Render 4-panel 2D Sky-Plane Orbit + Shahaf Exclusion + CMD/SED plot!
            ast_csv = v3_epochs / f"{sid}_epoch_astrometry.csv"
            rvs_csv = v3_epochs / f"{sid}_epoch_rvs.csv"
            ep = _load_ast_csv(ast_csv, sid)
            t_rv, y_rv, s_rv = _clean_rvs_dataframe(pd.read_csv(rvs_csv))
            c0 = dos["model_comparison"]["h1_kepler"]["components"][0]
            orb = {
                "period_days": jm["period_days"]["median"],
                "eccentricity": jm["eccentricity"]["median"],
                "tp_yr": float(c0["tp_yr"]),
                "a0_mas": jm["a0_mas"]["median"],
                "inclination_deg": jm["inclination_deg"]["median"],
                "omega_deg": jm["omega_deg"]["median"],
                "big_omega_deg": jm["big_omega_deg"]["median"],
                "k1_kms": jm["k1_rv_kms"]["median"],
            }
            sky_fig = fig_dir / f"{sid}_sky_dossier.png"
            render_4panel_sky_shahaf_figure(
                source_id=sid,
                title_subtitle=f"{c['category_label']} · {shahaf['shahaf_code']}",
                orbit=orb,
                t_ast_yr=np.asarray(ep.obs_time_tcb_yr),
                y_ast_mas=np.asarray(ep.centroid_pos_al_mas),
                s_ast_mas=np.asarray(ep.centroid_pos_error_al_mas),
                psi_rad=np.asarray(ep.scan_pos_angle_rad),
                pi_al=np.asarray(ep.parallax_factor_al),
                m1_msun=m1,
                mg_0=mg_0,
                bp_rp_0=bp_rp_0,
                q_med=m2_med / max(m1, 0.1),
                q_err=m2_err / max(m1, 0.1),
                f_phot_med=fp_med,
                f_phot_err=fp_err,
                shahaf_info=shahaf,
                neighbor_info=nb,
                sed_info=sed,
                t_rv_yr=t_rv,
                y_rv_kms=y_rv,
                s_rv_kms=s_rv,
                output_path=sky_fig,
            )
            audit_results[sid] = {
                "evidence_tier": "dual_ast_rvs",
                "mg_0": round(mg_0, 3),
                "bp_rp_0": round(bp_rp_0, 3),
                "gspphot": gsp,
                "neighbors": nb,
                "sed_and_spectra": sed,
                "shahaf": shahaf,
                "sky_figure": str(sky_fig),
            }
            print(
                f"  [Dual Shahaf] {sid:19s} | M2={m2_med:.2f} Msun | f_phot={fp_med:.2f} | "
                f"f_tr_max={shahaf['f_phot_triple_max_at_q']:.2f} | P_III={shahaf['p_above_triple_max']*100:4.0f}% | {shahaf['shahaf_code']}",
                flush=True,
            )
        else:
            # Astrometry-only Track B candidate: run H1-vs-H_acc7/H_acc9 closed-orbit check + real 4D REML MCMC!
            ep_csv = src_run / "exoplanetlab_exports" / f"{sid}_epoch_astrometry.csv"
            ep = _load_ast_csv(ep_csv, sid)
            meta = SourceMetadata(**dm)
            comp, _, _ = run_model_competition(ep, meta, try_two_planet=False, n_periodogram_grid=220)
            bic_acc = min(comp.h_acc7.bic_student_t, comp.h_acc9.bic_student_t)
            dbic_vs_acc = float(bic_acc - comp.h1_kepler.bic_student_t)
            baseline_d = float(np.ptp(ep.obs_time_tcb_yr) * JULIAN_YEAR_DAYS)
            c0 = comp.h1_kepler.components[0]
            is_closed_orbit = bool(dbic_vs_acc >= 15.0 and c0.period_days <= 1.35 * baseline_d)

            # Real 4D Laplace-REML + astrometric-jitter MCMC (replaces placeholder error bars!)
            ps = run_mcmc_posterior(ep, meta, c0, n_walkers=28, n_steps=900, n_burn=350, seed=42)
            audit_results[sid] = {
                "evidence_tier": "astrometry_only",
                "mg_0": round(mg_0, 3),
                "bp_rp_0": round(bp_rp_0, 3),
                "gspphot": gsp,
                "neighbors": nb,
                "sed_and_spectra": sed,
                "delta_bic_h1_vs_accel": round(dbic_vs_acc, 2),
                "baseline_days": round(baseline_d, 1),
                "is_closed_orbit": is_closed_orbit,
                "reml_posterior": ps.model_dump(),
            }
            print(
                f"  [Ast-Only REML] {sid:19s} | P={ps.period_days.median:6.1f}d | M2={ps.m2_min_mjup.median:5.1f} MJ | "
                f"dBIC_vs_acc={dbic_vs_acc:+6.1f} | closed={is_closed_orbit} | Rhat={ps.max_rhat:.3f}",
                flush=True,
            )

    out_path = out_dir / "anti_impostor_audit_32.json"
    out_path.write_text(json.dumps(audit_results, indent=2), encoding="utf-8")
    n_c3 = sum(1 for v in audit_results.values() if (v.get("shahaf") or {}).get("shahaf_code") == "CLASS_III")
    n_nb_bad = sum(1 for v in audit_results.values() if not v["neighbors"]["passed"])
    n_closed = sum(1 for v in audit_results.values() if v["evidence_tier"] == "astrometry_only" and v["is_closed_orbit"])
    print(f"\nDONE in {time.time() - t0:.1f}s: Shahaf Class III={n_c3}, 5\" Contaminated={n_nb_bad}, Ast-Only Closed Orbits={n_closed}/9 -> {out_path}")


if __name__ == "__main__":
    main()
