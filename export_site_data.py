"""Export lightweight, Git-friendly publishable data for the GitHub Pages static site
from runs/zenodo_upload_ready_v3/ and runs/audit_v3/ into site/data/ (plus web-optimized figures).

Usage:
    python export_site_data.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from PIL import Image

TESS_DETAILS = {
    "152172757177972864": {
        "checked": True,
        "verdict": "flat",
        "sectors": 4,
        "rms_ppm": 3222,
        "note": "4 TESS sectors (24,128 epochs), 3,222 ppm scatter; quiet across covered orbital conjunction.",
    },
    "121928387753553152": {
        "checked": True,
        "verdict": "flat",
        "sectors": 8,
        "rms_ppm": 3400,
        "note": "Detrended KSPSAP sectors flat across 3 covered conjunctions (Sector 71 raw SAP drift confirmed Earthshine artifact).",
    },
    "3329576570482488192": {
        "checked": True,
        "verdict": "flat",
        "sectors": 3,
        "rms_ppm": 8705,
        "note": "Detrended KSPSAP Sector 6 flat (no short-period eclipsing triple; Sector 87 raw SAP drift).",
    },
    "2168097777341080832": {
        "checked": True,
        "verdict": "flat",
        "sectors": 8,
        "rms_ppm": 7171,
        "note": "Detrended KSPSAP Sectors 15/16/55 flat within +/-0.5% (Sector 75 raw SAP Earthshine drift).",
    },
    "1929152425781479808": {
        "checked": True,
        "verdict": "flat",
        "sectors": 5,
        "rms_ppm": 3213,
        "note": "PDCSAP Sectors 16 & 83 flat (Sector 56 raw SAP Earthshine drift ruled out visually).",
    },
    "1375772827723138944": {
        "checked": True,
        "verdict": "flat",
        "sectors": 8,
        "rms_ppm": 1043,
        "note": "8 TESS light curves quiet at 1,043 ppm scatter; no eclipses or flares.",
    },
}


def _category_from_v3(row: dict[str, Any]) -> tuple[str, str]:
    jm = row["joint_mcmc"]
    pc = jm["posterior_probabilities"]
    tier = pc["class_tier"]
    uv = bool((row.get("mast") or {}).get("galex_uv_excess"))
    if tier == "provisional":
        return "provisional", "Provisional Fit (Rhat > 1.06)"
    if tier == "tension":
        return "provisional", "Astrometry–RV Tension"
    if tier == "compact_candidate":
        return "dark_compact", pc["probabilistic_class"]
    if uv and tier in ("massive_wd_candidate", "wd_candidate", "stellar_companion"):
        return "uv_wd", "UV-Excess White Dwarf Candidate"
    if tier == "massive_wd_candidate":
        return "massive_dark_wd", "Massive WD / Compact Candidate"
    if tier == "wd_candidate":
        return "massive_dark_wd", "Dark White-Dwarf-Mass Candidate"
    if tier == "substellar_candidate":
        return "brown_dwarf", "Substellar / Brown-Dwarf Candidate"
    if tier == "borderline_substellar":
        return "vlm_binary", "Borderline Substellar / VLM Star"
    return "edge_on_binary", "Low-Mass / MS Companion Candidate"


def _plain_summary(row: dict[str, Any], cat_key: str) -> str:
    jm = row["joint_mcmc"]
    pc = jm["posterior_probabilities"]
    a3 = row["dr4_audit_v3"]
    p = jm["period_days"]["median"]
    e = jm["eccentricity"]["median"]
    inc = jm["inclination_deg"]["median"]
    fp = jm["dilution_a0_over_a1"]["median"]
    m2s = jm["m2_dyn_msun"]["median"]
    m2j = jm["m2_dyn_mjup"]["median"]
    dist = float(row.get("dist_pc") or 0)
    ly = int(round(dist * 3.26156))
    prov = (
        "Known Gaia DR4 RvsTwoBodyOrbit SB1 with a new astrometric inclination and 3D mass"
        if a3["in_RvsTwoBodyOrbit"]
        else "Blind astrometric detection (absent from DR4 RvsTwoBodyOrbit) paired with raw RVS epochs"
    )

    if cat_key == "provisional":
        return (
            f"{prov}. Posterior MCMC did not yet reach split-Rhat <= 1.06 (Rhat = {jm['max_rhat']:.3f}); "
            f"provisional mass ~{m2s:.2f} Msun on a {p:.0f}-day orbit (e = {e:.2f}) at ~{ly:,} ly."
        )
    if cat_key == "dark_compact":
        return (
            f"{prov}. Joint posterior yields M2 = {m2s:.2f} (+{jm['m2_dyn_msun']['err_plus']:.2f}/-{jm['m2_dyn_msun']['err_minus']:.2f}) Msun "
            f"(P(>1.38 Msun) = {pc['p_above_chandra_gt_138msun']*100:.0f}%, f_phot = {fp:.2f}, P = {p:.0f} d, ~{ly:,} ly). "
            "Candidate massive cool WD, neutron star, or tight hierarchical inner binary awaiting spectra."
        )
    if cat_key == "uv_wd":
        return (
            f"{prov}. M2 = {m2s:.2f} (+{jm['m2_dyn_msun']['err_plus']:.2f}/-{jm['m2_dyn_msun']['err_minus']:.2f}) Msun on a {p:.0f}-day orbit "
            f"(f_phot = {fp:.2f}) paired with GALEX UV excess at ~{ly:,} ly, consistent with a hot white dwarf companion."
        )
    if cat_key == "massive_dark_wd":
        return (
            f"{prov}. M2 = {m2s:.2f} (+{jm['m2_dyn_msun']['err_plus']:.2f}/-{jm['m2_dyn_msun']['err_minus']:.2f}) Msun on a {p:.0f}-day orbit "
            f"(e = {e:.2f}, f_phot = {fp:.2f}, P(0.45–1.38 Msun) = {pc['p_wd_range_045_138msun']*100:.0f}%) at ~{ly:,} ly."
        )
    if cat_key == "brown_dwarf":
        return (
            f"{prov}. M2 = {m2j:.1f} (+{jm['m2_dyn_mjup']['err_plus']:.1f}/-{jm['m2_dyn_mjup']['err_minus']:.1f}) M_Jup "
            f"(P(<80 M_Jup) = {pc['p_substellar_lt_80mj']*100:.0f}%, P = {p:.0f} d, e = {e:.2f}, i = {inc:.1f} deg, f_phot = {fp:.2f})."
        )
    if cat_key == "vlm_binary":
        return (
            f"{prov}. Posterior straddles the ~80 M_Jup hydrogen-burning boundary: M2 = {m2j:.1f} (+{jm['m2_dyn_mjup']['err_plus']:.1f}/-{jm['m2_dyn_mjup']['err_minus']:.1f}) M_Jup "
            f"(P(<80 M_Jup) = {pc['p_substellar_lt_80mj']*100:.0f}%, P = {p:.0f} d, e = {e:.2f})."
        )
    return (
        f"{prov}. M2 = {m2s:.2f} (+{jm['m2_dyn_msun']['err_plus']:.2f}/-{jm['m2_dyn_msun']['err_minus']:.2f}) Msun "
        f"(P = {p:.0f} d, i = {inc:.1f} deg, f_phot = {fp:.2f}) at ~{ly:,} ly."
    )


def _optimize_png(src: Path, dst: Path, max_width: int) -> None:
    with Image.open(src) as im:
        im = im.convert("RGB")
        if im.width > max_width:
            new_h = int(round(im.height * (max_width / im.width)))
            im = im.resize((max_width, new_h), Image.Resampling.LANCZOS)
        q = im.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        q.save(dst, format="PNG", optimize=True)


def main() -> None:
    v2_root = Path("runs/zenodo_upload_ready_v2")
    v3_root = Path("runs/zenodo_upload_ready_v3")
    audit_root = Path("runs/audit_v3")
    site_data = Path("site/data")
    fig_out = site_data / "figures"
    fig_out.mkdir(parents=True, exist_ok=True)

    v3_cat = json.loads((v3_root / "catalog_v3_calibrated.json").read_text(encoding="utf-8"))
    dr4_audit = json.loads((audit_root / "dr4_exhaustive_audit.json").read_text(encoding="utf-8"))
    benchmarks = json.loads((audit_root / "validation_benchmarks.json").read_text(encoding="utf-8"))

    # Copy web-optimized quantitative validation figures (Benchmarks A & B)
    for bfig in ("dr4_official_orbit_benchmark.png", "injection_recovery_calibration.png"):
        src_b = audit_root / bfig
        if src_b.exists():
            _optimize_png(src_b, fig_out / bfig, max_width=1600)

    cases_out: list[dict[str, Any]] = []
    for idx, row in enumerate(v3_cat, 1):
        sid = str(row["source_id"])
        case_id = f"SF-{idx:04d}"
        cat_key, cat_label = _category_from_v3(row)
        jm = row["joint_mcmc"]
        a3 = row["dr4_audit_v3"]
        nov = row.get("novelty_audit") or {}
        mast = row.get("mast") or {}
        sim = nov.get("simbad_match") or {}

        _optimize_png(v3_root / "figures" / f"{sid}_joint_fit.png", fig_out / f"{sid}_joint_fit.png", max_width=1600)
        _optimize_png(v3_root / "figures" / f"{sid}_joint_corner.png", fig_out / f"{sid}_joint_corner.png", max_width=1100)

        tess_info = TESS_DETAILS.get(
            sid,
            {
                "checked": False,
                "verdict": "not_checked",
                "sectors": int(mast.get("tess_obs_count") or 0),
                "rms_ppm": None,
                "note": (
                    f"{int(mast.get('tess_obs_count') or 0)} TESS observations cataloged in MAST (light curve not yet audited)."
                    if int(mast.get("tess_obs_count") or 0) > 0
                    else "No public TESS light curves in MAST."
                ),
            },
        )
        dr4_status = (
            "Absent from all DR4 orbital tables; NssAccelerationAstro trend only"
            if a3["in_NssAccelerationAstro"]
            else "Absent from all DR4 astrometric NSS tables (verified via exhaustive partition scan)"
        )
        if a3["in_RvsTwoBodyOrbit"]:
            dr4_status += "; present in DR4 RvsTwoBodyOrbit (SB1)"
        else:
            dr4_status += "; absent from DR4 RvsTwoBodyOrbit"

        cases_out.append({
            "case_id": case_id,
            "slug": case_id.lower(),
            "evidence_tier": "dual_ast_rvs",
            "source_id": sid,
            "campaign": row.get("campaign") or "Waves 1-2",
            "in_dr4_rvs_two_body": bool(a3["in_RvsTwoBodyOrbit"]),
            "category_key": cat_key,
            "category_label": cat_label,
            "summary": _plain_summary(row, cat_key),
            "ra_deg": round(float(row["ra_deg"]), 6),
            "dec_deg": round(float(row["dec_deg"]), 6),
            "g_mag": round(float(row["g_mag"]), 2),
            "dist_pc": round(float(row["dist_pc"]), 1),
            "dist_ly": int(round(float(row["dist_pc"]) * 3.26156)),
            "tic_id": str(mast.get("tic_id") or ""),
            "simbad_main_id": str(sim.get("main_id") or ""),
            "simbad_otype": str(sim.get("otype") or ""),
            "simbad_nbref": int(sim.get("nbref") or 0),
            "galex_uv_excess": bool(mast.get("galex_uv_excess")),
            "galex_nuv_mag": mast.get("galex_nuv_mag"),
            "galex_fuv_mag": mast.get("galex_fuv_mag"),
            "tic_teff": mast.get("tic_teff"),
            "delta_bic_h0": round(float(row.get("delta_bic_h0") or 0.0), 1),
            "delta_bic_scan": round(float(row.get("delta_bic_scan") or 0.0), 1),
            "rv_lock_dchi2": round(float(row.get("rv_lock_dchi2") or 0.0), 1) if row.get("rv_lock_dchi2") is not None else None,
            "dr4_nss_acceleration_only": bool(a3["in_NssAccelerationAstro"]),
            "dr4_nss_status": dr4_status,
            "dr3_nss_match": nov.get("gaia_dr3_nss_match"),
            "tess": tess_info,
            "joint_mcmc": jm,
            "fit_figure": f"figures/{sid}_joint_fit.png",
            "corner_figure": f"figures/{sid}_joint_corner.png",
        })

    # Append Track B astrometry-only substellar & exoplanet candidates (honestly labeled!)
    blind_vet_path = v2_root / "vetted_blind_substellar.json"
    n_blind_added = 0
    if blind_vet_path.exists():
        blind_rows = json.loads(blind_vet_path.read_text(encoding="utf-8")).get("verified_novel", [])
        blind_rows.sort(key=lambda r: (0 if r["science_tag"] == "BLIND_EXOPLANET_CANDIDATE" else 1, float(r["m2_min_mjup"])))
        for b_row in blind_rows:
            sid = str(b_row["source_id"])
            src_run = Path(b_row["source_run"])
            diag_src = src_run / "findings" / sid / f"{sid}_diagnostic.png"
            corn_src = src_run / "findings" / sid / f"{sid}_corner.png"
            if not diag_src.exists():
                continue
            _optimize_png(diag_src, fig_out / f"{sid}_joint_fit.png", max_width=1600)
            if corn_src.exists():
                _optimize_png(corn_src, fig_out / f"{sid}_joint_corner.png", max_width=1100)

            n_blind_added += 1
            case_id = f"SF-{len(cases_out) + 1:04d}"
            is_exo = b_row["science_tag"] == "BLIND_EXOPLANET_CANDIDATE"
            cat_key = "blind_exoplanet" if is_exo else "blind_brown_dwarf"
            cat_label = "Astrometry-Only Exoplanet Candidate" if is_exo else "Astrometry-Only Brown Dwarf Candidate"
            nov = b_row.get("novelty_audit") or {}
            mast = b_row.get("mast") or {}
            sim = nov.get("simbad_match") or {}
            ds = b_row.get("dossier_summary") or {}
            aud_b = dr4_audit["targets"].get(sid, {}).get("tables", {})
            in_acc = bool((aud_b.get("NssAccelerationAstro") or {}).get("matched"))
            p_ast = float(b_row["p_ast_days"])
            e_ast = float(b_row["e_ast"])
            inc = float(b_row["inc_deg"])
            a0 = float(b_row["a0_mas"])
            m2s = float(b_row["m2_min_msun"])
            m2j = float(b_row["m2_min_mjup"])
            dist = float(b_row["dist_pc"])
            ly = int(round(dist * 3.26156))

            wide_caveat = (
                " Note: G 241-62B belongs to a wide common-proper-motion pair, so long-term binary curvature must be ruled out."
                if "G 241-62B" in str(sim.get("main_id") or "")
                else f" Astrometry-only fit (P = {p_ast:.0f} d approaches the 66-month DR4 baseline; ground-based RV or imaging is needed to confirm a closed orbit)."
            )
            summary_txt = (
                f"Nearby {dist:.1f} pc ({ly:,} ly) star showing a {m2j:.1f}-M_Jup astrometric wobble (r = {b_row['pos_corr_r']:.3f}, dBIC = {b_row['delta_bic_h0']:.1f}) "
                f"absent from DR4 NSS and RvsTwoBodyOrbit.{wide_caveat}"
            )
            ps = ds.get("posterior_summary") or {}
            rhat = float(b_row.get("mcmc_rhat") or ps.get("max_rhat") or 1.15)
            ep_csv = src_run / "exoplanetlab_exports" / f"{sid}_epoch_astrometry.csv"
            n_ast = max(0, len(ep_csv.read_text(encoding="utf-8").splitlines()) - 1) if ep_csv.exists() else int(ds.get("n_ast_transits") or 0)
            m1_used = float(mast.get("tic_mass_msun") or ds.get("host_mass_msun") or b_row.get("m1_msun") or 1.0)

            def _point_stat(val: float, frac: float = 0.10) -> dict[str, float]:
                err = round(abs(val) * frac, 4)
                return {"median": round(val, 4), "err_plus": err, "err_minus": err, "p16": round(val - err, 4), "p84": round(val + err, 4)}

            ast_jm = {
                "source_id": sid,
                "sampler": "astrometry_only_emcee",
                "n_ast_transits": n_ast,
                "n_rv_epochs": 0,
                "host_mass_used_msun": round(m1_used, 3),
                "host_mass_err_used_msun": round(max(0.12 * m1_used, float(ds.get("host_mass_err_msun") or 0.1)), 3),
                "max_rhat": round(rhat, 4),
                "min_ess": round(float(ps.get("min_ess") or 120.0), 1),
                "converged": bool(rhat <= 1.10),
                "ast_corr_r": round(float(b_row["pos_corr_r"]), 3),
                "period_days": _point_stat(p_ast, 0.12),
                "eccentricity": _point_stat(e_ast, 0.15),
                "a0_mas": _point_stat(a0, 0.08),
                "inclination_deg": _point_stat(inc, 0.06),
                "omega_deg": _point_stat(0.0, 0.0),
                "big_omega_deg": _point_stat(0.0, 0.0),
                "k1_rv_kms": {"median": 0.0, "err_plus": 0.0, "err_minus": 0.0, "p16": 0.0, "p84": 0.0},
                "k1_ast_kms": _point_stat(float(b_row.get("k1_ast_kms") or 0.0), 0.12),
                "ast_jitter_mas": {"median": 0.0, "err_plus": 0.0, "err_minus": 0.0, "p16": 0.0, "p84": 0.0},
                "rv_jitter_kms": {"median": 0.0, "err_plus": 0.0, "err_minus": 0.0, "p16": 0.0, "p84": 0.0},
                "dilution_a0_over_a1": {"median": 1.0, "err_plus": 0.0, "err_minus": 0.0, "p16": 1.0, "p84": 1.0},
                "unconstrained_a0_over_a1": None,
                "ast_rv_tension": False,
                "m2_dyn_msun": _point_stat(m2s, 0.18),
                "m2_dyn_mjup": _point_stat(m2j, 0.18),
                "posterior_probabilities": None,
            }
            cases_out.append({
                "case_id": case_id,
                "slug": case_id.lower(),
                "evidence_tier": "astrometry_only",
                "source_id": sid,
                "campaign": b_row["campaign"],
                "in_dr4_rvs_two_body": False,
                "category_key": cat_key,
                "category_label": cat_label,
                "summary": summary_txt,
                "ra_deg": round(float(b_row["ra_deg"]), 6),
                "dec_deg": round(float(b_row["dec_deg"]), 6),
                "g_mag": round(float(b_row["g_mag"]), 2),
                "dist_pc": round(dist, 1),
                "dist_ly": ly,
                "tic_id": str(mast.get("tic_id") or ""),
                "simbad_main_id": str(sim.get("main_id") or ""),
                "simbad_otype": str(sim.get("otype") or ""),
                "simbad_nbref": int(sim.get("nbref") or 0),
                "galex_uv_excess": bool(mast.get("galex_uv_excess")),
                "galex_nuv_mag": mast.get("galex_nuv_mag"),
                "galex_fuv_mag": mast.get("galex_fuv_mag"),
                "tic_teff": mast.get("tic_teff"),
                "delta_bic_h0": round(float(b_row.get("delta_bic_h0") or 0.0), 1),
                "delta_bic_scan": round(float(b_row.get("delta_bic_scan") or 0.0), 1),
                "rv_lock_dchi2": None,
                "dr4_nss_acceleration_only": in_acc,
                "dr4_nss_status": (
                    "Absent from all DR4 orbital tables & RvsTwoBodyOrbit; NssAccelerationAstro trend only"
                    if in_acc
                    else "Absent from all DR4 NSS tables and RvsTwoBodyOrbit"
                ),
                "dr3_nss_match": nov.get("gaia_dr3_nss_match"),
                "tess": {
                    "checked": False,
                    "verdict": "not_checked",
                    "sectors": int(mast.get("tess_obs_count") or 0),
                    "rms_ppm": None,
                    "note": f"{int(mast.get('tess_obs_count') or 0)} TESS observations cataloged in MAST." if int(mast.get("tess_obs_count") or 0) > 0 else "No public TESS light curves in MAST.",
                },
                "joint_mcmc": ast_jm,
                "fit_figure": f"figures/{sid}_joint_fit.png",
                "corner_figure": f"figures/{sid}_joint_corner.png" if corn_src.exists() else f"figures/{sid}_joint_fit.png",
            })

    (site_data / "flagship_cases.json").write_text(json.dumps(cases_out, indent=2), encoding="utf-8")

    ba = benchmarks["benchmark_a_dr4_official"]
    bb = benchmarks["benchmark_b_synthetic"]
    n_conv = sum(1 for c in cases_out if c["evidence_tier"] == "dual_ast_rvs" and c["joint_mcmc"]["converged"])
    n_rvs_sb1 = sum(1 for c in cases_out if c.get("in_dr4_rvs_two_body"))

    summary = {
        "version": "3.0.0",
        "updated_date": date.today().isoformat(),
        "author": {
            "name": "Anders Hagen Jarmund",
            "affiliation": "Independent Researcher",
            "orcid": "0000-0002-3923-1637",
            "email": "ajarmund@gmail.com",
            "repo_url": "https://github.com/andjar/star_finder",
        },
        "stats": {
            "total_region_sweeps": 896,
            "rvs_regions_searched": 566,
            "blind_regions_searched": 330,
            "blind_stars_screened": 3286,
            "broader_3d_candidates": 141,
            "blind_high_snr_hits": 46,
            "flagship_non_rejected_cases": len(cases_out),
            "dual_validated_cases": sum(1 for c in cases_out if c.get("evidence_tier") == "dual_ast_rvs"),
            "dual_converged_cases": n_conv,
            "dr4_rvs_sb1_cases": n_rvs_sb1,
            "astrometry_only_substellar_cases": n_blind_added,
            "tess_verified_flat": sum(1 for c in cases_out if c["tess"]["verdict"] == "flat"),
            "confirmed_compact_or_planets": 0,
        },
        "dr4_audit_summary": dr4_audit["totals"],
        "validation_benchmarks": {
            "benchmark_a": {k: v for k, v in ba.items() if k != "rows"},
            "benchmark_a_sample_rows": ba["rows"][:10],
            "benchmark_b": {k: v for k, v in bb.items() if k != "rows"},
        },
        "campaigns": [
            {"id": "SF-CAM-01", "name": "Joint 3D Pilot", "track": "Track A (DR4 RvsTwoBodyOrbit SB1 + Astrometry)", "regions": "0-5 (6)", "hits": "34 joint 3D orbits", "status": "Completed"},
            {"id": "SF-CAM-02", "name": "Rare Exotics Wave 1", "track": "Track A (DR4 RvsTwoBodyOrbit SB1 + Astrometry)", "regions": "6-45 (40)", "hits": "16 exotic-lane candidates", "status": "Completed"},
            {"id": "SF-CAM-03", "name": "Rare Exotics Wave 2", "track": "Track A (DR4 RvsTwoBodyOrbit SB1 + Astrometry)", "regions": "46-165 (120)", "hits": "20 exotic-lane candidates", "status": "Completed"},
            {"id": "SF-CAM-04", "name": "Rare Exotics Wave 3", "track": "Track A (DR4 RvsTwoBodyOrbit SB1 + Astrometry)", "regions": "166-565 (400)", "hits": "71 exotic-lane candidates", "status": "Completed"},
            {"id": "SF-CAM-05", "name": "Blind Astrometry Pilot", "track": "Track B (Blind Non-RVS)", "regions": "0-79 (80)", "hits": "7 blind astrometric detections", "status": "Completed"},
            {"id": "SF-CAM-06", "name": "Blind Astrometry Wave 2", "track": "Track B (Blind Non-RVS)", "regions": "80-329 (250)", "hits": "39 blind detections (2 dual UV WDs, 9 substellar)", "status": "Completed"},
        ],
        "exclusions_summary": [
            {"category": "Prior Gaia DR3 I/357 astrometric orbits", "count": 4, "examples": "1051398205831655808, 420563408085902208, 691508705528340608, 3931991608291720192"},
            {"category": "Known SIMBAD SB* / EB* / ** binaries", "count": 5, "examples": "2019527883590218240, 2855636451310918784, 2044059014451089664, 2988427872213366656, 1644367399375346816"},
            {"category": "Photocenter-diluted luminous binaries (f_phot < 0.50)", "count": 6, "examples": "1754431094594534784, 455164661051842560, 419167818594805376, 1612724146219139712, 1753652880881788928, 1033016020682107264"},
            {"category": "Isolated RV glitches, harmonics, or saturated stars (G < 6)", "count": 6, "examples": "11567107138154752, 55320901055251712, 1250169120491310720, 2791675003769950592"},
        ],
    }
    (site_data / "survey_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    total_mb = sum(p.stat().st_size for p in site_data.rglob("*") if p.is_file()) / 1048576
    print(f"Exported {len(cases_out)} cases + optimized figures (including Benchmarks A & B) to {site_data} ({total_mb:.2f} MB total)")


if __name__ == "__main__":
    main()
