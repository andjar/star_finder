"""Export lightweight, Git-friendly publishable data for the GitHub Pages static site
from runs/zenodo_upload_ready_v2/ into site/data/ (plus web-optimized figures).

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
        "note": "PDCSAP Sectors 16 & 83 razor-flat (Sector 56 raw SAP Earthshine drift ruled out visually).",
    },
    "1375772827723138944": {
        "checked": True,
        "verdict": "flat",
        "sectors": 8,
        "rms_ppm": 1043,
        "note": "8 TESS light curves quiet at 1,043 ppm scatter; no eclipses or flares.",
    },
}


def _category_key(row: dict[str, Any]) -> tuple[str, str]:
    cls = str(row.get("joint_classification") or "")
    if "Dark Compact" in cls:
        return "dark_compact", "Dark Compact Candidate"
    if "Massive Dark WD" in cls:
        return "massive_dark_wd", "Massive Dark WD Candidate"
    if "UV-Excess" in cls:
        return "uv_wd", "UV-Excess White Dwarf Candidate"
    if "Brown Dwarf" in cls:
        return "brown_dwarf", "3D Brown Dwarf Candidate"
    if "M-Dwarf" in cls:
        return "vlm_binary", "VLM / BD Boundary"
    return "edge_on_binary", "Edge-On 3D Binary Candidate"


def _plain_summary(row: dict[str, Any], cat_key: str) -> str:
    jm = row["joint_mcmc"]
    p = jm["period_days"]["median"]
    e = jm["eccentricity"]["median"]
    inc = jm["inclination_deg"]["median"]
    dil = jm["dilution_a0_over_a1"]["median"]
    m2s = jm["m2_dyn_msun"]["median"]
    m2j = jm["m2_dyn_mjup"]["median"]
    dist = float(row.get("dist_pc") or 0)
    ly = int(round(dist * 3.26156))
    uv = bool((row.get("mast") or {}).get("galex_uv_excess"))

    if cat_key == "dark_compact":
        return (
            f"An unseen {m2s:.2f}-solar-mass companion orbiting a sun-like host every {p:.0f} days "
            f"at ~{ly:,} light-years, with a dark-consistent photocenter ratio (a0/a1 = {dil:.2f}). "
            "Candidate massive cool white dwarf, neutron star, or tight hierarchical inner binary."
        )
    if cat_key == "massive_dark_wd":
        return (
            f"A dark {m2s:.2f}-solar-mass companion on a {p:.0f}-day orbit (e = {e:.2f}, a0/a1 = {dil:.2f}) "
            f"about {ly:,} light-years away — matching the mass and darkness of a massive carbon-oxygen or O-Ne white dwarf."
        )
    if cat_key == "uv_wd":
        blind_note = " Discovered completely blind to Gaia's RVS orbital table." if row.get("campaign") == "Blind Wave 2" else ""
        return (
            f"A {m2s:.2f}-solar-mass companion on a {p:.0f}-day 3D orbit paired with GALEX ultraviolet excess "
            f"at ~{ly:,} light-years, pointing to a hot white dwarf orbiting a cooler host.{blind_note}"
        )
    if cat_key == "brown_dwarf":
        return (
            f"A dark {m2j:.0f}-Jupiter-mass substellar companion on an eccentric {p:.0f}-day 3D orbit "
            f"(i = {inc:.1f} deg, a0/a1 = {dil:.2f}) roughly {ly:,} light-years from Earth."
        )
    if cat_key == "vlm_binary":
        return (
            f"A highly eccentric (e = {e:.2f}) {p:.0f}-day orbit placing an unseen {m2s:.2f}-solar-mass "
            f"companion right at the hydrogen-burning boundary between brown dwarfs and red dwarfs."
        )
    return (
        f"An undiluted (a0/a1 = {dil:.2f}), nearly edge-on (i = {inc:.1f} deg) {p:.0f}-day 3D binary "
        f"with a {m2s:.2f}-solar-mass companion about {ly:,} light-years away."
    )


def _optimize_png(src: Path, dst: Path, max_width: int) -> None:
    """Save a crisp web-optimized PNG (quantized 256-color palette preserves scientific plots cleanly at ~1/3 size)."""
    with Image.open(src) as im:
        im = im.convert("RGB")
        if im.width > max_width:
            new_h = int(round(im.height * (max_width / im.width)))
            im = im.resize((max_width, new_h), Image.Resampling.LANCZOS)
        q = im.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        q.save(dst, format="PNG", optimize=True)


def main() -> None:
    v2_root = Path("runs/zenodo_upload_ready_v2")
    site_data = Path("site/data")
    fig_out = site_data / "figures"
    fig_out.mkdir(parents=True, exist_ok=True)

    flagship = json.loads((v2_root / "catalog_flagship_23_joint_orbits_v2.json").read_text(encoding="utf-8"))

    cases_out: list[dict[str, Any]] = []
    for idx, row in enumerate(flagship, 1):
        sid = str(row["source_id"])
        case_id = f"SF-{idx:04d}"
        cat_key, cat_label = _category_key(row)
        jm = row["joint_mcmc"]
        nov = row.get("novelty_audit") or {}
        mast = row.get("mast") or {}
        sim = nov.get("simbad_match") or {}

        # Optimize figures for fast GitHub Pages loading and small Git repo size
        _optimize_png(v2_root / "figures" / f"{sid}_joint_fit.png", fig_out / f"{sid}_joint_fit.png", max_width=1600)
        _optimize_png(v2_root / "figures" / f"{sid}_joint_corner.png", fig_out / f"{sid}_joint_corner.png", max_width=1100)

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

        cases_out.append({
            "case_id": case_id,
            "slug": case_id.lower(),
            "source_id": sid,
            "campaign": row.get("campaign") or "Waves 1-2",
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
            "dr4_nss_acceleration_only": bool(nov.get("dr4_nss_acceleration_astro")),
            "dr4_nss_status": nov.get("dr4_nss_status") or "Absent from all DR4 astrometric NSS tables",
            "dr3_nss_match": nov.get("gaia_dr3_nss_match"),
            "tess": tess_info,
            "joint_mcmc": jm,
            "fit_figure": f"figures/{sid}_joint_fit.png",
            "corner_figure": f"figures/{sid}_joint_corner.png",
        })

    (site_data / "flagship_cases.json").write_text(json.dumps(cases_out, indent=2), encoding="utf-8")

    # Export survey_summary.json with exact stats, blind calibration, and transparent exclusion log
    summary = {
        "version": "2.0.0",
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
            "tess_verified_flat": sum(1 for c in cases_out if c["tess"]["verdict"] == "flat"),
            "confirmed_compact_or_planets": 0,
        },
        "campaigns": [
            {"id": "SF-CAM-01", "name": "Joint 3D Pilot", "track": "Track A (RVS + Astrometry)", "regions": "0-5 (6)", "hits": "34 dual-validated 3D orbits", "status": "Completed"},
            {"id": "SF-CAM-02", "name": "Rare Exotics Wave 1", "track": "Track A (RVS + Astrometry)", "regions": "6-45 (40)", "hits": "16 rare exotic candidates", "status": "Completed"},
            {"id": "SF-CAM-03", "name": "Rare Exotics Wave 2", "track": "Track A (RVS + Astrometry)", "regions": "46-165 (120)", "hits": "20 rare exotic candidates", "status": "Completed"},
            {"id": "SF-CAM-04", "name": "Rare Exotics Wave 3", "track": "Track A (RVS + Astrometry)", "regions": "166-565 (400)", "hits": "71 rare exotic candidates", "status": "Completed"},
            {"id": "SF-CAM-05", "name": "Blind Astrometry Calibration", "track": "Track B (Blind Non-RVS)", "regions": "0-79 (80)", "hits": "7 hits (Zeta Aur, HD 8673 b)", "status": "Completed"},
            {"id": "SF-CAM-06", "name": "Blind Astrometry Wave 2", "track": "Track B (Blind Non-RVS)", "regions": "80-329 (250)", "hits": "39 hits (2 flagship UV WDs)", "status": "Completed"},
        ],
        "blind_calibration": [
            {"source_id": "200929706966014976", "name": "Zeta Aurigae", "p_days": 986.4, "inc_deg": 88.5, "m2": "1.94 Msun", "r_ast": 0.997, "note": "Matches canonical K4Ib+B5V eclipsing orbit (972.2 d, ~88 deg)."},
            {"source_id": "317350357498173312", "name": "HD 8673 b", "p_days": 1817.6, "inc_deg": 92.3, "m2": "12.6 M_Jup", "r_ast": 0.996, "note": "Matches published 13.25 M_Jup companion; missed by DR4 GaiaExoplanetCandidates."},
            {"source_id": "127114543583090176", "name": "35 Ari", "p_days": 543.8, "inc_deg": 155.1, "m2": "1.49 Msun", "r_ast": 0.998, "note": "Known B3V spectroscopic binary recovered blind."},
            {"source_id": "135039063187620864", "name": "15 Tri", "p_days": 1003.0, "inc_deg": 147.5, "m2": "0.47 Msun", "r_ast": 0.991, "note": "Known M3III + hot UV companion recovered blind with GALEX excess."},
        ],
        "exclusions_summary": [
            {"category": "Prior Gaia DR3 I/357 astrometric orbits", "count": 4, "examples": "1051398205831655808, 420563408085902208, 691508705528340608, 3931991608291720192"},
            {"category": "Known SIMBAD SB* / EB* / ** binaries", "count": 5, "examples": "2019527883590218240, 2855636451310918784, 2044059014451089664, 2988427872213366656, 1644367399375346816"},
            {"category": "Photocenter-diluted luminous binaries (a0/a1 < 0.50)", "count": 6, "examples": "1754431094594534784, 455164661051842560, 419167818594805376, 1612724146219139712, 1753652880881788928, 1033016020682107264"},
            {"category": "Isolated RV glitches, harmonics, or saturated stars (G < 6)", "count": 6, "examples": "11567107138154752, 55320901055251712, 1250169120491310720, 2791675003769950592"},
        ],
    }
    (site_data / "survey_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    total_mb = sum(p.stat().st_size for p in site_data.rglob("*") if p.is_file()) / 1048576
    print(f"Exported {len(cases_out)} non-rejected cases + 46 web-optimized PNGs to {site_data} ({total_mb:.2f} MB total)")


if __name__ == "__main__":
    main()
