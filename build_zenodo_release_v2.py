"""Build the expanded v2.0.0 Zenodo release + 1-click Overleaf Technical Report & Visual Atlas
+ lint-verified AAS RNAAS Research Note for all 23 verified-novel, undiluted Gaia DR4 systems
discovered across 566 RVS-matched + 330 blind non-RVS sky regions (896 region sweeps total).

Outputs under runs/zenodo_upload_ready_v2/:
  - star_finder_gaia_dr4_overleaf_report_v2.0.zip  (1-click Overleaf upload: main.tex + references.bib + 46 PNGs)
  - star_finder_gaia_dr4_joint_3d_orbits_v2.0.zip  (Comprehensive master Zenodo deposit archive)
  - rnaas_catalog_manuscript_v2.tex + references.bib (Lint-verified <=1500 words, 23-row Table 1)
  - catalog_flagship_23_joint_orbits_v2.csv & .json
  - catalog_broader_survey_566s_v2.csv & catalog_blind_astrometry_330s_v2.csv
  - CITATION.cff, README_ZENODO.md, SHA256SUMS.txt, ZENODO_METADATA_COPY_PASTE.md
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import zipfile
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from build_zenodo_release import (
    AI_DISCLOSURE_SHORT,
    BLIND_BENCHMARK_META,
    _fmt_pm_compact,
    _shared_bibtex,
    _tex_escape,
    verify_overleaf_latex,
)
from star_finder.reporting.rnaas import (
    GAIA_DR4_ACKNOWLEDGMENT,
    lint_rnaas_manuscript,
    load_author_profile,
)

# 23 verified-novel, undiluted, visually audited flagship simultaneous joint MCMC systems
FLAGSHIP_23_SIDS = [
    # 7 Dark Compact Companion Candidates (1.17 - 1.62 Msun, a0/a1 = 0.76 - 0.95)
    "1088876468413417984",
    "224549037792719616",
    "121928387753553152",
    "4051628330348563840",
    "152172757177972864",
    "4046066042842894848",
    "2518407610777517312",
    # 7 Massive Dark White Dwarf Candidates (0.77 - 1.08 Msun, a0/a1 = 0.87 - 1.21)
    "3487173252878920832",
    "3758380199734920960",
    "3329576570482488192",
    "2912947807716539648",
    "2168097777341080832",
    "1263491490568880896",
    "3293973701075631488",
    # 5 GALEX UV-Excess White Dwarf Candidates (0.18 - 0.86 Msun; 2 Blind Wave 2!)
    "2647108882782701824",
    "1929152425781479808",
    "1375772827723138944",
    "1991597092737686016",
    "515698789120355328",
    # 4 Substellar Brown Dwarfs, VLM Boundary & Edge-On Binary
    "315779670777808896",
    "1362692311548464256",
    "1563629607712730496",
    "1102758455550081920",
]

TESS_FLAT_SIDS = {
    "152172757177972864",
    "121928387753553152",
    "3329576570482488192",
    "2168097777341080832",
    "1929152425781479808",
    "1375772827723138944",
}

SHORT_CLASS_V2 = {
    "1088876468413417984": "Dark Compact",
    "224549037792719616": "Dark Compact",
    "121928387753553152": "Dark Compact$^b$",
    "4051628330348563840": "Dark Compact",
    "152172757177972864": "Dark Compact$^b$",
    "4046066042842894848": "Dark Compact",
    "2518407610777517312": "Dark Compact",
    "3487173252878920832": "Massive Dark WD",
    "3758380199734920960": "Massive Dark WD",
    "3329576570482488192": "Massive Dark WD$^b$",
    "2912947807716539648": "Massive Dark WD",
    "2168097777341080832": "Massive Dark WD$^b$",
    "1263491490568880896": "Massive Dark WD$^c$",
    "3293973701075631488": "Massive Dark WD",
    "2647108882782701824": "UV-Excess WD",
    "1929152425781479808": "UV-Excess WD$^{b,d}$",
    "1375772827723138944": "UV-Excess WD$^{b,d}$",
    "1991597092737686016": "UV-Excess WD",
    "515698789120355328": "UV-Excess WD",
    "315779670777808896": "Brown Dwarf",
    "1362692311548464256": "Brown Dwarf",
    "1563629607712730496": "VLM / BD Edge",
    "1102758455550081920": "Edge-On Binary",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_all_broader_catalogs_v2(out_dir: Path) -> tuple[Path, Path, dict[str, int]]:
    # 1. All RVS-coupled 3D orbits across all 4 campaigns (566 sky regions total)
    rvs_runs = [
        ("dr4_exotic_hunt_wave3_overnight", Path("runs/dr4_exotic_hunt_wave3_overnight/rare_exotics_catalog.json")),
        ("dr4_exotic_hunt_wave2_120s", Path("runs/dr4_exotic_hunt_wave2_120s/rare_exotics_catalog.json")),
        ("dr4_exotic_hunt_40s", Path("runs/dr4_exotic_hunt_40s/rare_exotics_catalog.json")),
        ("dr4_joint_3d_hunt", Path("runs/dr4_joint_3d_hunt/validated_3d_catalog.json")),
    ]
    merged: dict[str, tuple[str, dict[str, Any]]] = {}
    counts: dict[str, int] = {}
    for name, p in rvs_runs:
        recs = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        counts[name] = len(recs)
        for r in recs:
            sid = str(r["source_id"])
            if sid not in merged or r.get("is_rare_exotic"):
                merged[sid] = (name, r)

    broader_csv = out_dir / "catalog_broader_survey_566s_v2.csv"
    b_fields = [
        "gaia_dr4_source_id", "survey_campaign", "sector", "g_mag", "dist_pc", "m1_msun",
        "pos_corr_r", "delta_bic_h0", "delta_bic_scan",
        "p_ast_days", "p_rv_days", "p_rel_diff_pct", "e_ast", "e_rv",
        "a0_mas", "inc_deg", "k1_ast_kms", "k1_rv_kms", "k1_ratio",
        "m2_min_msun", "m2_min_mjup", "rv_lock_dchi2", "science_tag",
    ]
    with broader_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=b_fields)
        w.writeheader()
        for sid, (run_name, r) in sorted(merged.items(), key=lambda kv: -(kv[1][1].get("rv_lock_dchi2") or 0.0)):
            w.writerow({
                "gaia_dr4_source_id": sid,
                "survey_campaign": run_name,
                "sector": r.get("sector", ""),
                "g_mag": r.get("g_mag", ""),
                "dist_pc": r.get("dist_pc", ""),
                "m1_msun": r.get("m1_msun", ""),
                "pos_corr_r": r.get("pos_corr_r", ""),
                "delta_bic_h0": r.get("delta_bic_h0", ""),
                "delta_bic_scan": r.get("delta_bic_scan", ""),
                "p_ast_days": r.get("p_ast_days", ""),
                "p_rv_days": r.get("p_rv_days", ""),
                "p_rel_diff_pct": r.get("p_rel_diff_pct", ""),
                "e_ast": r.get("e_ast", ""),
                "e_rv": r.get("e_rv", ""),
                "a0_mas": r.get("a0_mas", ""),
                "inc_deg": r.get("inc_deg", ""),
                "k1_ast_kms": r.get("k1_ast_kms", ""),
                "k1_rv_kms": r.get("k1_rv_kms", ""),
                "k1_ratio": r.get("k1_ratio", ""),
                "m2_min_msun": r.get("m2_min_msun", ""),
                "m2_min_mjup": r.get("m2_min_mjup", ""),
                "rv_lock_dchi2": r.get("rv_lock_dchi2", ""),
                "science_tag": r.get("science_tag", ""),
            })
    counts["broader_unique_total"] = len(merged)

    # 2. All Blind Astrometry hits across both waves (330 non-RVS sky regions total)
    blind_runs = [
        ("dr4_blind_exo_compact_80s", Path("runs/dr4_blind_exo_compact_80s/blind_discoveries_catalog.json")),
        ("dr4_blind_exo_compact_wave2_overnight", Path("runs/dr4_blind_exo_compact_wave2_overnight/blind_discoveries_catalog.json")),
    ]
    blind_merged: dict[str, tuple[str, dict[str, Any]]] = {}
    for name, p in blind_runs:
        recs = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        counts[name] = len(recs)
        for r in recs:
            blind_merged[str(r["source_id"])] = (name, r)

    blind_csv = out_dir / "catalog_blind_astrometry_330s_v2.csv"
    bl_fields = [
        "gaia_dr4_source_id", "survey_campaign", "lane", "sector", "g_mag", "dist_pc", "m1_msun",
        "pos_corr_r", "delta_bic_h0", "delta_bic_scan",
        "p_ast_days", "e_ast", "a0_mas", "inc_deg",
        "m2_min_msun", "m2_min_mjup", "rv_lock_dchi2", "tic_id", "galex_uv_excess", "science_tag",
    ]
    with blind_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=bl_fields)
        w.writeheader()
        for sid, (run_name, r) in sorted(blind_merged.items(), key=lambda kv: -float(kv[1][1].get("delta_bic_h0") or 0)):
            mast = r.get("mast") or {}
            w.writerow({
                "gaia_dr4_source_id": sid,
                "survey_campaign": run_name,
                "lane": r.get("lane", ""),
                "sector": r.get("sector", ""),
                "g_mag": r.get("g_mag", ""),
                "dist_pc": r.get("dist_pc", ""),
                "m1_msun": r.get("m1_msun", ""),
                "pos_corr_r": r.get("pos_corr_r", ""),
                "delta_bic_h0": r.get("delta_bic_h0", ""),
                "delta_bic_scan": r.get("delta_bic_scan", ""),
                "p_ast_days": r.get("p_ast_days", ""),
                "e_ast": r.get("e_ast", ""),
                "a0_mas": r.get("a0_mas", ""),
                "inc_deg": r.get("inc_deg", ""),
                "m2_min_msun": r.get("m2_min_msun", ""),
                "m2_min_mjup": r.get("m2_min_mjup", ""),
                "rv_lock_dchi2": r.get("rv_lock_dchi2", ""),
                "tic_id": mast.get("tic_id", ""),
                "galex_uv_excess": bool(mast.get("galex_uv_excess")),
                "science_tag": r.get("science_tag", ""),
            })
    counts["blind_unique_total"] = len(blind_merged)
    return broader_csv, blind_csv, counts


def write_flagship_23_catalogs(ordered: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    jpath = out_dir / "catalog_flagship_23_joint_orbits_v2.json"
    jpath.write_text(json.dumps(ordered, indent=2), encoding="utf-8")

    cpath = out_dir / "catalog_flagship_23_joint_orbits_v2.csv"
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
        "galex_uv_excess", "tess_obs_count", "tess_verified_flat",
        "dr4_nss_status", "dr3_nss_match", "joint_classification",
    ]
    with cpath.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for row in ordered:
            sid = str(row["source_id"])
            jm = row["joint_mcmc"]
            nov = row.get("novelty_audit") or {}
            sim = nov.get("simbad_match") or {}
            mast = row.get("mast") or {}
            w.writerow({
                "gaia_dr4_source_id": sid,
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
                "tess_verified_flat": sid in TESS_FLAT_SIDS,
                "dr4_nss_status": nov.get("dr4_nss_status", ""),
                "dr3_nss_match": nov.get("gaia_dr3_nss_match") or "None",
                "joint_classification": row.get("joint_classification", ""),
            })
    return cpath, jpath


def build_rnaas_v2(ordered: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    auth = load_author_profile()
    table_lines: list[str] = []
    for row in ordered:
        sid = str(row["source_id"])
        jm = row["joint_mcmc"]
        nov = row.get("novelty_audit") or {}
        dr4_flag = "$^a$" if nov.get("dr4_nss_acceleration_astro") else ""
        p_str = _fmt_pm_compact(jm["period_days"], 1) if jm["period_days"]["median"] >= 100 else _fmt_pm_compact(jm["period_days"], 2)
        e_str = f"{jm['eccentricity']['median']:.2f}"
        i_str = _fmt_pm_compact(jm["inclination_deg"], 1)
        k1_str = _fmt_pm_compact(jm["k1_rv_kms"], 1)
        m2s = jm["m2_dyn_msun"]
        m2j = jm["m2_dyn_mjup"]
        if m2s["median"] < 0.085:
            m2_str = f"${m2j['median']:.1f}_{{-{m2j['err_minus']:.1f}}}^{{+{m2j['err_plus']:.1f}}}\\,M_{{\\rm J}}$"
        else:
            m2_str = f"${m2s['median']:.2f}_{{-{m2s['err_minus']:.2f}}}^{{+{m2s['err_plus']:.2f}}}\\,M_\\odot$"
        dil_str = f"{jm['dilution_a0_over_a1']['median']:.2f}"
        n_str = f"{jm['n_ast_transits']}/{jm['n_rv_epochs']}"
        cls_str = SHORT_CLASS_V2[sid]
        table_lines.append(
            f"{sid}{dr4_flag} & {float(row['g_mag']):.2f} & {n_str} & {p_str} & {e_str} & {i_str} & {k1_str} & {m2_str} & {dil_str} & {cls_str} \\\\"
        )

    tex = r"""\documentclass[RNAAS]{aastex7}

\usepackage{amsmath}
\usepackage{booktabs}

\begin{document}

\title{Simultaneous Joint Astrometric and RVS 3D Orbits for 23 Uncataloged Dark Compact, White Dwarf, and Brown Dwarf Candidates in Gaia DR4}

\author[orcid=__ORCID__]{__NAME__}
\affiliation{__AFFILIATION__}
\email{__EMAIL__}

\begin{abstract}
We present simultaneous joint astrometric and radial-velocity (RVS) 3D Keplerian orbits for 23 bright, dark-consistent systems ($G = 9.5$--$14.2$) found by streaming raw ESA Gaia DR4 epoch data across 896 sky-region sweeps (566 RVS-matched, 330 blind). None appear in DR4 orbital catalogs (\texttt{NssTwoBodyOrbit}, \texttt{NssTwoBodyOrbitSupp}, \texttt{NssMultipleOrbits}, \texttt{GaiaExoplanetCandidates}, \texttt{BhTwoBodyOrbit}), Gaia DR3 \texttt{I/357} astrometric tables, or SIMBAD binary classes; four appear solely in \texttt{NssAccelerationAstro}. A coupled Student-$t$ Bayesian MCMC breaks the $180^\circ$ node flip and measures dilution-free $M_{2,\mathrm{dyn}}$ and $a_0/a_1 \ge 0.55$, revealing seven dark compact candidates ($1.17$--$1.62\,M_\odot$), seven massive dark white dwarfs ($0.77$--$1.08\,M_\odot$), five GALEX UV-excess white dwarfs, and two 3D brown dwarfs ($46$, $62\,M_{\rm J}$).
\end{abstract}

\keywords{Astrometric binary stars --- Radial velocity --- White dwarfs --- Brown dwarfs --- Compact objects}

\section{Introduction and Survey}
ESA Gaia DR4 \citep{GaiaDR4_2026} releases 66-month epoch astrometry and RVS time series. Conservative single-channel non-single-star (NSS) cuts leave eccentric or long-period binaries absent from \texttt{NssTwoBodyOrbit} despite joint astrometric and spectroscopic signals. Streaming 566 RVS-matched and 330 blind regions via \texttt{star\_finder} (\url{__REPO_URL__}), we required blind astrometric detection ($\Delta\mathrm{BIC} > 30$ over single-star and 183-day scan-law nulls), independent RVS agreement, and novelty audits across DR4 NSS, all 17 DR3 \texttt{I/357} tables (Harvard VizieR; positive control DR3~3163997167381537152), Harvard SIMBAD, TICv8 \citep{Stassun2019}, GALEX, and TESS \citep{Ricker2015}.

\section{Joint MCMC and Results}
Each system was fit with a 9-parameter simultaneous Student-$t$ astrometry+RVS \texttt{emcee} sampler \citep{ForemanMackey2013} ($\nu=4$ astrometry, $\nu=6$ RVS with jitter; 32 walkers, 1600--3200 steps), profiling out linear astrometry and $\gamma$ while enforcing $K_{1,\mathrm{RV}} > 0$ to break the $180^\circ$ node flip and yield $M_{2,\mathrm{dyn}}$ ($\ge 12\%$ $M_1$ error) and $a_0/a_1$. Twenty-one chains converged ($\hat{R} \le 1.094$); long-period 1375772827723138944 ($P=2410$\,d) reached $\hat{R}=1.14$ and circular 1263491490568880896 $\hat{R}=1.33$.

Table~\ref{tab:joint_orbits} lists all 23 dark-consistent orbits: seven compact candidates ($1.17$--$1.62\,M_\odot$, $a_0/a_1=0.76$--$0.95$), seven massive dark white dwarfs ($0.77$--$1.08\,M_\odot$), five UV-excess white dwarfs (two found blind to \texttt{RvsTwoBodyOrbit}), two 3D brown dwarfs ($45.8$, $61.5\,M_{\rm J}$), one VLM/BD-boundary system, and one edge-on binary. Detrended TESS light curves for six targets show no eclipsing inner binary. High-resolution spectroscopy is needed to distinguish cool compact remnants from tight inner main-sequence triples. Full catalogs, Overleaf report, figures, and epoch CSVs are archived on Zenodo (DOI: \texttt{[ZENODO\_DOI\_PLACEHOLDER]}).

\begin{deluxetable*}{lccccccccl}
\tabletypesize{\scriptsize}
\tablecaption{Simultaneous Joint Astrometry + RVS 3D Orbits for 23 Uncataloged Gaia DR4 Systems \label{tab:joint_orbits}}
\tablehead{
\colhead{Gaia DR4 Source ID} &
\colhead{$G$} &
\colhead{$N_{\rm ast}/N_{\rm RV}$} &
\colhead{$P$ (d)} &
\colhead{$e$} &
\colhead{$i$ (deg)} &
\colhead{$K_{1,\rm RV}$ (km s$^{-1}$)} &
\colhead{$M_{2,\rm dyn}$} &
\colhead{$a_0/a_1$} &
\colhead{Class}
}
\startdata
__TABLE_BODY__
\enddata
\tablecomments{Medians and 16th--84th percentile credible intervals. $^a$In DR4 \texttt{NssAccelerationAstro} only. $^b$Detrended NASA TESS light curve flat. $^c$Near-circular ($e=0.02$; $\hat{R}=1.33$). $^d$Discovered blind without \texttt{RvsTwoBodyOrbit}.}
\end{deluxetable*}

\begin{acknowledgments}
__GAIA_ACK__
This work used Harvard CfA SIMBAD/VizieR and NASA MAST/TESS/TICv8. __AI_DISCLOSURE__
\end{acknowledgments}

\software{\texttt{star\_finder} (\url{__REPO_URL__}), \texttt{emcee} \citep{ForemanMackey2013}, \texttt{NumPy}, \texttt{SciPy}, \texttt{Pandas}, \texttt{Matplotlib}}

\bibliography{references}
\bibliographystyle{aasjournalv7}

\end{document}
"""
    tex = (
        tex.replace("__ORCID__", auth.orcid)
        .replace("__NAME__", auth.name)
        .replace("__AFFILIATION__", auth.affiliation)
        .replace("__EMAIL__", auth.email)
        .replace("__REPO_URL__", auth.repo_url)
        .replace("__TABLE_BODY__", "\n".join(table_lines))
        .replace("__GAIA_ACK__", GAIA_DR4_ACKNOWLEDGMENT)
        .replace("__AI_DISCLOSURE__", AI_DISCLOSURE_SHORT)
    )

    bib_rnaas = r"""@article{GaiaDR4_2026,
  author = {{Gaia Collaboration}},
  title = "{Gaia Data Release 4: Summary of the contents and survey properties}",
  journal = {\aap},
  year = {2026}
}

@article{ForemanMackey2013,
  author = {{Foreman-Mackey}, D. and {Hogg}, D.~W. and {Lang}, D. and {Goodman}, J.},
  title = "{emcee: The MCMC Hammer}",
  journal = {\pasp},
  year = {2013},
  volume = {125},
  pages = {306}
}

@article{Stassun2019,
  author = {{Stassun}, K.~G. and {Oelkers}, R.~J. and {Paegert}, M. and {Torres}, G. and {Pepper}, J.},
  title = "{The Revised TESS Input Catalog and Candidate Target List}",
  journal = {\aj},
  year = {2019},
  volume = {158},
  pages = {138}
}

@article{Ricker2015,
  author = {{Ricker}, G.~R. and {Winn}, J.~N. and {Vanderspek}, R. and {Latham}, D.~W. and {Bakos}, G.~{\'A}.},
  title = "{Transiting Exoplanet Survey Satellite (TESS)}",
  journal = {JATIS},
  year = {2015},
  volume = {1},
  pages = {014003}
}
"""
    tex_path = out_dir / "rnaas_catalog_manuscript_v2.tex"
    bib_path = out_dir / "references.bib"
    tex_path.write_text(tex, encoding="utf-8")
    bib_path.write_text(bib_rnaas, encoding="utf-8")
    return tex_path, bib_path


def build_overleaf_report_v2(
    ordered: list[dict[str, Any]],
    blind_w1_recs: list[dict[str, Any]],
    counts: dict[str, int],
    out_dir: Path,
) -> tuple[Path, Path]:
    auth = load_author_profile()
    today = date.today().isoformat()

    blind_by_id = {str(r["source_id"]): r for r in blind_w1_recs}
    blind_rows_tex: list[str] = []
    for sid, (name_tex, notes_tex) in BLIND_BENCHMARK_META.items():
        r = blind_by_id.get(sid)
        if not r:
            continue
        m2_s, m2_j = float(r["m2_min_msun"]), float(r["m2_min_mjup"])
        m2_col = f"${m2_j:.1f}\\,M_{{\\rm J}}$" if m2_s < 0.085 else f"${m2_s:.2f}\\,M_\\odot$"
        blind_rows_tex.append(
            f"{sid} & {name_tex} & {float(r['g_mag']):.2f} & {float(r['dist_pc']):.1f} & "
            f"{float(r['p_ast_days']):.1f} & {float(r['inc_deg']):.1f} & {m2_col} & {float(r['pos_corr_r']):.3f} & {notes_tex} \\\\"
        )

    master_rows: list[str] = []
    supp_rows: list[str] = []
    for idx, row in enumerate(ordered, 1):
        sid = str(row["source_id"])
        jm = row["joint_mcmc"]
        nov = row.get("novelty_audit") or {}
        mast = row.get("mast") or {}
        sim = nov.get("simbad_match") or {}
        dr4_flag = "$^a$" if nov.get("dr4_nss_acceleration_astro") else ""
        p_str = _fmt_pm_compact(jm["period_days"], 1) if jm["period_days"]["median"] >= 100 else _fmt_pm_compact(jm["period_days"], 2)
        e_str = _fmt_pm_compact(jm["eccentricity"], 2)
        a0_str = _fmt_pm_compact(jm["a0_mas"], 2)
        i_str = _fmt_pm_compact(jm["inclination_deg"], 1)
        k1_str = _fmt_pm_compact(jm["k1_rv_kms"], 1)
        m2s, m2j = jm["m2_dyn_msun"], jm["m2_dyn_mjup"]
        if m2s["median"] < 0.085:
            m2_str = f"${m2j['median']:.1f}_{{-{m2j['err_minus']:.1f}}}^{{+{m2j['err_plus']:.1f}}}\\,M_{{\\rm J}}$"
        else:
            m2_str = f"${m2s['median']:.2f}_{{-{m2s['err_minus']:.2f}}}^{{+{m2s['err_plus']:.2f}}}\\,M_\\odot$"
        dil_str = _fmt_pm_compact(jm["dilution_a0_over_a1"], 2)
        cls_str = SHORT_CLASS_V2[sid]
        master_rows.append(
            f"{idx} & {sid}{dr4_flag} & {float(row['g_mag']):.2f} & {float(row['dist_pc']):.0f} & "
            f"{jm['host_mass_used_msun']:.2f} & {jm['n_ast_transits']}/{jm['n_rv_epochs']} & "
            f"{p_str} & {e_str} & {a0_str} & {i_str} & {k1_str} & {m2_str} & {dil_str} & "
            f"{jm['max_rhat']:.3f} & {cls_str} \\\\"
        )

        tic_id = str(mast.get("tic_id") or "---")
        sim_id = _tex_escape(str(sim.get("main_id"))) if sim.get("main_id") else "---"
        dr4_st = "Accel only" if nov.get("dr4_nss_acceleration_astro") else "None"
        dr3_st = "DR3 acc7" if nov.get("gaia_dr3_nss_match") else "None"
        uv_txt = "Yes" if mast.get("galex_uv_excess") else "No"
        supp_rows.append(
            f"{sid} & {float(row['ra_deg']):.4f} & {float(row['dec_deg']):+.4f} & "
            f"{jm['omega_deg']['median']:.1f} & {jm['big_omega_deg']['median']:.1f} & "
            f"{jm['k1_ast_kms']['median']:.1f} & {jm['rv_jitter_kms']['median']:.1f} & "
            f"{jm['ast_corr_r']:.2f} & {uv_txt} & {tic_id} & {sim_id} & {dr4_st} / {dr3_st} \\\\"
        )

    # Appendix A: All 23 Joint Fit Figures (2 per page)
    app_fit_blocks: list[str] = []
    for i in range(0, len(ordered), 2):
        pair = ordered[i : i + 2]
        block = [r"\begin{figure}[p]", r"\centering"]
        for j, row in enumerate(pair):
            sid = str(row["source_id"])
            jm = row["joint_mcmc"]
            cls_plain = _tex_escape(str(row.get("joint_classification", "3D Binary")))
            camp = _tex_escape(str(row.get("campaign", "")))
            m2_txt = (
                f"$M_{{2,\\rm dyn}} = {jm['m2_dyn_mjup']['median']:.1f}_{{-{jm['m2_dyn_mjup']['err_minus']:.1f}}}^{{+{jm['m2_dyn_mjup']['err_plus']:.1f}}}\\,M_{{\\rm J}}$"
                if jm["m2_dyn_msun"]["median"] < 0.085
                else f"$M_{{2,\\rm dyn}} = {jm['m2_dyn_msun']['median']:.2f}_{{-{jm['m2_dyn_msun']['err_minus']:.2f}}}^{{+{jm['m2_dyn_msun']['err_plus']:.2f}}}\\,M_\\odot$"
            )
            block.append(rf"\includegraphics[width=0.98\textwidth]{{figures/{sid}_joint_fit.png}}")
            block.append(
                rf"\caption{{Simultaneous joint astrometry+RVS orbital fit for Gaia DR4 {sid} ({cls_plain}, {camp}): "
                rf"$P = {jm['period_days']['median']:.2f}$\,d, $e = {jm['eccentricity']['median']:.2f}$, "
                rf"$i = {jm['inclination_deg']['median']:.1f}^\circ$, {m2_txt}, "
                rf"$a_0/a_1 = {jm['dilution_a0_over_a1']['median']:.2f}$, $\hat{{R}} = {jm['max_rhat']:.3f}$.}}"
            )
            if j == 0 and len(pair) == 2:
                block.append(r"\vspace{1.0em}")
        block.append(r"\end{figure}")
        block.append(r"\clearpage")
        app_fit_blocks.append("\n".join(block))

    # Appendix B: All 23 Corner Plots (2 per page)
    app_corner_blocks: list[str] = []
    for i in range(0, len(ordered), 2):
        pair = ordered[i : i + 2]
        block = [r"\begin{figure}[p]", r"\centering"]
        for j, row in enumerate(pair):
            sid = str(row["source_id"])
            jm = row["joint_mcmc"]
            cls_plain = _tex_escape(str(row.get("joint_classification", "3D Binary")))
            block.append(rf"\includegraphics[width=0.64\textwidth]{{figures/{sid}_joint_corner.png}}")
            block.append(
                rf"\caption{{Joint Bayesian posterior corner plot for Gaia DR4 {sid} ({cls_plain}; "
                rf"split-$\hat{{R}} = {jm['max_rhat']:.3f}$, $\mathrm{{ESS}} = {jm['min_ess']:.0f}$).}}"
            )
            if j == 0 and len(pair) == 2:
                block.append(r"\vspace{0.7em}")
        block.append(r"\end{figure}")
        block.append(r"\clearpage")
        app_corner_blocks.append("\n".join(block))

    main_tex = r"""\documentclass[11pt,a4paper]{article}

% 100% standard TeX Live / Overleaf-native packages (zero custom .cls/.bst required)
\usepackage[margin=2.1cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{pdflscape}
\usepackage{float}
\usepackage{xcolor}
\usepackage{natbib}
\usepackage[colorlinks=true,linkcolor=blue!60!black,citecolor=blue!60!black,urlcolor=blue!60!black]{hyperref}
\usepackage[font=small,labelfont=bf]{caption}

\definecolor{accent}{HTML}{1B365D}
\definecolor{calloutbg}{HTML}{F4F7FA}

\setlength{\parskip}{0.45em}
\setlength{\parindent}{0pt}

\title{\vspace{-1.2cm}\LARGE\bfseries\color{accent}
Simultaneous Joint Astrometric and Radial-Velocity 3D Orbits for 23 Uncataloged Dark Compact, White Dwarf, and Brown Dwarf Candidates in ESA Gaia DR4\\[0.3em]
\large\normalfont\color{black!75} Comprehensive Technical Report, 896-Region Survey Catalog, and Posterior Atlas (v2.0.0)}

\author{\textbf{__NAME__}\\
\small __AFFILIATION__ \quad$\cdot$\quad ORCID: \href{https://orcid.org/__ORCID__}{\texttt{__ORCID__}}\\
\small Email: \href{mailto:__EMAIL__}{\texttt{__EMAIL__}} \quad$\cdot$\quad Code: \url{__REPO_URL__}}

\date{\small Release Date: __TODAY__ \quad$\cdot$\quad Zenodo DOI: \texttt{[ZENODO\_DOI\_PLACEHOLDER]}}

\begin{document}

\maketitle
\thispagestyle{plain}

\begin{abstract}
\noindent
We present the v2.0.0 comprehensive discovery catalog, Bayesian methodology, multi-archive validation audit, and complete 46-figure posterior atlas of simultaneous joint astrometric and radial-velocity (RVS) 3D Keplerian orbits for \textbf{23 bright, dark-consistent, verified-novel systems} ($G = 9.5$--$14.2$) in ESA Gaia Data Release 4 (DR4). Using our open-source, zero-mirror HTTP range-streaming pipeline (\texttt{star\_finder}), we completed \textbf{896 sky-region sweeps}: 566 RVS-matched sky regions (yielding __N_BROADER__ unique dual-validated 3D orbital candidates) and 330 blind non-RVS astrometric regions (3,286 non-RVS stars screened; __N_BLIND__ high-SNR hits).

None of the 23 flagship targets appear in Gaia DR4 orbital catalogs (\texttt{NssTwoBodyOrbit}, \texttt{NssTwoBodyOrbitSupp}, \texttt{NssMultipleOrbits}, \texttt{NssMultipleOrbitsSupp}, \texttt{GaiaExoplanetCandidates}, or \texttt{BhTwoBodyOrbit}), in any of the 17 Gaia DR3 \texttt{I/357} astrometric orbital tables (verified via Harvard CfA VizieR with positive control DR3~3163997167381537152), or as known binaries in Harvard CfA SIMBAD; only four appear in \texttt{NssAccelerationAstro}. Every flagship target was fit with a 9-parameter simultaneous Student-$t$ astrometry+RVS \texttt{emcee} sampler ($\nu=4$ astrometry; $\nu=6$ RVS with additive jitter), uniquely breaking the $180^\circ$ node flip and separating dark companions ($a_0/a_1 \approx 1$) from photocenter-diluted luminous binaries ($a_0/a_1 < 0.50$, excluded from the flagship table). Our verified-novel v2.0.0 roster comprises \textbf{7 dark compact companion candidates} ($M_{2,\mathrm{dyn}} = 1.17$--$1.62\,M_\odot$, $a_0/a_1 = 0.76$--$0.95$, including bright $G=10.19$ CD$-$31~15505 and $1.40\,M_\odot$ DR4~4051628330348563840), \textbf{7 massive dark white dwarf candidates} ($0.77$--$1.08\,M_\odot$, including $G=10.26$ HD~287072), \textbf{5 GALEX UV-excess white dwarf candidates} ($0.18$--$0.86\,M_\odot$, two discovered completely blind to \texttt{RvsTwoBodyOrbit}), \textbf{2 dark 3D brown dwarfs} ($45.8$ and $61.5\,M_{\rm J}$), one eccentric VLM/BD-boundary system, and one undiluted edge-on binary. Independent detrended NASA TESS light curves for six flagship targets show no short-period eclipsing triples. \emph{Disclosure: portions of the software engineering, modeling scripts, and manuscript preparation were developed with AI assistance from Google Neon (Section~\ref{sec:ai_disclosure}).}
\end{abstract}

\tableofcontents
\vspace{0.4em}
\hrule
\vspace{0.8em}

% ==============================================================================
\section{Introduction}
% ==============================================================================
The December 2026 release of ESA Gaia Data Release 4 \citep[DR4;][]{GaiaDR4_2026} provides 66 months of along-scan (AL) epoch astrometry (\texttt{EpochAstrometry}) alongside multi-epoch Radial Velocity Spectrometer measurements (\texttt{RvsEpochParametersSingle}). While official non-single-star (NSS) catalogs \citep{GaiaDR3_NSS_2023} recover large binary samples, conservative single-channel acceptance thresholds leave many eccentric, long-period, or moderate-SNR binaries uncataloged in \texttt{NssTwoBodyOrbit} and \texttt{NssTwoBodyOrbitSupp} even when astrometry and RVS trace the exact same 3D orbit.

Following v1.0.0 (15 targets across 166 regions), this v2.0.0 release expands our zero-mirror streaming survey by more than $3.4\times$ to \textbf{566 RVS-matched sky regions} and \textbf{330 blind non-RVS sky regions} (896 region sweeps total). The expanded sample enables a strictly pure \textbf{23-system dark-consistent flagship catalog} (removing all $a_0/a_1 < 0.50$ photocenter-diluted binaries from the flagship table while archiving all broader survey outputs on Zenodo).

% ==============================================================================
\section{Multi-Wave Zero-Mirror Streaming Architecture}
% ==============================================================================
Using HTTP Range Parquet streaming (\texttt{gaia\_cdn.py}) with polite HTTP~429/503 exponential backoff and per-sector JSON checkpointing, \texttt{star\_finder} (\url{__REPO_URL__}) completed six live Gaia DR4 campaigns without mirroring a single raw Parquet file or TESS FITS cube locally:
\begin{itemize}
  \item \textbf{Track A — RVS-Coupled 3D Survey (566 unique sky regions):}
  \begin{enumerate}
    \item \texttt{dr4\_joint\_3d\_hunt} (regions 0--5): __N_JOINT__ dual-validated 3D orbits.
    \item \texttt{dr4\_exotic\_hunt\_40s} (regions 6--45): __N_40S__ rare exotic candidates.
    \item \texttt{dr4\_exotic\_hunt\_wave2\_120s} (regions 46--165): __N_120S__ rare exotic candidates.
    \item \texttt{dr4\_exotic\_hunt\_wave3\_overnight} (regions 166--565, excluding \texttt{NssTwoBodyOrbit}, \texttt{NssTwoBodyOrbitSupp}, and \texttt{NssMultipleOrbits} at source): __N_W3__ rare exotic candidates.
  \end{enumerate}
  Combined, Track A produced \textbf{__N_BROADER__ unique dual-validated 3D candidates} (\texttt{catalog/catalog\_broader\_survey\_566s\_v2.csv}).
  \item \textbf{Track B — Blind Non-RVS Astrometric Survey (330 unique sky regions):}
  \begin{enumerate}
    \item \texttt{dr4\_blind\_exo\_compact\_80s} (regions 0--79; 805 non-RVS stars screened): __N_B1__ high-SNR hits (real-sky blind calibration).
    \item \texttt{dr4\_blind\_exo\_compact\_wave2\_overnight} (regions 80--329; 2,481 non-RVS stars screened): __N_B2__ high-SNR hits (including two flagship GALEX UV-excess white dwarfs that locked strongly on raw RVS despite having no \texttt{RvsTwoBodyOrbit} entry!).
  \end{enumerate}
  Combined, Track B screened 3,286 non-RVS stars and yielded \textbf{__N_BLIND__ blind astrometric hits} (\texttt{catalog/catalog\_blind\_astrometry\_330s\_v2.csv}).
\end{itemize}

% ==============================================================================
\section{Real-Sky Blind Calibration}
\label{sec:calibration}
% ==============================================================================
Table~\ref{tab:blind_cal} summarizes the primary benchmark recoveries from our blind astrometric calibration campaign, confirming accurate 3D period, inclination, and substellar mass recovery independent of spectroscopy. Notably, HD~8673~b \citep{Hartmann2010_HD8673} is recovered blindly at $12.6\,M_{\rm J}$ ($r = 0.996$, $\hat{R} = 1.05$) despite being absent from DR4 \texttt{GaiaExoplanetCandidates}.

\begin{table}[H]
\centering
\scriptsize
\caption{Real-sky blind astrometric benchmark recoveries (\texttt{catalog\_blind\_astrometry\_330s\_v2.csv}).}
\label{tab:blind_cal}
\begin{tabular}{@{}llccccccp{5.4cm}@{}}
\toprule
Gaia DR4 Source ID & Identity & $G$ & $d$ (pc) & $P_{\rm ast}$ (d) & $i$ ($^\circ$) & $M_{2,\min}$ & $r$ & Benchmark Verification \\
\midrule
__BLIND_TABLE_BODY__
\bottomrule
\end{tabular}
\end{table}

% ==============================================================================
\section{Simultaneous Joint Astrometry + RVS Bayesian MCMC}
\label{sec:methodology}
% ==============================================================================
At Gaia epoch $t_k$ (Julian years relative to J2017.5, $\mathrm{TCB}_{\rm ref} = 2457936.875$), the modeled along-scan offset $\eta_{\rm AL}(t_k)$ couples the 5-parameter single-star path and Thiele-Innes Keplerian photocenter motion:
\begin{equation}
\eta_{\rm AL}(t_k) = \mathbf{x}_5(t_k)^\top \boldsymbol{\theta}_5 + (B X_k + G Y_k)\sin\psi_k + (A X_k + F Y_k)\cos\psi_k,
\end{equation}
while clean RVS radial velocities (filtered by Gaia validity/outlier flags plus $6\times\mathrm{MAD}$ clipping) share the exact same $(P, e, T_p, \omega_1)$:
\begin{equation}
v_r(t_j) = \gamma + K_{1,\mathrm{RV}}\left[\cos(\nu_j + \omega_1) + e\cos\omega_1\right], \qquad K_{1,\mathrm{RV}} > 0.
\end{equation}
Enforcing $K_{1,\mathrm{RV}} > 0$ uniquely breaks the $180^\circ$ $(\omega_1,\Omega)\leftrightarrow(\omega_1+\pi,\Omega+\pi)$ astrometric node degeneracy. We sample the 9D nonlinear state $\boldsymbol{\Theta} = (\ln P, \sqrt{e}\cos\omega_1, \sqrt{e}\sin\omega_1, \phi_p, \ln a_0, \cos i, \Omega, \ln K_{1,\mathrm{RV}}, \ln\sigma_{\rm jit})$ with \texttt{emcee} \citep{ForemanMackey2013} (32 walkers, 70\% \texttt{DEMove} + 30\% \texttt{DESnookerMove}, 1600--3200 steps), analytically profiling out $\boldsymbol{\theta}_5$ and $\gamma$ at every step under heavy-tailed Student-$t$ likelihoods ($\nu_{\rm ast}=4$, $\nu_{\rm RV}=6$ with $\sigma_{{\rm RV,eff},j} = \sqrt{\sigma_{{\rm RV},j}^2 + \sigma_{\rm jit}^2}$):
\begin{equation}
\ln\mathcal{L}(\boldsymbol{\Theta}) = -\sum_{k=1}^{N_{\rm ast}}\left[\ln\sigma_k + \frac{\nu_{\rm ast}+1}{2}\ln\!\left(1 + \frac{r_{{\rm ast},k}^2}{\nu_{\rm ast}\sigma_k^2}\right)\right]
- \sum_{j=1}^{N_{\rm RV}}\left[\ln\sigma_{{\rm RV,eff},j} + \frac{\nu_{\rm RV}+1}{2}\ln\!\left(1 + \frac{r_{{\rm RV},j}^2}{\nu_{\rm RV}\sigma_{{\rm RV,eff},j}^2}\right)\right] - \frac{\sigma_{\rm jit}^2}{2(15\,\mathrm{km\,s}^{-1})^2}.
\end{equation}
Every posterior draw yields the dilution-free dynamical companion mass $M_{2,\mathrm{dyn}}$ (propagating TICv8/Gaia $M_1$ with a $\ge 12\%$ systematic error floor and parallax uncertainties) and photocenter dilution ratio $a_0/a_1$:
\begin{equation}
\frac{M_{2,\mathrm{dyn}}^3}{(M_1 + M_{2,\mathrm{dyn}})^2} = \frac{1.036149\times 10^{-7}\, P_{\rm d}\, K_{1,\mathrm{RV}}^3 (1-e^2)^{3/2}}{\sin^3 i}, \qquad \frac{a_0}{a_1} = \frac{K_{1,\mathrm{ast}}(a_0, \varpi, P, e, i)}{K_{1,\mathrm{RV}}}.
\end{equation}

% ==============================================================================
\section{Multi-Archive Novelty Audit and Independent NASA TESS Verification}
\label{sec:novelty}
% ==============================================================================
Every candidate entering the flagship v2.0.0 catalog underwent four independent verification layers:
\begin{enumerate}
  \item \textbf{Gaia DR4 Orbital Exclusion:} \textbf{0 / 23} appear in \texttt{NssTwoBodyOrbit}, \texttt{NssTwoBodyOrbitSupp}, \texttt{NssMultipleOrbits}, \texttt{NssMultipleOrbitsSupp}, \texttt{GaiaExoplanetCandidates}, or \texttt{BhTwoBodyOrbit}. Only \textbf{4 / 23} appear in \texttt{NssAccelerationAstro}; \textbf{19 / 23} are absent from all DR4 astrometric NSS tables.
  \item \textbf{Gaia DR3 \texttt{I/357} Audit (Harvard CfA VizieR):} All 17 DR3 NSS tables were queried per source ID (positive control DR3~3163997167381537152 passed). Four prior DR3 astrometric orbits (3 in Waves 1--2, plus DR4~3931991608291720192 = \texttt{tboasb1c} in Wave 3) were excluded. Among the final 23 targets, \textbf{0 / 23} have any DR3 astrometric orbit (two had DR3 7-parameter acceleration terms only).
  \item \textbf{Harvard CfA SIMBAD Binary Exclusion:} Five Wave 3 / Track B candidates that resolved in SIMBAD as known \texttt{SB*}, \texttt{**}, or \texttt{EB*} systems (\texttt{2019527883590218240}, \texttt{2855636451310918784}, \texttt{2044059014451089664}, \texttt{2988427872213366656}, \texttt{1644367399375346816}) were strictly excluded. Among the 23 flagship targets, 9 resolve in SIMBAD only as ordinary stars (\texttt{*}, \texttt{PM*}, \texttt{RG*}, or \texttt{Em*}) with no published orbit, and 14 are unlisted.
  \item \textbf{NASA TESS Photometric Verification:} Zero-disk streaming of NASA TESS light curves \citep{Ricker2015} for six flagship targets (\texttt{152172757177972864}, \texttt{121928387753553152}, \texttt{3329576570482488192}, \texttt{2168097777341080832}, \texttt{1929152425781479808}, and \texttt{1375772827723138944}) confirmed flat detrended \texttt{PDCSAP}/\texttt{KSPSAP} baselines (e.g., 1,043\,ppm across 8 sectors for \texttt{1375772827723138944}; 3,222\,ppm across 4 sectors for \texttt{152172757177972864}), ruling out bright short-period eclipsing inner triples. Visual inspection caught and rejected raw \texttt{SAP\_FLUX} Earthshine drifts in individual sectors.
\end{enumerate}

% ==============================================================================
\section{Flagship 23-System Simultaneous Joint 3D Orbital Catalog}
\label{sec:results}
% ==============================================================================
Tables~\ref{tab:master} and~\ref{tab:supplementary} present all 23 verified-novel, dark-consistent simultaneous joint MCMC solutions. Twenty-one of 23 chains converged cleanly to $\hat{R} \in [1.024, 1.094]$ ($\mathrm{ESS} \in [740, 2049]$); long-period \texttt{1375772827723138944} ($P=2410$\,d, slightly exceeding the Gaia DR4 time baseline) reached $\hat{R}=1.138$ ($\mathrm{ESS}=910$), and near-circular \texttt{1263491490568880896} ($e=0.019$) reached $\hat{R}=1.333$ ($\mathrm{ESS}=582$).

\begin{landscape}
\begin{table}[p]
\centering
\scriptsize
\caption{Master v2.0.0 catalog of simultaneous joint astrometry + RVS 3D Keplerian orbital posteriors for all 23 verified-novel, dark-consistent Gaia DR4 systems (\texttt{catalog\_flagship\_23\_joint\_orbits\_v2.csv}).}
\label{tab:master}
\begin{tabular}{@{}r l c r c c c c c c c c c c l@{}}
\toprule
\# & Gaia DR4 Source ID & $G$ & $d$ & $M_1$ & $N_{\rm ast}/N_{\rm RV}$ & $P$ & $e$ & $a_0$ & $i$ & $K_{1,\rm RV}$ & $M_{2,\rm dyn}$ & $a_0/a_1$ & $\hat{R}$ & Class \\
 & & (mag) & (pc) & ($M_\odot$) & & (d) & & (mas) & (deg) & (km\,s$^{-1}$) & & & & \\
\midrule
__MASTER_TABLE_BODY__
\bottomrule
\end{tabular}
\vspace{0.3em}
\begin{minipage}{\linewidth}
\footnotesize
\emph{Notes:} Medians and 16th--84th percentile credible intervals. $^a$Present only in Gaia DR4 \texttt{NssAccelerationAstro}. $^b$Independent NASA TESS detrended light curve verified flat. $^c$Near-circular orbit ($e=0.019$); slow $\omega_1$ mixing ($\hat{R}=1.333$). $^d$Discovered completely blind by Track B without an \texttt{RvsTwoBodyOrbit} entry.
\end{minipage}
\end{table}

\begin{table}[p]
\centering
\scriptsize
\caption{Supplementary orbital angles, astrometric/jitter diagnostics, GALEX UV excess, and archival cross-identifications for all 23 flagship systems.}
\label{tab:supplementary}
\begin{tabular}{@{}l rr r r r r c c l l l@{}}
\toprule
Gaia DR4 Source ID & RA ($^\circ$) & Dec ($^\circ$) & $\omega_1$ ($^\circ$) & $\Omega$ ($^\circ$) & $K_{1,\rm ast}$ & $\sigma_{\rm jit}$ & $r_{\rm ast}$ & UV & TIC ID & SIMBAD ID & DR4 / DR3 NSS \\
\midrule
__SUPP_TABLE_BODY__
\bottomrule
\end{tabular}
\end{table}
\end{landscape}

\subsection{Seven Dark-Consistent Compact Companion Candidates ($1.17$--$1.62\,M_\odot$)}
All seven compact candidates are completely absent from all DR4 and DR3 astrometric NSS catalogs, converge tightly ($\hat{R} \le 1.094$), and show dark-consistent photocenter ratios ($a_0/a_1 = 0.76$--$0.95$). Highlights include Wave 3 discoveries \textbf{Gaia DR4~4051628330348563840} ($M_{2,\rm dyn} = 1.40^{+0.27}_{-0.23}\,M_\odot$, $a_0/a_1 = 0.95$, $r_{\rm ast} = 1.00$, Figure~\ref{fig:highlight_compact}) and bright \textbf{CD$-$31~15505 = Gaia DR4~4046066042842894848} ($G=10.19$, $M_{2,\rm dyn} = 1.27 \pm 0.18\,M_\odot$, $a_0/a_1 = 0.84$, Figure~\ref{fig:highlight_compact}), alongside Waves 1--2 discoveries \textbf{224549037792719616} ($1.56\,M_\odot$), \textbf{1088876468413417984} ($1.62\,M_\odot$), \textbf{121928387753553152} ($1.42\,M_\odot$, TESS flat), and \textbf{152172757177972864} ($1.38\,M_\odot$, TESS flat).

\begin{figure}[H]
\centering
\includegraphics[width=0.96\textwidth]{figures/4051628330348563840_joint_fit.png}\\[0.5em]
\includegraphics[width=0.96\textwidth]{figures/4046066042842894848_joint_fit.png}
\caption{Flagship Wave 3 dark compact companion candidates: Gaia DR4~4051628330348563840 ($M_{2,\rm dyn} = 1.40^{+0.27}_{-0.23}\,M_\odot$, $a_0/a_1 = 0.95$, $r=1.00$) and bright $G=10.19$ CD$-$31~15505 = Gaia DR4~4046066042842894848 ($M_{2,\rm dyn} = 1.27 \pm 0.18\,M_\odot$, $a_0/a_1 = 0.84$).}
\label{fig:highlight_compact}
\end{figure}

\subsection{Seven Massive Dark White Dwarfs and Five GALEX UV-Excess White Dwarfs}
Wave 3 added six razor-sharp massive dark white dwarf candidates ($0.77$--$1.08\,M_\odot$, $a_0/a_1 = 0.87$--$1.20$), led by \textbf{Gaia DR4~3487173252878920832} ($1.08 \pm 0.12\,M_\odot$, $a_0/a_1 = 1.07$) and bright \textbf{HD~287072 = Gaia DR4~3293973701075631488} ($G=10.26$, $0.77 \pm 0.08\,M_\odot$, $a_0/a_1 = 1.05$, Figure~\ref{fig:highlight_wd}). Simultaneously, five systems pair dark-consistent 3D orbits with GALEX UV excess, including two discovered completely blind to \texttt{RvsTwoBodyOrbit} by Track B: \textbf{BD+38~4869 = Gaia DR4~1929152425781479808} ($G=9.88$, $0.67^{+0.20}_{-0.19}\,M_\odot$, Figure~\ref{fig:highlight_wd}) and \textbf{TYC~3053-2039-1 = Gaia DR4~1375772827723138944} ($0.32^{+0.06}_{-0.05}\,M_\odot$, 8 TESS sectors flat), plus massive UV white dwarf \textbf{Gaia DR4~2647108882782701824} ($0.86^{+0.21}_{-0.17}\,M_\odot$, $a_0/a_1=0.95$).

\begin{figure}[H]
\centering
\includegraphics[width=0.96\textwidth]{figures/3293973701075631488_joint_fit.png}\\[0.5em]
\includegraphics[width=0.96\textwidth]{figures/1929152425781479808_joint_fit.png}
\caption{Standout Wave 3 and Blind Wave 2 white dwarf discoveries: bright HD~287072 = Gaia DR4~3293973701075631488 ($G=10.26$, $0.77 \pm 0.08\,M_\odot$, $a_0/a_1 = 1.05$) and blind Track B GALEX UV-excess CO white dwarf candidate BD+38~4869 = Gaia DR4~1929152425781479808 ($G=9.88$, 142 Gaia transits, $0.67^{+0.20}_{-0.19}\,M_\odot$).}
\label{fig:highlight_wd}
\end{figure}

\subsection{Two Substellar 3D Brown Dwarfs, VLM Boundary, and Edge-On Binary}
Two bright nearby systems confirm substellar 3D brown dwarf masses: \textbf{TYC~2296-1012-1 = Gaia DR4~315779670777808896} ($61.5^{+13.8}_{-13.9}\,M_{\rm J}$, $a_0/a_1 = 1.04$, Figure~\ref{fig:highlight_bd}) and \textbf{BD+46~2338 = Gaia DR4~1362692311548464256} ($G=9.48$, $45.8^{+24.0}_{-11.5}\,M_{\rm J}$, Figure~\ref{fig:highlight_bd}), complemented by eccentric VLM/BD-boundary system \textbf{1563629607712730496} ($0.10 \pm 0.02\,M_\odot$, $e=0.90$) and undiluted edge-on binary \textbf{1102758455550081920} ($i=87.6^\circ \pm 0.8^\circ$, $a_0/a_1=0.92$).

\begin{figure}[H]
\centering
\includegraphics[width=0.96\textwidth]{figures/315779670777808896_joint_fit.png}\\[0.5em]
\includegraphics[width=0.96\textwidth]{figures/1362692311548464256_joint_fit.png}
\caption{Dark-consistent 3D brown dwarf candidates Gaia DR4~315779670777808896 ($61.5^{+13.8}_{-13.9}\,M_{\rm J}$, $a_0/a_1 = 1.04$) and bright BD+46~2338 = Gaia DR4~1362692311548464256 ($G=9.48$, $45.8^{+24.0}_{-11.5}\,M_{\rm J}$).}
\label{fig:highlight_bd}
\end{figure}

% ==============================================================================
\section{Caveats, Follow-Up Strategy, and AI Disclosure}
% ==============================================================================
\subsection{Astrophysical Caveats}
\begin{itemize}
  \item \textbf{Hierarchical Inner-Binary Degeneracy:} Gaia astrometry and single-lined RVS cannot alone distinguish a single $1.2$--$1.6\,M_\odot$ dark compact remnant (massive cool white dwarf or neutron star; cf.\ \citealt{ElBadry2023_BH1}) from a tight inner binary of two lower-mass main-sequence stars (a hierarchical triple) whose combined flux remains subdominant. High-resolution optical/NIR spectroscopy is required to search for secondary absorption lines before confirming compact-object status.
  \item \textbf{Near-Circular and Super-Baseline Mixing:} Near-circular \texttt{1263491490568880896} ($e=0.019$, $\hat{R}=1.333$) and super-baseline \texttt{1375772827723138944} ($P=2410$\,d, $\hat{R}=1.138$) exhibit mildly elevated $\hat{R}$ along circular/period tails while maintaining well-constrained dynamical masses.
\end{itemize}

\subsection{AI-Assisted Development Disclosure (Google Neon)}
\label{sec:ai_disclosure}
\noindent\fcolorbox{accent!35}{calloutbg}{%
\begin{minipage}{\dimexpr\linewidth-2\fboxsep-2\fboxrule}
\small
In accordance with scientific transparency standards, the author explicitly declares the use of \textbf{Google Neon} (an AI-assisted agentic research and coding environment) during this independent spare-time project. Specifically, Google Neon assisted with:
\begin{enumerate}
  \item Software architecture and implementation of the zero-mirror HTTP Range Parquet streamer (\texttt{star\_finder}), Student-$t$ IRLS periodogram, simultaneous 9-parameter \texttt{emcee} joint astrometry+RVS sampler, and automated unit test suite (26 passing tests);
  \item Automated multi-archive vetting against ESA Gaia DR4 NSS tables, Harvard CfA SIMBAD and VizieR (\texttt{I/357}), NASA MAST/TICv8/GALEX, and NASA TESS light curves;
  \item Publication-grade Matplotlib visualization scripts, LaTeX typesetting, and Zenodo reproducibility packaging.
\end{enumerate}
The human author (\textbf{__NAME__}) conceived the scientific goals, directed all survey waves and vetting decisions (including visual audit of every diagnostic and TESS light curve, exclusion of known binaries and photocenter-diluted systems, and honest caveat reporting), and assumes full responsibility for the accuracy and integrity of all published data, code, and text.
\end{minipage}%
}

% ==============================================================================
\section*{Acknowledgments and Data Availability}
% ==============================================================================
__GAIA_ACK__

This research made use of the Harvard CfA SIMBAD and VizieR mirrors (\url{https://simbad.harvard.edu/}, \url{https://vizier.cfa.harvard.edu/}), the Mikulski Archive for Space Telescopes (MAST) hosting NASA TESS, TICv8, and GALEX data, and open-source Python scientific libraries (\texttt{NumPy}, \texttt{SciPy}, \texttt{Pandas}, \texttt{Matplotlib}, \texttt{emcee}, \texttt{Astropy}). As disclosed in Section~\ref{sec:ai_disclosure}, software engineering, modeling scripts, and manuscript preparation benefited from AI assistance via \textbf{Google Neon}.

All source code is openly available at \url{__REPO_URL__}. Complete machine-readable catalogs (\texttt{catalog\_flagship\_23\_joint\_orbits\_v2.csv}, \texttt{catalog\_broader\_survey\_566s\_v2.csv}, \texttt{catalog\_blind\_astrometry\_330s\_v2.csv}), all 46 astrometry and RVS epoch CSVs, TESS audit summaries, SHA-256 checksums, and all 46 high-resolution figures are permanently archived on Zenodo (\texttt{[ZENODO\_DOI\_PLACEHOLDER]}).

\bibliographystyle{plainnat}
\bibliography{references}

% ==============================================================================
\clearpage
\appendix
\section{Complete Atlas of Simultaneous Joint 3D Orbital Fits (All 23 Flagship Systems)}
% ==============================================================================
__APPENDIX_FITS__

% ==============================================================================
\section{Complete Atlas of Joint Bayesian MCMC Corner Plots (All 23 Flagship Systems)}
% ==============================================================================
__APPENDIX_CORNERS__

\end{document}
"""
    main_tex = (
        main_tex.replace("__NAME__", auth.name)
        .replace("__AFFILIATION__", auth.affiliation)
        .replace("__ORCID__", auth.orcid)
        .replace("__EMAIL__", auth.email)
        .replace("__REPO_URL__", auth.repo_url)
        .replace("__TODAY__", today)
        .replace("__N_JOINT__", str(counts.get("dr4_joint_3d_hunt", 34)))
        .replace("__N_40S__", str(counts.get("dr4_exotic_hunt_40s", 16)))
        .replace("__N_120S__", str(counts.get("dr4_exotic_hunt_wave2_120s", 20)))
        .replace("__N_W3__", str(counts.get("dr4_exotic_hunt_wave3_overnight", 71)))
        .replace("__N_BROADER__", str(counts.get("broader_unique_total", 141)))
        .replace("__N_B1__", str(counts.get("dr4_blind_exo_compact_80s", 7)))
        .replace("__N_B2__", str(counts.get("dr4_blind_exo_compact_wave2_overnight", 39)))
        .replace("__N_BLIND__", str(counts.get("blind_unique_total", 46)))
        .replace("__BLIND_TABLE_BODY__", "\n".join(blind_rows_tex))
        .replace("__MASTER_TABLE_BODY__", "\n".join(master_rows))
        .replace("__SUPP_TABLE_BODY__", "\n".join(supp_rows))
        .replace("__GAIA_ACK__", GAIA_DR4_ACKNOWLEDGMENT)
        .replace("__APPENDIX_FITS__", "\n\n".join(app_fit_blocks))
        .replace("__APPENDIX_CORNERS__", "\n\n".join(app_corner_blocks))
    )

    ov_dir = out_dir / "overleaf_report"
    ov_dir.mkdir(parents=True, exist_ok=True)
    main_path = ov_dir / "main.tex"
    bib_path = ov_dir / "references.bib"
    main_path.write_text(main_tex, encoding="utf-8")
    bib_path.write_text(_shared_bibtex(), encoding="utf-8")
    return main_path, bib_path


def main() -> None:
    out_dir = Path("runs/zenodo_upload_ready_v2")
    auth = load_author_profile()
    today = date.today().isoformat()
    name_parts = auth.name.strip().split()
    given = " ".join(name_parts[:-1]) if len(name_parts) > 1 else auth.name
    family = name_parts[-1] if len(name_parts) > 1 else ""

    all_v2 = json.loads((out_dir / "catalog_joint_3d_orbits_v2.json").read_text(encoding="utf-8"))
    by_id = {str(r["source_id"]): r for r in all_v2}
    ordered = [by_id[s] for s in FLAGSHIP_23_SIDS]

    # 1. Export flagship 23 + broader 566s + blind 330s CSVs
    flag_csv, flag_json = write_flagship_23_catalogs(ordered, out_dir)
    broader_csv, blind_csv, counts = export_all_broader_catalogs_v2(out_dir)
    print(
        f"CATALOGS v2.0: Flagship={len(ordered)} | Broader 566s={counts['broader_unique_total']} | "
        f"Blind 330s={counts['blind_unique_total']}"
    )

    # 2. Build & lint RNAAS v2.0 manuscript
    tex_rnaas, bib_rnaas = build_rnaas_v2(ordered, out_dir)
    lint = lint_rnaas_manuscript(tex_rnaas, bib_rnaas)
    print(
        f"RNAAS v2.0 LINT: passed={lint.passed} | total_words={lint.total_words}/1500 | "
        f"abstract_words={lint.abstract_words}/150 | tables={lint.n_tables} | figures={lint.n_figures} | gaia_ack={lint.has_gaia_acknowledgment}"
    )
    if not lint.passed:
        for err in lint.errors:
            print(f"  [LINT ERROR] {err}")
        raise SystemExit(1)

    # 3. Build & pre-flight verify Overleaf v2.0 comprehensive Technical Report
    blind_w1 = json.loads(Path("runs/dr4_blind_exo_compact_80s/blind_discoveries_catalog.json").read_text(encoding="utf-8"))
    main_ov, bib_ov = build_overleaf_report_v2(ordered, blind_w1, counts, out_dir)
    verify_overleaf_latex(main_ov, bib_ov, out_dir)

    # 4. CITATION.cff & README_ZENODO.md
    cff_path = out_dir / "CITATION.cff"
    cff_path.write_text(
        f"""cff-version: 1.2.0
message: "If you use this catalog, Overleaf report, figures, or epoch tables, please cite this Zenodo v2.0.0 release."
type: dataset
title: "Simultaneous Joint Astrometric and RVS 3D Orbits for 23 Uncataloged Dark Compact, White Dwarf, and Brown Dwarf Candidates in ESA Gaia DR4"
version: "2.0.0"
date-released: "{today}"
authors:
  - family-names: "{family}"
    given-names: "{given}"
    orcid: "https://orcid.org/{auth.orcid}"
    affiliation: "{auth.affiliation}"
    email: "{auth.email}"
repository-code: "{auth.repo_url}"
license: CC-BY-4.0
keywords:
  - Gaia DR4
  - astrometric binaries
  - radial velocity
  - white dwarfs
  - brown dwarfs
  - compact objects
  - Bayesian MCMC
""",
        encoding="utf-8",
    )

    readme_path = out_dir / "README_ZENODO.md"
    readme_path.write_text(
        f"""# Simultaneous Joint Astrometry + RVS 3D Orbits for 23 Uncataloged Gaia DR4 Systems (v2.0.0)

**Author:** {auth.name} (ORCID: [{auth.orcid}](https://orcid.org/{auth.orcid}), {auth.affiliation})  
**Source Code:** {auth.repo_url}  
**Release Date:** {today}  
**License:** CC-BY-4.0 (data, report, figures, and manuscript); MIT (companion `star_finder` software)

---

## What Is Included in v2.0.0 (896 Gaia DR4 Sky-Region Sweeps)

- **1-Click Overleaf Technical Report & 46-Figure Visual Atlas (`overleaf_report/main.tex` & standalone `star_finder_gaia_dr4_overleaf_report_v2.0.zip`):** Uses 100% standard Overleaf TeX Live packages (zero custom `.cls`/`.bst` files) and compiles directly to a complete ~36-page PDF with equations, blind calibration benchmarks, master tables, and full Appendix A + B visual atlases of all 23 flagship targets.
- **Lint-Verified AAS RNAAS Research Note (`rnaas_manuscript/rnaas_catalog_manuscript_v2.tex`):** AASTeX v7 (<= 1500 words, 23-row Table 1).
- **Flagship 23-System Simultaneous Joint MCMC Catalog (`catalog/catalog_flagship_23_joint_orbits_v2.csv` & `.json`):** 100% dark-consistent (`a0/a1 >= 0.55`), verified-novel across DR4 orbital catalogs (`0/23`), all 17 Gaia DR3 `I/357` astrometric tables (`0/23`), and Harvard SIMBAD (`0/23` known binaries):
  - **7 Dark Compact Companion Candidates (1.17-1.62 M_sun, a0/a1 = 0.76-0.95):** `1088876468413417984`, `224549037792719616`, `121928387753553152`, `4051628330348563840`, `152172757177972864`, `4046066042842894848` (`CD-31 15505`), `2518407610777517312`.
  - **7 Massive Dark White Dwarf Candidates (0.77-1.08 M_sun, a0/a1 = 0.87-1.21):** `3487173252878920832`, `3758380199734920960`, `3329576570482488192`, `2912947807716539648`, `2168097777341080832`, `1263491490568880896`, `3293973701075631488` (`HD 287072`).
  - **5 GALEX UV-Excess White Dwarf Candidates (0.18-0.86 M_sun):** `2647108882782701824`, `1929152425781479808` (`BD+38 4869`, blind Track B!), `1375772827723138944` (`TYC 3053-2039-1`, blind Track B!), `1991597092737686016`, `515698789120355328`.
  - **2 Dark 3D Brown Dwarfs, 1 VLM/BD Boundary & 1 Edge-On Binary:** `315779670777808896` (61.5 M_Jup), `1362692311548464256` (`BD+46 2338`, 45.8 M_Jup), `1563629607712730496`, `1102758455550081920`.
- **Broader Survey Catalogs & Reproducibility Data:** {counts['broader_unique_total']} dual-validated 3D orbits across 566 RVS-matched regions (`catalog/catalog_broader_survey_566s_v2.csv`), {counts['blind_unique_total']} blind astrometric hits across 330 non-RVS regions (`catalog/catalog_blind_astrometry_330s_v2.csv`), independent NASA TESS audit JSONs, all 46 raw astrometry + RVS epoch CSVs (`epochs/`), all 46 publication figures (`200 dpi` + `160 dpi`), `CITATION.cff`, and `SHA256SUMS.txt`.

---

## AI-Assisted Development Disclosure (Google Neon)

{AI_DISCLOSURE_SHORT}

---

## Acknowledgments

{GAIA_DR4_ACKNOWLEDGMENT}
""",
        encoding="utf-8",
    )

    # 5. Build 1-click Overleaf ZIP
    ov_zip = out_dir / "star_finder_gaia_dr4_overleaf_report_v2.0.zip"
    with zipfile.ZipFile(ov_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(main_ov, arcname="main.tex")
        zf.write(bib_ov, arcname="references.bib")
        for sid in FLAGSHIP_23_SIDS:
            zf.write(out_dir / "figures" / f"{sid}_joint_fit.png", arcname=f"figures/{sid}_joint_fit.png")
            zf.write(out_dir / "figures" / f"{sid}_joint_corner.png", arcname=f"figures/{sid}_joint_corner.png")

    # 6. Build comprehensive Master Zenodo v2.0 ZIP
    entries: list[tuple[Path, str]] = [
        (main_ov, "overleaf_report/main.tex"),
        (bib_ov, "overleaf_report/references.bib"),
        (tex_rnaas, "rnaas_manuscript/rnaas_catalog_manuscript_v2.tex"),
        (bib_rnaas, "rnaas_manuscript/references.bib"),
        (flag_csv, "catalog/catalog_flagship_23_joint_orbits_v2.csv"),
        (flag_json, "catalog/catalog_flagship_23_joint_orbits_v2.json"),
        (broader_csv, "catalog/catalog_broader_survey_566s_v2.csv"),
        (blind_csv, "catalog/catalog_blind_astrometry_330s_v2.csv"),
        (cff_path, "CITATION.cff"),
        (readme_path, "README_ZENODO.md"),
    ]
    for src_tess, arc_tess in (
        (out_dir / "tess_verification" / "tess_v2_audit.json", "catalog/tess_v2_audit.json"),
        (Path("runs/dr4_exotic_hunt_40s/tess_verification/exotic_tess_audit.json"), "catalog/tess_waves12_exotic_audit.json"),
        (Path("runs/dr4_joint_3d_hunt/tess_verification/tess_audit_summary.json"), "catalog/tess_waves12_joint_audit.json"),
    ):
        if src_tess.exists():
            entries.append((src_tess, arc_tess))

    for sid in FLAGSHIP_23_SIDS:
        entries.extend([
            (out_dir / "figures" / f"{sid}_joint_fit.png", f"overleaf_report/figures/{sid}_joint_fit.png"),
            (out_dir / "figures" / f"{sid}_joint_corner.png", f"overleaf_report/figures/{sid}_joint_corner.png"),
            (out_dir / "epochs" / f"{sid}_epoch_astrometry.csv", f"epochs/{sid}_epoch_astrometry.csv"),
            (out_dir / "epochs" / f"{sid}_epoch_rvs.csv", f"epochs/{sid}_epoch_rvs.csv"),
        ])

    sha_path = out_dir / "SHA256SUMS.txt"
    sha_path.write_text("\n".join(f"{_sha256(src)}  {arc}" for src, arc in entries) + "\n", encoding="utf-8")
    entries.append((sha_path, "SHA256SUMS.txt"))

    zen_zip = out_dir / "star_finder_gaia_dr4_joint_3d_orbits_v2.0.zip"
    with zipfile.ZipFile(zen_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arc in entries:
            zf.write(src, arcname=arc)

    # 7. Write ZENODO_METADATA_COPY_PASTE.md
    ov_mb = ov_zip.stat().st_size / 1048576
    zen_mb = zen_zip.stat().st_size / 1048576
    (out_dir / "ZENODO_METADATA_COPY_PASTE.md").write_text(
        f"""# Turnkey Zenodo v2.0 + Overleaf Upload Guide & Copy-Paste Metadata

---

## Step 1: Compile Full ~36-Page PDF in Overleaf (1 Click)

1. Go to **https://www.overleaf.com/** -> **New Project** -> **Upload Project**.
2. Upload **`runs/zenodo_upload_ready_v2/star_finder_gaia_dr4_overleaf_report_v2.0.zip`** ({ov_mb:.2f} MB).
3. Click **Recompile** (`pdfLaTeX`).
4. Once you reserve your Zenodo DOI in Step 2, replace `[ZENODO_DOI_PLACEHOLDER]` in `main.tex`, recompile, and download **`Gaia_DR4_Joint_3D_Orbits_Report_v2.0.pdf`** to upload directly onto Zenodo for inline PDF preview!

---

## Step 2: Upload Files on Zenodo

1. Go to **https://zenodo.org/uploads/new** and click **"Reserve DOI"**.
2. Upload from `runs/zenodo_upload_ready_v2/`:
   - **`Gaia_DR4_Joint_3D_Orbits_Report_v2.0.pdf`** *(downloaded from Overleaf — renders inline in Zenodo)*
   - **`star_finder_gaia_dr4_joint_3d_orbits_v2.0.zip`** ({zen_mb:.2f} MB — complete reproducibility dataset: Overleaf source + 46 figures, RNAAS v2.0 LaTeX manuscript, Flagship 23 CSV/JSON, Broader 566-region CSV [{counts['broader_unique_total']} stars], Blind 330-region CSV [{counts['blind_unique_total']} stars], NASA TESS audits, all 46 epoch CSVs, `CITATION.cff`, `README_ZENODO.md`, `SHA256SUMS.txt`)
   - **`catalog_flagship_23_joint_orbits_v2.csv`** *(standalone table preview)*
   - **`README_ZENODO.md`** *(standalone quick overview)*

---

## Step 3: Copy-Paste Exact Zenodo Metadata

- **Resource type:** `Dataset`
- **Title:**
  ```
  Simultaneous Joint Astrometric and RVS 3D Orbits for 23 Uncataloged Dark Compact, White Dwarf, and Brown Dwarf Candidates in ESA Gaia DR4
  ```
- **Publication date:** `{today}`
- **Creators:**
  - **Family name:** `{family}`
  - **Given name:** `{given}`
  - **ORCID:** `{auth.orcid}`
  - **Affiliation:** `{auth.affiliation}`
- **Version:** `2.0.0`
- **License:** `Creative Commons Attribution 4.0 International (CC-BY-4.0)`

- **Description (copy-paste as-is):**
  ```markdown
  This v2.0.0 comprehensive data release and accompanying Overleaf-compilable Technical Report present simultaneous joint astrometric and radial-velocity (RVS) 3D Keplerian orbital posteriors, 46 high-resolution diagnostic figures (200 dpi) and Bayesian MCMC corner plots (160 dpi), and 46 raw epoch astrometry + RVS CSV tables for 23 verified-novel, dark-consistent ESA Gaia Data Release 4 (DR4) systems discovered across 896 sky-region sweeps (566 RVS-matched regions + 330 blind non-RVS regions) with the open-source `star_finder` streaming pipeline, alongside our broader validated 3D catalog ({counts['broader_unique_total']} unique orbits) and blind astrometric calibration catalog ({counts['blind_unique_total']} hits).

  None of the 23 flagship targets appear in Gaia DR4 orbital catalogs (`NssTwoBodyOrbit`, `NssTwoBodyOrbitSupp`, `NssMultipleOrbits`, `NssMultipleOrbitsSupp`, `GaiaExoplanetCandidates`, or `BhTwoBodyOrbit`), in any of the 17 Gaia DR3 `I/357` astrometric orbital tables (verified via Harvard CfA VizieR with positive control DR3 3163997167381537152), or as known binaries in Harvard CfA SIMBAD; only four appear in `NssAccelerationAstro`.

  Highlights of the 23 dark-consistent flagship systems (a0/a1 >= 0.55):
  - 7 dark compact companion candidates (M2_dyn = 1.17–1.62 M_sun, a0/a1 = 0.76–0.95): Gaia DR4 1088876468413417984, 224549037792719616, 121928387753553152, 4051628330348563840, 152172757177972864, 4046066042842894848 (CD-31 15505, G=10.19), and 2518407610777517312. (Ground-based high-resolution spectroscopy is required to distinguish massive cool white dwarfs or neutron stars from tight inner hierarchical triples.)
  - 7 massive dark white dwarf candidates (M2_dyn = 0.77–1.08 M_sun, a0/a1 = 0.87–1.21), including bright G=10.26 HD 287072 = Gaia DR4 3293973701075631488 (0.77 ± 0.08 M_sun, a0/a1 = 1.05).
  - 5 GALEX UV-excess white dwarf candidates (0.18–0.86 M_sun), including two discovered completely blind to `RvsTwoBodyOrbit`: BD+38 4869 = Gaia DR4 1929152425781479808 (0.67 M_sun) and TYC 3053-2039-1 = Gaia DR4 1375772827723138944 (0.32 M_sun, 8 TESS sectors flat).
  - 2 dark-consistent 3D brown dwarfs (Gaia DR4 315779670777808896 at 61.5 M_Jup and BD+46 2338 = Gaia DR4 1362692311548464256 at 45.8 M_Jup), 1 VLM/BD-boundary system, and 1 undiluted edge-on binary.
  - Independent detrended NASA TESS light curves for six flagship targets confirm flat baselines (no short-period eclipsing inner binary).

  AI-Assisted Development Disclosure: {AI_DISCLOSURE_SHORT}

  Acknowledgment: {GAIA_DR4_ACKNOWLEDGMENT}
  ```

- **Keywords:** `Gaia DR4`, `astrometric binaries`, `radial velocity`, `white dwarfs`, `brown dwarfs`, `compact objects`, `Bayesian MCMC`, `astronomy`
- **Related Works:** `{auth.repo_url}` (`Software`)
""",
        encoding="utf-8",
    )

    with zipfile.ZipFile(ov_zip, "r") as zf:
        n_ov = len(zf.namelist())
    with zipfile.ZipFile(zen_zip, "r") as zf:
        n_zen = len(zf.namelist())
    print(f"OVERLEAF v2.0 ZIP: {ov_zip} ({ov_mb:.2f} MB, {n_ov} files)")
    print(f"ZENODO v2.0 ZIP:   {zen_zip} ({zen_mb:.2f} MB, {n_zen} files)")


if __name__ == "__main__":
    main()
