"""Build the comprehensive Zenodo v1.0 release and 1-click Overleaf LaTeX report:
  1. Comprehensive Overleaf-compilable Technical Report (main.tex + references.bib + 30 figures)
     using 100% standard TeX Live / Overleaf packages (zero custom .cls/.bst dependencies),
     exported as runs/zenodo_upload_ready/star_finder_gaia_dr4_overleaf_report_v1.0.zip.
  2. Lint-verified AAS RNAAS Research Note (rnaas_catalog_manuscript.tex + references.bib)
     with transparent Google Neon disclosure.
  3. Comprehensive Zenodo Dataset Archive (star_finder_gaia_dr4_joint_3d_orbits_v1.0.zip)
     containing the Overleaf report, RNAAS manuscript, Top-15 simultaneous joint MCMC catalogs
     (CSV + JSON), broader 166-region validated 3D catalog, 80-region blind calibration catalog,
     TESS audit summaries, all 30 publication figures & corner plots, all 30 epoch CSVs,
     CITATION.cff, README_ZENODO.md, and SHA256SUMS.txt.
  4. Turnkey ZENODO_METADATA_COPY_PASTE.md guide declaring Google Neon and Independent Researcher status.

Usage:
    python build_zenodo_release.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import zipfile
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from star_finder.reporting.rnaas import (
    GAIA_DR4_ACKNOWLEDGMENT,
    lint_rnaas_manuscript,
    load_author_profile,
)

# Presentation ordering: flagship dark compact candidates -> dark WD -> brown dwarfs ->
# UV WD / edge-on binary -> photocenter-diluted binaries (explicitly flagged).
ORDERED_SIDS = [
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
    "1754431094594534784",
    "455164661051842560",
    "419167818594805376",
    "1612724146219139712",
    "1753652880881788928",
]

SHORT_CLASS_TEX = {
    "224549037792719616": "Dark Compact",
    "152172757177972864": "Dark Compact$^b$",
    "121928387753553152": "Dark Compact$^b$",
    "1088876468413417984": "Dark Compact",
    "1263491490568880896": "Dark WD$^c$",
    "315779670777808896": "Brown Dwarf",
    "1362692311548464256": "Brown Dwarf",
    "1563629607712730496": "VLM / BD Edge",
    "515698789120355328": "UV-Excess WD",
    "1102758455550081920": "Edge-On Binary",
    "1754431094594534784": "Diluted Binary",
    "455164661051842560": "Diluted Binary",
    "419167818594805376": "Diluted Binary",
    "1612724146219139712": "Diluted Binary$^d$",
    "1753652880881788928": "Diluted Binary$^d$",
}

# Known bright benchmark identities from our 80-sector blind calibration run
BLIND_BENCHMARK_META = {
    "200929706966014976": ("$\\zeta$ Aurigae", "Known eclipsing K4Ib+B5V ($P=972.2$\\,d, $i\\approx 88^\\circ$)"),
    "317350357498173312": ("HD 8673 b", "Known $13.25\\,M_{\\rm J}$ companion ($P=1634$\\,d); missed by DR4 Exoplanet table"),
    "127114543583090176": ("35 Ari", "Known B3V spectroscopic binary (TIC 436850886)"),
    "135039063187620864": ("15 Tri", "Known M3III + hot UV companion (GALEX UV excess)"),
    "177905860457347072": ("LSPM J0430+3601", "Unpublished nearby M-dwarf wide-orbit substellar candidate ($d=29.8$\\,pc)"),
}

AI_DISCLOSURE_SHORT = (
    "Portions of the software pipeline, statistical modeling scripts, visualization code, "
    "and manuscript drafting were developed with AI assistance from Google Neon; "
    "the author directed all scientific goals, verified all figures and archival cross-checks, "
    "and assumes full responsibility for the results."
)


def _tex_escape(s: str) -> str:
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("~", r"\textasciitilde{}")
        .replace("^", r"\textasciicircum{}")
    )


def _fmt_pm_compact(d: dict[str, float], dec: int = 1) -> str:
    med = d["median"]
    sig = 0.5 * (d["err_plus"] + d["err_minus"])
    return f"${med:.{dec}f}\\pm{sig:.{dec}f}$"


def _fmt_asym(d: dict[str, float], dec: int = 2) -> str:
    return f"${d['median']:.{dec}f}_{{-{d['err_minus']:.{dec}f}}}^{{+{d['err_plus']:.{dec}f}}}$"


def _shared_bibtex() -> str:
    return r"""@article{GaiaDR4_2026,
  author = {{Gaia Collaboration}},
  title = "{Gaia Data Release 4: Summary of the contents and survey properties}",
  journal = {Astronomy \& Astrophysics},
  year = {2026},
  note = {ESA Gaia DR4 public data release, December 2026}
}

@article{GaiaDR3_NSS_2023,
  author = {{Gaia Collaboration} and {Arenou}, F. and {Babusiaux}, C. and {Barstow}, M.~A. and others},
  title = "{Gaia Data Release 3: Stellar multiplicity, a teaser for the hidden treasure}",
  journal = {Astronomy \& Astrophysics},
  year = {2023},
  volume = {674},
  pages = {A34}
}

@article{ForemanMackey2013,
  author = {{Foreman-Mackey}, D. and {Hogg}, D.~W. and {Lang}, D. and {Goodman}, J.},
  title = "{emcee: The MCMC Hammer}",
  journal = {Publications of the Astronomical Society of the Pacific},
  year = {2013},
  volume = {125},
  pages = {306}
}

@article{Stassun2019,
  author = {{Stassun}, K.~G. and {Oelkers}, R.~J. and {Paegert}, M. and {Torres}, G. and {Pepper}, J.},
  title = "{The Revised TESS Input Catalog and Candidate Target List}",
  journal = {The Astronomical Journal},
  year = {2019},
  volume = {158},
  pages = {138}
}

@article{Ricker2015,
  author = {{Ricker}, G.~R. and {Winn}, J.~N. and {Vanderspek}, R. and {Latham}, D.~W. and {Bakos}, G.~{\'A}.},
  title = "{Transiting Exoplanet Survey Satellite (TESS)}",
  journal = {Journal of Astronomical Telescopes, Instruments, and Systems},
  year = {2015},
  volume = {1},
  pages = {014003}
}

@article{ElBadry2023_BH1,
  author = {{El-Badry}, K. and {Rix}, H.-W. and {Quataert}, E. and {Howard}, A.~W. and others},
  title = "{A Sun-like star orbiting a black hole}",
  journal = {Monthly Notices of the Royal Astronomical Society},
  year = {2023},
  volume = {518},
  pages = {1057}
}

@article{Hartmann2010_HD8673,
  author = {{Hartmann}, M. and {Guenther}, E.~W. and {Hatzes}, A.~P.},
  title = "{A Substellar Companion Around the F7V Star HD 8673}",
  journal = {The Astrophysical Journal},
  year = {2010},
  volume = {717},
  pages = {348}
}
"""


def build_rnaas_manuscript(rows_by_id: dict[str, dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    auth = load_author_profile()
    ordered = [rows_by_id[s] for s in ORDERED_SIDS if s in rows_by_id]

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
        cls_str = SHORT_CLASS_TEX.get(sid, "3D Binary")
        g_str = f"{float(row['g_mag']):.2f}"
        table_lines.append(
            f"{sid}{dr4_flag} & {g_str} & {n_str} & {p_str} & {e_str} & {i_str} & {k1_str} & {m2_str} & {dil_str} & {cls_str} \\\\"
        )

    table_body = "\n".join(table_lines)

    tex = r"""\documentclass[RNAAS]{aastex7}

\usepackage{amsmath}
\usepackage{booktabs}

\begin{document}

\title{Simultaneous Joint Astrometric and Radial-Velocity 3D Orbits for 15 Uncataloged Binaries, Brown Dwarfs, and Dark Compact Candidates in Gaia DR4}

\author[orcid=__ORCID__]{__NAME__}
\affiliation{__AFFILIATION__}
\email{__EMAIL__}

\begin{abstract}
We present simultaneous joint astrometric and radial-velocity (RVS) 3D Keplerian orbits for 15 bright systems ($G = 9.5$--$14.9$) discovered by streaming raw epoch data from ESA Gaia Data Release 4 (DR4). None appear in Gaia DR4 orbital catalogs (\texttt{NssTwoBodyOrbit}, \texttt{NssTwoBodyOrbitSupp}, \texttt{NssMultipleOrbits}, \texttt{GaiaExoplanetCandidates}, \texttt{BhTwoBodyOrbit}) or Gaia DR3 \texttt{I/357} astrometric orbital tables; five appear only in \texttt{NssAccelerationAstro}. A coupled Student-$t$ Bayesian MCMC breaks the $180^\circ$ astrometric node degeneracy and jointly measures dilution-free dynamical masses ($M_{2,\mathrm{dyn}}$) and photocenter dilution ratios ($a_0/a_1$). Highlights include four dark-consistent compact candidates ($M_{2,\mathrm{dyn}} = 1.38$--$1.62\,M_\odot$, $a_0/a_1 = 0.76$--$0.92$) and two 3D brown dwarfs ($46$ and $62\,M_{\rm J}$). Posteriors, figures, and epoch tables are archived on Zenodo.
\end{abstract}

\keywords{Astrometric binary stars --- Radial velocity --- Brown dwarfs --- Compact objects --- Gaia}

\section{Introduction}
ESA Gaia Data Release 4 (DR4; \citealt{GaiaDR4_2026}) releases 66-month along-scan epoch astrometry alongside multi-epoch Radial Velocity Spectrometer (RVS) time series. Conservative single-channel non-single-star (NSS) thresholds leave high-eccentricity, long-period, or moderate-SNR systems uncataloged in \texttt{NssTwoBodyOrbit} even when astrometry and RVS trace the same orbit. We present an open-source streaming pipeline (\texttt{star\_finder}\footnote{\url{__REPO_URL__}}) and simultaneous joint Bayesian orbits for 15 verified-novel DR4 systems.

\section{Data Streaming and Simultaneous Joint MCMC}
We streamed raw DR4 \texttt{EpochAstrometry} and \texttt{RvsEpochParametersSingle} Parquet partitions across 166 sky regions via HTTP range requests without local raw mirroring. Candidate selection detected astrometric wobble blind to spectroscopy ($\Delta\mathrm{BIC} > 30$ over five-parameter single-star and 183-day scan-law harmonics) and required independent RVS period agreement ($\Delta P/P < 3\%$). Targets were audited against all DR4 orbital tables, all 17 Gaia DR3 \texttt{I/357} NSS tables via Harvard CfA VizieR (positive control DR3~3163997167381537152), Harvard SIMBAD, NASA TESS/TICv8 \citep{Stassun2019}, and GALEX.

Each verified-novel target was fit with a 9-parameter simultaneous astrometry+RVS Bayesian MCMC using \texttt{emcee} \citep{ForemanMackey2013} (32 walkers, 1600--3000 steps). Five linear astrometric parameters and systemic velocity $\gamma$ are analytically profiled out under heavy-tailed Student-$t$ likelihoods ($\nu=4$ astrometry; $\nu=6$ RVS with additive jitter), enforcing shared $(P, e, T_p, \omega_1)$ and $K_{1,\mathrm{RV}} > 0$ to break the $180^\circ$ $(\omega_1,\Omega)$ node flip. Decoupling photocenter $a_0$ from $K_{1,\mathrm{RV}}$ yields dilution-free dynamical mass $M_{2,\mathrm{dyn}}$ (propagating TICv8/Gaia $M_1$ with $\ge 12\%$ uncertainty and parallax errors) and photocenter dilution $a_0/a_1 = K_{1,\mathrm{ast}}/K_{1,\mathrm{RV}}$ ($\approx 1$ for dark companions; $<0.5$ for luminous flux-diluted binaries). Fourteen chains converged ($\hat{R} \le 1.094$, $\mathrm{ESS} \ge 740$); near-circular 1263491490568880896 ($e=0.02$) showed slow $\omega_1$ mixing ($\hat{R}=1.33$, $\mathrm{ESS}=582$).

\section{Results and Follow-Up Caveats}
Table~\ref{tab:joint_orbits} lists the 15 joint orbits. Four systems (Gaia~DR4~224549037792719616, 152172757177972864, 121928387753553152, 1088876468413417984) combine $M_{2,\mathrm{dyn}} = 1.38$--$1.62\,M_\odot$ with $a_0/a_1 = 0.76$--$0.92$, consistent with dark companions near or above the Chandrasekhar limit; NASA TESS light curves \citep{Ricker2015} for 152172757177972864 and 121928387753553152 show no short-period eclipses. Two bright systems yield dark-consistent brown dwarf masses: 315779670777808896 ($61.5^{+13.8}_{-13.9}\,M_{\rm J}$, $a_0/a_1=1.04$) and 1362692311548464256 ($G=9.48$, $45.8^{+24.0}_{-11.5}\,M_{\rm J}$). Five systems exhibit $a_0/a_1 = 0.35$--$0.48$, identifying them as photocenter-diluted luminous binaries.

Because astrometry and single-lined RVS cannot alone distinguish a massive cool white dwarf or neutron star from a tight inner main-sequence binary (hierarchical triple), high-resolution spectroscopy is required before confirming compact-object nature. Full catalogs, figures, corner plots, and epoch tables are archived on Zenodo (DOI: \texttt{[ZENODO\_DOI\_PLACEHOLDER]}).

\begin{deluxetable*}{lccccccccl}
\tabletypesize{\scriptsize}
\tablecaption{Simultaneous Joint Astrometry + RVS 3D Orbital Posteriors for 15 Uncataloged Gaia DR4 Systems \label{tab:joint_orbits}}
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
\tablecomments{Medians and 16th--84th percentile uncertainties from simultaneous joint Student-$t$ astrometry+RVS \texttt{emcee} posteriors. $^a$Present only in DR4 \texttt{NssAccelerationAstro}. $^b$NASA TESS detrended light curve flat. $^c$Near-circular ($e=0.019$); slow $\omega_1$ mixing ($\hat{R}=1.33$). $^d$Sparse RVS ($N_{\rm RV} \le 8$).}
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
        .replace("__TABLE_BODY__", table_body)
        .replace("__GAIA_ACK__", GAIA_DR4_ACKNOWLEDGMENT)
        .replace("__AI_DISCLOSURE__", AI_DISCLOSURE_SHORT)
    )

    # Keep RNAAS references.bib lean (4 entries) so RNAAS word-count estimate stays well under 1500
    bib_rnaas = r"""@article{GaiaDR4_2026,
  author = {{Gaia Collaboration}},
  title = "{Gaia Data Release 4: Summary of the contents and survey properties}",
  journal = {\aap},
  year = {2026},
  note = {ESA Gaia DR4 public data release, December 2026}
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
    tex_path = out_dir / "rnaas_catalog_manuscript.tex"
    bib_path = out_dir / "references.bib"
    tex_path.write_text(tex, encoding="utf-8")
    bib_path.write_text(bib_rnaas, encoding="utf-8")
    return tex_path, bib_path


def export_broader_survey_catalogs(out_dir: Path) -> tuple[Path, Path, dict[str, int]]:
    """Export broader validated 3D survey catalog and 80-sector blind calibration CSVs."""
    # 1. Broader validated 3D orbits across all 3 RVS-coupled survey campaigns (deduplicated)
    sources = [
        ("dr4_exotic_hunt_wave2_120s", Path("runs/dr4_exotic_hunt_wave2_120s/rare_exotics_catalog.json")),
        ("dr4_exotic_hunt_40s", Path("runs/dr4_exotic_hunt_40s/rare_exotics_catalog.json")),
        ("dr4_joint_3d_hunt", Path("runs/dr4_joint_3d_hunt/validated_3d_catalog.json")),
    ]
    merged: dict[str, tuple[str, dict[str, Any]]] = {}
    counts: dict[str, int] = {}
    for run_name, p in sources:
        if not p.exists():
            counts[run_name] = 0
            continue
        recs = json.loads(p.read_text(encoding="utf-8"))
        counts[run_name] = len(recs)
        for r in recs:
            sid = str(r["source_id"])
            if sid not in merged or r.get("is_rare_exotic"):
                merged[sid] = (run_name, r)

    broader_csv = out_dir / "catalog_broader_survey_validated_3d.csv"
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

    # 2. 80-sector blind calibration hits
    blind_json = Path("runs/dr4_blind_exo_compact_80s/blind_discoveries_catalog.json")
    blind_recs = json.loads(blind_json.read_text(encoding="utf-8")) if blind_json.exists() else []
    counts["blind_80s"] = len(blind_recs)
    blind_csv = out_dir / "catalog_blind_calibration_80s.csv"
    bl_fields = [
        "gaia_dr4_source_id", "lane", "sector", "g_mag", "dist_pc", "m1_msun",
        "pos_corr_r", "delta_bic_h0", "delta_bic_scan",
        "p_ast_days", "e_ast", "a0_mas", "inc_deg",
        "m2_min_msun", "m2_min_mjup", "tic_id", "science_tag",
    ]
    with blind_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=bl_fields)
        w.writeheader()
        for r in blind_recs:
            w.writerow({
                "gaia_dr4_source_id": r["source_id"],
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
                "tic_id": (r.get("mast") or {}).get("tic_id", ""),
                "science_tag": r.get("science_tag", ""),
            })
    return broader_csv, blind_csv, counts


def build_overleaf_comprehensive_report(
    rows_by_id: dict[str, dict[str, Any]],
    blind_recs: list[dict[str, Any]],
    counts: dict[str, int],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Generate a comprehensive, 100% Overleaf-native LaTeX technical report (main.tex +
    references.bib) using ONLY standard TeX Live packages (no custom .cls/.bst files)."""
    auth = load_author_profile()
    today = date.today().isoformat()
    ordered = [rows_by_id[s] for s in ORDERED_SIDS if s in rows_by_id]

    # Table 1: Blind Real-Sky Calibration benchmarks from 80-sector blind hunt
    blind_by_id = {str(r["source_id"]): r for r in blind_recs}
    blind_rows_tex: list[str] = []
    for sid, (name_tex, notes_tex) in BLIND_BENCHMARK_META.items():
        r = blind_by_id.get(sid)
        if not r:
            continue
        m2_s = float(r["m2_min_msun"])
        m2_j = float(r["m2_min_mjup"])
        m2_col = f"${m2_j:.1f}\\,M_{{\\rm J}}$" if m2_s < 0.085 else f"${m2_s:.2f}\\,M_\\odot$"
        blind_rows_tex.append(
            f"{sid} & {name_tex} & {float(r['g_mag']):.2f} & {float(r['dist_pc']):.1f} & "
            f"{float(r['p_ast_days']):.1f} & {float(r['inc_deg']):.1f} & {m2_col} & {float(r['pos_corr_r']):.3f} & {notes_tex} \\\\"
        )
    blind_table_body = "\n".join(blind_rows_tex)

    # Table 2: Landscape Master Table of all 15 Simultaneous Joint MCMC Orbits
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

        m2s = jm["m2_dyn_msun"]
        m2j = jm["m2_dyn_mjup"]
        if m2s["median"] < 0.085:
            m2_str = f"${m2j['median']:.1f}_{{-{m2j['err_minus']:.1f}}}^{{+{m2j['err_plus']:.1f}}}\\,M_{{\\rm J}}$"
        else:
            m2_str = f"${m2s['median']:.2f}_{{-{m2s['err_minus']:.2f}}}^{{+{m2s['err_plus']:.2f}}}\\,M_\\odot$"

        dil_str = _fmt_pm_compact(jm["dilution_a0_over_a1"], 2)
        cls_str = SHORT_CLASS_TEX.get(sid, "3D Binary")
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
        supp_rows.append(
            f"{sid} & {float(row['ra_deg']):.4f} & {float(row['dec_deg']):+.4f} & "
            f"{jm['omega_deg']['median']:.1f} & {jm['big_omega_deg']['median']:.1f} & "
            f"{jm['k1_ast_kms']['median']:.1f} & {jm['rv_jitter_kms']['median']:.1f} & "
            f"{jm['ast_corr_r']:.2f} & {tic_id} & {sim_id} & {dr4_st} / {dr3_st} \\\\"
        )

    master_table_body = "\n".join(master_rows)
    supp_table_body = "\n".join(supp_rows)

    # Appendix A: All 15 Joint Fit Figures (2 per page cleanly)
    app_fit_blocks: list[str] = []
    for i in range(0, len(ordered), 2):
        pair = ordered[i : i + 2]
        block = [r"\begin{figure}[p]", r"\centering"]
        for j, row in enumerate(pair):
            sid = str(row["source_id"])
            jm = row["joint_mcmc"]
            cls_plain = _tex_escape(str(row.get("joint_classification", "3D Binary")))
            m2_txt = (
                f"$M_{{2,\\rm dyn}} = {jm['m2_dyn_mjup']['median']:.1f}_{{-{jm['m2_dyn_mjup']['err_minus']:.1f}}}^{{+{jm['m2_dyn_mjup']['err_plus']:.1f}}}\\,M_{{\\rm J}}$"
                if jm["m2_dyn_msun"]["median"] < 0.085
                else f"$M_{{2,\\rm dyn}} = {jm['m2_dyn_msun']['median']:.2f}_{{-{jm['m2_dyn_msun']['err_minus']:.2f}}}^{{+{jm['m2_dyn_msun']['err_plus']:.2f}}}\\,M_\\odot$"
            )
            block.append(rf"\includegraphics[width=0.98\textwidth]{{figures/{sid}_joint_fit.png}}")
            block.append(
                rf"\caption{{Simultaneous joint astrometry+RVS orbital fit for Gaia DR4 {sid} ({cls_plain}): "
                rf"$P = {jm['period_days']['median']:.2f}$\,d, $e = {jm['eccentricity']['median']:.2f}$, "
                rf"$i = {jm['inclination_deg']['median']:.1f}^\circ$, {m2_txt}, "
                rf"$a_0/a_1 = {jm['dilution_a0_over_a1']['median']:.2f}$, $\hat{{R}} = {jm['max_rhat']:.3f}$.}}"
            )
            if j == 0 and len(pair) == 2:
                block.append(r"\vspace{1.2em}")
        block.append(r"\end{figure}")
        block.append(r"\clearpage")
        app_fit_blocks.append("\n".join(block))
    appendix_fits_tex = "\n\n".join(app_fit_blocks)

    # Appendix B: All 15 Corner Plots (2 per page side-by-side or stacked)
    app_corner_blocks: list[str] = []
    for i in range(0, len(ordered), 2):
        pair = ordered[i : i + 2]
        block = [r"\begin{figure}[p]", r"\centering"]
        for j, row in enumerate(pair):
            sid = str(row["source_id"])
            jm = row["joint_mcmc"]
            cls_plain = _tex_escape(str(row.get("joint_classification", "3D Binary")))
            block.append(rf"\includegraphics[width=0.66\textwidth]{{figures/{sid}_joint_corner.png}}")
            block.append(
                rf"\caption{{Joint Bayesian posterior corner plot for Gaia DR4 {sid} ({cls_plain}; "
                rf"split-$\hat{{R}} = {jm['max_rhat']:.3f}$, $\mathrm{{ESS}} = {jm['min_ess']:.0f}$).}}"
            )
            if j == 0 and len(pair) == 2:
                block.append(r"\vspace{0.8em}")
        block.append(r"\end{figure}")
        block.append(r"\clearpage")
        app_corner_blocks.append("\n".join(block))
    appendix_corners_tex = "\n\n".join(app_corner_blocks)

    main_tex = r"""\documentclass[11pt,a4paper]{article}

% 100% standard TeX Live / Overleaf-native packages (zero custom .cls/.bst required)
\usepackage[margin=2.2cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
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
Simultaneous Joint Astrometric and Radial-Velocity 3D Orbits for 15 Uncataloged Binaries, Brown Dwarfs, and Dark Compact Candidates in ESA Gaia DR4\\[0.3em]
\large\normalfont\color{black!75} Comprehensive Technical Report, Catalog Documentation, and Posterior Atlas (v1.0.0)}

\author{\textbf{__NAME__}\\
\small __AFFILIATION__ \quad$\cdot$\quad ORCID: \href{https://orcid.org/__ORCID__}{\texttt{__ORCID__}}\\
\small Email: \href{mailto:__EMAIL__}{\texttt{__EMAIL__}} \quad$\cdot$\quad Code: \url{__REPO_URL__}}

\date{\small Release Date: __TODAY__ \quad$\cdot$\quad Zenodo DOI: \texttt{[ZENODO\_DOI\_PLACEHOLDER]}}

\begin{document}

\maketitle
\thispagestyle{plain}

\begin{abstract}
\noindent
We present a comprehensive discovery survey, mathematical methodology, multi-archive validation audit, and full Bayesian posterior atlas of simultaneous joint astrometric and radial-velocity (RVS) three-dimensional Keplerian orbits for 15 bright, uncataloged binary and substellar systems ($G = 9.5$--$14.9$) in ESA Gaia Data Release 4 (DR4). Using an open-source, low-disk-footprint HTTP range-streaming pipeline (\texttt{star\_finder}), we surveyed 166 RVS-matched sky regions alongside an independent 80-region blind astrometric calibration campaign without mirroring raw Gaia Parquet archives locally. None of the 15 flagship targets appear in Gaia DR4 orbital catalogs (\texttt{NssTwoBodyOrbit}, \texttt{NssTwoBodyOrbitSupp}, \texttt{NssMultipleOrbits}, \texttt{NssMultipleOrbitsSupp}, \texttt{GaiaExoplanetCandidates}, or \texttt{BhTwoBodyOrbit}) or in any of the 17 Gaia DR3 \texttt{I/357} astrometric orbital tables (verified via Harvard CfA VizieR with built-in positive control DR3~3163997167381537152 and Harvard CfA SIMBAD); five appear solely in \texttt{NssAccelerationAstro}.

For every verified-novel target, we performed a 9-parameter simultaneous joint astrometry+RVS Bayesian Markov Chain Monte Carlo (MCMC) fit under heavy-tailed Student-$t$ likelihoods ($\nu=4$ astrometry, $\nu=6$ RVS with additive jitter), analytically profiling out the five single-star astrometric parameters and systemic radial velocity $\gamma$. Enforcing $K_{1,\mathrm{RV}} > 0$ uniquely breaks the $180^\circ$ astrometric node degeneracy $(\omega_1,\Omega)\leftrightarrow(\omega_1+\pi,\Omega+\pi)$, while decoupling photocenter semi-major axis $a_0$ from $K_{1,\mathrm{RV}}$ yields both the dilution-free dynamical companion mass $M_{2,\mathrm{dyn}}$ and the photocenter dilution ratio $a_0/a_1 = K_{1,\mathrm{ast}}/K_{1,\mathrm{RV}}$. Highlights include four dark-consistent compact companion candidates near or above the Chandrasekhar limit ($M_{2,\mathrm{dyn}} = 1.38$--$1.62\,M_\odot$, $a_0/a_1 = 0.76$--$0.92$, with flat NASA TESS light curves confirmed for two targets), two dark-consistent 3D brown dwarf candidates ($45.8^{+24.0}_{-11.5}\,M_{\rm J}$ and $61.5^{+13.8}_{-13.9}\,M_{\rm J}$), one UV-excess white dwarf candidate, one massive dark white dwarf candidate, one undiluted edge-on binary, one eccentric very-low-mass/brown-dwarf-boundary system, and five photocenter-diluted luminous binaries ($a_0/a_1 = 0.35$--$0.48$) cleanly isolated by the joint posterior. Full machine-readable catalogs, epoch CSVs, and all 30 diagnostic and corner plots are archived on Zenodo. \emph{Disclosure: portions of the software engineering, modeling scripts, and manuscript preparation were developed with AI assistance from Google Neon (Section~\ref{sec:ai_disclosure}).}
\end{abstract}

\tableofcontents
\vspace{0.5em}
\hrule
\vspace{0.8em}

% ==============================================================================
\section{Introduction}
% ==============================================================================
The December 2026 release of ESA Gaia Data Release 4 \citep[DR4;][]{GaiaDR4_2026} marks a transformative milestone in dynamical astrophysics, exposing 66 months of individual along-scan (AL) astrometric transits (\texttt{EpochAstrometry}) together with multi-epoch Radial Velocity Spectrometer measurements (\texttt{RvsEpochParametersSingle}). Prior to DR4, astrometric discoveries of dormant compact objects such as Gaia~BH1 \citep{ElBadry2023_BH1} relied on summary non-single-star (NSS) catalogs \citep{GaiaDR3_NSS_2023}.

Even in DR4, official NSS pipelines necessarily enforce conservative single-channel acceptance criteria to maintain catalog-wide purity across hundreds of millions of stars. As a result, systems with high orbital eccentricity ($e \gtrsim 0.5$), long periods ($P \gtrsim 1000$\,d), modest single-channel astrometric significance, or moderate RVS scatter frequently fall outside \texttt{NssTwoBodyOrbit} and \texttt{NssTwoBodyOrbitSupp} even when astrometry and RVS independently trace the exact same 3D Keplerian orbit.

This technical report documents the open-source \texttt{star\_finder} streaming pipeline (\url{__REPO_URL__}), its real-sky blind calibration against known astrometric and substellar benchmarks, and a flagship Zenodo data release containing simultaneous joint astrometry+RVS Bayesian MCMC orbits for 15 verified-novel Gaia DR4 systems.

% ==============================================================================
\section{Survey Architecture and Zero-Mirror Data Streaming}
% ==============================================================================
Full Gaia DR4 epoch archives occupy tens of terabytes, creating a severe barrier for independent researchers operating on standard consumer hardware with limited disk storage. To overcome this, \texttt{star\_finder} implements a lazy, resumable HTTP Range Parquet streamer (\texttt{gaia\_cdn.py}) targeting the public ESA Gaia DR4 CDN:
\begin{enumerate}
  \item \textbf{Zero Local Raw Mirroring:} Only the specific Parquet columns and row groups required for triaged candidate source IDs are streamed into RAM; zero raw Gaia Parquet files or NASA TESS FITS cubes are saved locally (entire multi-campaign workspace $< 95$\,MB including all figures and Zenodo archives).
  \item \textbf{Multi-Campaign Coverage:} We completed four live Gaia DR4 campaigns:
  \begin{itemize}
    \item \texttt{dr4\_joint\_3d\_hunt}: 6 sky regions, yielding __N_JOINT__ dual-validated 3D orbits.
    \item \texttt{dr4\_exotic\_hunt\_40s}: 40 sky regions targeting rare exotics, yielding __N_40S__ candidates.
    \item \texttt{dr4\_exotic\_hunt\_wave2\_120s}: 120 additional sky regions via resumable CDN streaming, yielding __N_120S__ rare exotic candidates.
    \item \texttt{dr4\_blind\_exo\_compact\_80s}: 80 sky regions searching 805 non-RVS stars blind to spectroscopy, yielding __N_BLIND__ high-SNR calibration and substellar hits.
  \end{itemize}
  Across the 166 RVS-matched sky regions, the pipeline produced __N_BROADER__ unique dual-validated 3D orbital candidates (included in full in the Zenodo archive as \texttt{catalog/catalog\_broader\_survey\_validated\_3d.csv}), from which the top 15 verified-novel systems were selected for full simultaneous joint MCMC analysis and visual/archival verification.
  \item \textbf{Blind Discovery Stage:} For every triaged source, along-scan astrometry is fit blind to RVS using weighted least squares and heavy-tailed Student-$t$ iteratively reweighted least squares (IRLS) over a dense orbital period grid. Candidates must pass $\Delta\mathrm{BIC} > 30$ over both a 5-parameter single-star null model ($H_0$) and a 183-day Gaia scanning-law harmonic model ($H_{\rm scan}$), followed by independent verification that RVS periodograms match the astrometric period within $\Delta P/P < 3\%$.
\end{enumerate}

% ==============================================================================
\section{Real-Sky Blind Calibration (80-Sector Non-RVS Campaign)}
\label{sec:calibration}
% ==============================================================================
Before interpreting novel discoveries, we validated end-to-end orbital recovery in a completely blind astrometry-only campaign across 80 DR4 sky regions (\texttt{dr4\_blind\_exo\_compact\_80s}). Table~\ref{tab:blind_cal} summarizes the primary benchmark recoveries.

\begin{table}[H]
\centering
\scriptsize
\caption{Real-sky blind astrometric recoveries from the 80-sector non-RVS campaign (\texttt{catalog\_blind\_calibration\_80s.csv}).}
\label{tab:blind_cal}
\begin{tabular}{@{}llccccccp{5.4cm}@{}}
\toprule
Gaia DR4 Source ID & Identity & $G$ & $d$ (pc) & $P_{\rm ast}$ (d) & $i$ ($^\circ$) & $M_{2,\min}$ & $r$ & Benchmark Verification \\
\midrule
__BLIND_TABLE_BODY__
\bottomrule
\end{tabular}
\end{table}

Two calibration results stand out:
\begin{itemize}
  \item \textbf{$\zeta$~Aurigae (Gaia DR4~200929706966014976):} Blindly recovered at $P = 986.4$\,d and edge-on inclination $i = 88.5^\circ$ ($r = 0.997$), closely matching the canonical eclipsing binary orbit ($P = 972.2$\,d, $i \approx 88^\circ$).
  \item \textbf{HD~8673~b (Gaia DR4~317350357498173312):} Blindly recovered as a $12.6\,M_{\rm J}$ substellar companion ($r = 0.996$, $\hat{R} = 1.05$), closely matching the published radial-velocity mass $13.25\,M_{\rm J}$ \citep{Hartmann2010_HD8673}. Notably, HD~8673~b is absent from Gaia DR4's \texttt{GaiaExoplanetCandidates} table, directly illustrating how independent epoch-level analysis recovers real substellar companions missed by conservative official filters.
\end{itemize}

% ==============================================================================
\section{Simultaneous Joint Astrometry + RVS Bayesian MCMC Methodology}
\label{sec:methodology}
% ==============================================================================
Astrophysical interpretation of a binary system from astrometry alone suffers from two well-known degeneracies: (i) the $180^\circ$ node ambiguity $(\omega_1, \Omega) \leftrightarrow (\omega_1+\pi, \Omega+\pi)$, which produces identical sky-projected motion, and (ii) \emph{photocenter dilution}, wherein light from a luminous secondary pulls the observed photocenter toward the barycenter ($a_0 < a_1$), biasing astrometry-only companion masses downward if a dark companion is assumed. Coupling along-scan astrometry and RVS radial velocities simultaneously resolves both degeneracies.

\subsection{Coupled Physical Forward Model}
At Gaia epoch $t_k$ (in Julian years relative to J2017.5, $\mathrm{TCB}_{\rm ref} = 2457936.875$), the modeled along-scan centroid offset $\eta_{\rm AL}(t_k)$ with scan position angle $\psi_k$ and along-scan parallax factor $\Pi_k$ is:
\begin{equation}
\eta_{\rm AL}(t_k) = \underbrace{\mathbf{x}_5(t_k)^\top \boldsymbol{\theta}_5}_{\text{5-param single star}} + \underbrace{(B X_k + G Y_k)\sin\psi_k + (A X_k + F Y_k)\cos\psi_k}_{\text{Keplerian photocenter wobble } w_{\rm orb}(t_k)},
\end{equation}
where $\mathbf{x}_5(t_k) = [\sin\psi_k,\, \cos\psi_k,\, \Pi_k,\, t_k\sin\psi_k,\, t_k\cos\psi_k]^\top$, $(X_k, Y_k) = (\cos E_k - e,\, \sqrt{1-e^2}\sin E_k)$ from Kepler's equation $E_k - e\sin E_k = \frac{2\pi}{P}(t_k - T_p)$, and $(A, B, F, G)$ are the Thiele-Innes constants computed from Campbell elements $(a_0, i, \omega_1, \Omega)$.

Simultaneously, at each clean RVS epoch $t_j$ (after Gaia validity/outlier filtering and robust $6\times\mathrm{MAD}$ clipping), the primary star's line-of-sight radial velocity follows the exact same $(P, e, T_p, \omega_1)$:
\begin{equation}
v_r(t_j) = \gamma + K_{1,\mathrm{RV}}\left[\cos(\nu_j + \omega_1) + e\cos\omega_1\right], \qquad K_{1,\mathrm{RV}} > 0,
\end{equation}
where $\nu_j$ is the true anomaly. Enforcing strictly positive $K_{1,\mathrm{RV}} = \exp(\ln K_{1,\mathrm{RV}}) > 0$ breaks the $180^\circ$ node flip uniquely because replacing $\omega_1 \to \omega_1 + \pi$ reverses the sign of the radial-velocity curve.

\subsection{Heavy-Tailed Student-$t$ Likelihood and Analytical Profiling}
We sample the 9-dimensional nonlinear parameter vector
\begin{equation}
\boldsymbol{\Theta} = \left(\ln P,\; \sqrt{e}\cos\omega_1,\; \sqrt{e}\sin\omega_1,\; \phi_p,\; \ln a_0,\; \cos i,\; \Omega,\; \ln K_{1,\mathrm{RV}},\; \ln\sigma_{\rm jit}\right)
\end{equation}
using \texttt{emcee} \citep{ForemanMackey2013} with a mixture of 70\% Differential Evolution (\texttt{DEMove}) and 30\% snooker (\texttt{DESnookerMove}) proposals across 32 walkers (1600--3000 steps; 600--1200 burn-in). At every likelihood evaluation, the five linear astrometric parameters $\hat{\boldsymbol{\theta}}_5$ and systemic velocity $\hat{\gamma}$ are analytically profiled out via weighted least squares, and the residuals are scored under robust Student-$t$ log-likelihoods ($\nu_{\rm ast} = 4$ for astrometry; $\nu_{\rm RV} = 6$ for RVS with effective uncertainty $\sigma_{{\rm RV,eff},j} = \sqrt{\sigma_{{\rm RV},j}^2 + \sigma_{\rm jit}^2}$):
\begin{equation}
\ln\mathcal{L}(\boldsymbol{\Theta}) = -\sum_{k=1}^{N_{\rm ast}}\left[\ln\sigma_k + \frac{\nu_{\rm ast}+1}{2}\ln\!\left(1 + \frac{r_{{\rm ast},k}^2}{\nu_{\rm ast}\sigma_k^2}\right)\right]
- \sum_{j=1}^{N_{\rm RV}}\left[\ln\sigma_{{\rm RV,eff},j} + \frac{\nu_{\rm RV}+1}{2}\ln\!\left(1 + \frac{r_{{\rm RV},j}^2}{\nu_{\rm RV}\sigma_{{\rm RV,eff},j}^2}\right)\right] - \frac{\sigma_{\rm jit}^2}{2(15\,\mathrm{km\,s}^{-1})^2}.
\end{equation}
Heavy-tailed Student-$t$ likelihoods make the joint inference naturally immune to isolated single-transit astrometric glitches or RVS cross-correlation outliers without ad-hoc manual deletion. Synthetic unit tests (\texttt{tests/test\_joint\_mcmc.py}) confirm that initializing the sampler at the wrong $180^\circ$-flipped $(\omega_1+\pi, \Omega+\pi)$ branch still recovers the true $(\omega_1, \Omega)$, inclination, $K_{1,\mathrm{RV}}$, and $a_0/a_1 \approx 1.0$.

\subsection{Dilution-Free Dynamical Mass and Photocenter Dilution Diagnostic}
Because $a_0$ (photocenter semi-major axis) and $K_{1,\mathrm{RV}}$ (true spectroscopic semi-amplitude of the primary) are inferred separately, every posterior draw directly yields:
\begin{equation}
\frac{M_{2,\mathrm{dyn}}^3}{(M_1 + M_{2,\mathrm{dyn}})^2} = \frac{f(M)}{\sin^3 i} = \frac{1.036149\times 10^{-7}\, P_{\rm d}\, K_{1,\mathrm{RV}}^3 (1-e^2)^{3/2}}{\sin^3 i}, \qquad \frac{a_0}{a_1} = \frac{K_{1,\mathrm{ast}}(a_0, \varpi, P, e, i)}{K_{1,\mathrm{RV}}},
\end{equation}
where $M_1$ is drawn from NASA TICv8 \citep{Stassun2019} (or Gaia photometry where TIC mass is absent) with a conservative $\ge 12\%$ uncertainty floor, and parallax $\varpi$ is propagated with its catalog uncertainty. A dark companion (planet, brown dwarf, cool white dwarf, neutron star, or black hole) exhibits $a_0/a_1 \approx 1$, whereas a luminous main-sequence companion with flux ratio $\ell = F_2/F_1$ and mass ratio $q = M_2/M_1$ suppresses the photocenter via $a_0/a_1 = 1 - \frac{\ell(1+q)}{q(1+\ell)} < 0.5$.

% ==============================================================================
\section{Multi-Archive Novelty Audit and NASA TESS Verification}
\label{sec:novelty}
% ==============================================================================
Every target in our Top 15 catalog passed a multi-tier novelty and contamination audit:
\begin{enumerate}
  \item \textbf{ESA Gaia DR4 Supplementary NSS Audit:} Cross-matching against \texttt{NssTwoBodyOrbit}, \texttt{NssTwoBodyOrbitSupp}, \texttt{NssMultipleOrbits}, \texttt{NssMultipleOrbitsSupp}, \texttt{GaiaExoplanetCandidates}, and \texttt{BhTwoBodyOrbit} yields \textbf{0 / 15} orbital matches. Exactly \textbf{5 / 15} targets (\texttt{1754431094594534784}, \texttt{1563629607712730496}, \texttt{515698789120355328}, \texttt{1753652880881788928}, and \texttt{315779670777808896}) appear solely in \texttt{NssAccelerationAstro}, while \textbf{10 / 15} are absent from all DR4 astrometric NSS tables.
  \item \textbf{Gaia DR3 \texttt{I/357} Audit (Harvard CfA VizieR):} All 17 Gaia DR3 NSS tables were queried individually per source ID via \texttt{vizier.cfa.harvard.edu/viz-bin/asu-tsv}, verified with built-in positive control DR3~3163997167381537152. Three prior DR3 astrometric orbits (\texttt{1051398205831655808}, \texttt{420563408085902208}, \texttt{691508705528340608}) were permanently excluded. Among the final 15 targets, \textbf{0 / 15} have a DR3 astrometric orbit (only \texttt{1263491490568880896} had a DR3 7-parameter acceleration term).
  \item \textbf{Harvard CfA SIMBAD \& Visual Audit Exclusions:} Five targets resolve in SIMBAD solely as ordinary Tycho/BD stars with no published orbits; 10 are unlisted. Four additional candidates from initial runs (\texttt{11567107138154752}, \texttt{55320901055251712}, \texttt{1790290253287663360}, \texttt{1250169120491310720}) were manually excluded during visual inspection due to isolated RV outliers, photocenter-diluted impostor signatures, or naked-eye saturation ($G=4.45$).
  \item \textbf{Independent NASA TESS Light-Curve Audit:} Using zero-disk light-curve streaming \citep{Ricker2015}, we inspected TESS photometry for dark compact candidates with public light curves:
  \begin{itemize}
    \item \textbf{Gaia DR4~152172757177972864 (TIC~268080535):} 4 TESS sectors (43, 44, 70, 71; 24,128 epochs), RMS scatter $3222$\,ppm; completely quiet including across a covered orbital conjunction ($\mathrm{BTJD}\,3213.6$, 1,630 epochs within $\pm 2$\,d).
    \item \textbf{Gaia DR4~121928387753553152 (TIC~34888491):} 8 TESS sectors (18, 42--44, 58, 70--71, 85; 46,652 epochs), 3 covered conjunctions quiet. Visual inspection confirmed that a $-27\sigma$ drift in Sector~71 raw \texttt{SAP\_FLUX} was an Earthshine background artifact while detrended \texttt{KSPSAP\_FLUX} sectors are flat, ruling out a bright short-period eclipsing inner binary.
  \end{itemize}
\end{enumerate}

% ==============================================================================
\section{Simultaneous Joint 3D Orbital Catalog and Highlighted Systems}
\label{sec:results}
% ==============================================================================
Tables~\ref{tab:master} and~\ref{tab:supplementary} report the complete simultaneous joint MCMC posteriors, coordinates, cross-identifications, and convergence diagnostics for all 15 systems. Convergence was verified via circular-wrapped split-$\hat{R}$ and effective sample size (ESS): 14 of 15 targets achieved $\hat{R} \in [1.026, 1.094]$ and $\mathrm{ESS} \in [740, 1717]$.

\begin{landscape}
\begin{table}[p]
\centering
\scriptsize
\caption{Master catalog of simultaneous joint astrometry + RVS 3D Keplerian orbital posteriors for all 15 verified-novel Gaia DR4 systems (\texttt{catalog\_joint\_3d\_orbits.csv}). Medians and 16th--84th percentile credible intervals are reported.}
\label{tab:master}
\begin{tabular}{@{}r l c r c c c c c c c c c c l@{}}
\toprule
\# & Gaia DR4 Source ID & $G$ & $d$ & $M_1$ & $N_{\rm ast}/N_{\rm RV}$ & $P$ & $e$ & $a_0$ & $i$ & $K_{1,\rm RV}$ & $M_{2,\rm dyn}$ & $a_0/a_1$ & $\hat{R}$ & Class \\
 & & (mag) & (pc) & ($M_\odot$) & & (d) & & (mas) & (deg) & (km\,s$^{-1}$) & & & & \\
\midrule
__MASTER_TABLE_BODY__
\bottomrule
\end{tabular}
\vspace{0.4em}
\begin{minipage}{\linewidth}
\footnotesize
\emph{Notes:} $^a$Present only in Gaia DR4 \texttt{NssAccelerationAstro} (absent from all orbital catalogs). $^b$Independent NASA TESS detrended light curve verified flat (no short-period eclipsing triple). $^c$Near-circular orbit ($e=0.019$); slow circular-phase $\omega_1$ mixing yields $\hat{R}=1.333$ ($\mathrm{ESS}=582$). $^d$Sparse RVS sampling ($N_{\rm RV} \le 8$), producing broad dynamical mass credible intervals.
\end{minipage}
\end{table}
\end{landscape}

\begin{table}[H]
\centering
\scriptsize
\caption{Supplementary orbital angles, astrometric/jitter diagnostics, and archival cross-identifications.}
\label{tab:supplementary}
\begin{tabular}{@{}l rr r r r r c l l l@{}}
\toprule
Gaia DR4 Source ID & RA ($^\circ$) & Dec ($^\circ$) & $\omega_1$ ($^\circ$) & $\Omega$ ($^\circ$) & $K_{1,\rm ast}$ & $\sigma_{\rm jit}$ & $r_{\rm ast}$ & TIC ID & SIMBAD ID & DR4 / DR3 NSS \\
\midrule
__SUPP_TABLE_BODY__
\bottomrule
\end{tabular}
\end{table}

\subsection{Four Dark-Consistent Compact Companion Candidates ($1.38$--$1.62\,M_\odot$)}
Four systems exhibit dynamical companion masses near or above the Chandrasekhar limit ($1.4\,M_\odot$) paired with photocenter dilution ratios consistent with dark companions ($a_0/a_1 = 0.76$--$0.92$) and well-sampled astrometry + RVS ($N_{\rm RV} = 22$--$34$):
\begin{itemize}
  \item \textbf{Gaia DR4~224549037792719616} (Figure~\ref{fig:highlight_compact}, left/top): $P = 312.8 \pm 1.0$\,d, $e = 0.59 \pm 0.09$, $i = 58.4^\circ \pm 2.6^\circ$, $K_{1,\rm RV} = 27.2 \pm 3.7$\,km\,s$^{-1}$, $M_{2,\rm dyn} = 1.56^{+0.31}_{-0.30}\,M_\odot$, $a_0/a_1 = 0.83 \pm 0.13$ ($\hat{R} = 1.094$, $r_{\rm ast} = 0.99$). Its joint corner plot (Figure~\ref{fig:corner_224549}) demonstrates tight, unimodal posteriors across all six physical diagnostics.
  \item \textbf{Gaia DR4~152172757177972864}: $P = 1193.7 \pm 20.5$\,d, $e = 0.49 \pm 0.03$, $i = 78.3^\circ \pm 0.4^\circ$, $M_{2,\rm dyn} = 1.38^{+0.35}_{-0.28}\,M_\odot$, $a_0/a_1 = 0.82 \pm 0.09$ ($\hat{R} = 1.028$, $r_{\rm ast} = 1.00$, 4 TESS sectors flat).
  \item \textbf{Gaia DR4~121928387753553152}: $P = 250.2 \pm 0.4$\,d, $e = 0.29 \pm 0.08$, $i = 118.3^\circ \pm 2.0^\circ$, $M_{2,\rm dyn} = 1.42^{+0.58}_{-0.47}\,M_\odot$, $a_0/a_1 = 0.92 \pm 0.20$ ($\hat{R} = 1.048$, detrended TESS flat).
  \item \textbf{Gaia DR4~1088876468413417984}: $P = 231.8 \pm 0.5$\,d, $e = 0.19 \pm 0.07$, $i = 50.5^\circ \pm 3.1^\circ$, $M_{2,\rm dyn} = 1.62^{+0.72}_{-0.47}\,M_\odot$, $a_0/a_1 = 0.76 \pm 0.16$ ($\hat{R} = 1.035$).
\end{itemize}

\begin{figure}[H]
\centering
\includegraphics[width=0.96\textwidth]{figures/224549037792719616_joint_fit.png}\\[0.6em]
\includegraphics[width=0.96\textwidth]{figures/152172757177972864_joint_fit.png}
\caption{Flagship dark-consistent compact companion candidates Gaia DR4~224549037792719616 ($M_{2,\rm dyn} = 1.56^{+0.31}_{-0.30}\,M_\odot$, $a_0/a_1 = 0.83$) and Gaia DR4~152172757177972864 ($M_{2,\rm dyn} = 1.38^{+0.35}_{-0.28}\,M_\odot$, $a_0/a_1 = 0.82$, 4 TESS sectors flat). Panels show (a) along-scan astrometry 1:1 agreement, (b) simultaneous phase-folded RVS curve with $1\sigma$ MCMC credible band, and (c) collapse of astrometric normalized residuals relative to the single-star null.}
\label{fig:highlight_compact}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.72\textwidth]{figures/224549037792719616_joint_corner.png}
\caption{Simultaneous joint Bayesian posterior corner plot for Gaia DR4~224549037792719616 ($\hat{R} = 1.094$, $\mathrm{ESS} = 740$), illustrating unimodal constraints on orbital period, eccentricity, 3D inclination, spectroscopic $K_{1,\rm RV}$, dilution-free $M_{2,\rm dyn}$, and photocenter dilution $a_0/a_1$.}
\label{fig:corner_224549}
\end{figure}

\subsection{Two Dark-Consistent 3D Brown Dwarf Candidates and VLM Boundary}
Two bright, nearby systems yield true 3D substellar masses with dark-consistent photocenter ratios (Figure~\ref{fig:highlight_bd}):
\begin{itemize}
  \item \textbf{Gaia DR4~315779670777808896 (TYC~2296-1012-1, $G=11.14$, $d=198$\,pc):} Highly eccentric ($e = 0.82 \pm 0.04$) 486.3-day orbit with $i = 54.3^\circ \pm 4.6^\circ$, $M_{2,\rm dyn} = 61.5^{+13.8}_{-13.9}\,M_{\rm J}$, and textbook zero dilution $a_0/a_1 = 1.04 \pm 0.23$ ($\hat{R} = 1.076$).
  \item \textbf{Gaia DR4~1362692311548464256 (BD+46~2338, $G=9.48$, 11 TESS observations):} Short-period ($P = 79.49 \pm 0.13$\,d, $e = 0.60 \pm 0.08$) orbit at $i = 34.6^\circ \pm 11.8^\circ$ yielding $M_{2,\rm dyn} = 45.8^{+24.0}_{-11.5}\,M_{\rm J}$ ($\hat{R} = 1.063$).
  \item \textbf{Gaia DR4~1563629607712730496 (TYC~3850-577-1, $G=9.66$):} While astrometry alone suggested $\sim 47\,M_{\rm J}$, the simultaneous joint MCMC increases the eccentricity to $e = 0.90$ and places the companion cleanly at the hydrogen-burning boundary ($M_{2,\rm dyn} = 0.10 \pm 0.02\,M_\odot$, $a_0/a_1 = 0.55$).
\end{itemize}

\begin{figure}[H]
\centering
\includegraphics[width=0.96\textwidth]{figures/315779670777808896_joint_fit.png}\\[0.6em]
\includegraphics[width=0.96\textwidth]{figures/1362692311548464256_joint_fit.png}
\caption{Simultaneous joint 3D brown dwarf candidates Gaia DR4~315779670777808896 ($61.5^{+13.8}_{-13.9}\,M_{\rm J}$, $a_0/a_1 = 1.04$) and bright BD+46~2338 = Gaia DR4~1362692311548464256 ($G=9.48$, $45.8^{+24.0}_{-11.5}\,M_{\rm J}$).}
\label{fig:highlight_bd}
\end{figure}

\subsection{White Dwarf Candidates, Edge-On Binary, and Photocenter-Diluted Binaries}
Three additional dark-consistent systems merit targeted follow-up: \textbf{Gaia DR4~515698789120355328} (TYC~4055-1452-1, 190 astrometric transits, 77 RVS spectra, GALEX UV excess, $M_{2,\rm dyn} = 0.18^{+0.13}_{-0.06}\,M_\odot$, low-mass white dwarf candidate), \textbf{Gaia DR4~1263491490568880896} (near-circular 1700-day massive dark white dwarf candidate, $M_{2,\rm dyn} = 0.83^{+0.50}_{-0.35}\,M_\odot$, $r_{\rm ast}=1.00$), and \textbf{Gaia DR4~1102758455550081920} (159 transits, $r_{\rm ast}=1.00$, edge-on $i = 87.6^\circ \pm 0.8^\circ$, $a_0/a_1 = 0.92$).

Crucially, five targets (\texttt{1754431094594534784}, \texttt{455164661051842560}, \texttt{419167818594805376}, \texttt{1612724146219139712}, and \texttt{1753652880881788928}) exhibit $a_0/a_1 = 0.35$--$0.48$, demonstrating significant flux contribution from a luminous secondary. We retain their complete joint orbits in the catalog as verified-novel binaries while explicitly reclassifying them as \emph{photocenter-diluted luminous binaries} rather than dark remnants.

% ==============================================================================
\section{Caveats, Recommended Follow-Up, and AI Disclosure}
% ==============================================================================
\subsection{Astrophysical Caveats and Follow-Up Strategy}
\begin{itemize}
  \item \textbf{Hierarchical Triple Degeneracy:} Gaia astrometry and single-lined RVS cannot alone distinguish a single dark $1.4$--$1.6\,M_\odot$ compact object (massive cool white dwarf or neutron star) from a tight inner binary composed of two $\sim 0.7$--$0.8\,M_\odot$ main-sequence stars (a hierarchical triple) whose combined luminosity remains modest relative to a brighter F/G primary. High-resolution optical/NIR spectroscopy (e.g., TRES, HIRES, HARPS, FIES) is essential to search for secondary absorption lines (SB2/SB3 signatures) before confirming compact-object status.
  \item \textbf{Sparse RVS Targets:} Two diluted binaries (\texttt{1612724146219139712} and \texttt{1753652880881788928}) have $N_{\rm RV} \le 8$ clean RVS epochs, leading to wide upper mass tails; their astrometric periods and inclinations remain tightly constrained.
  \item \textbf{Near-Circular Mixing:} Gaia DR4~1263491490568880896 ($e=0.019$) shows $\hat{R}=1.333$ due to circular $\omega_1$--$T_p$ degeneracy, while $P$, $i$, and $a_0$ are tightly constrained.
\end{itemize}

\subsection{AI-Assisted Development Disclosure (Google Neon)}
\label{sec:ai_disclosure}
\noindent\fcolorbox{accent!35}{calloutbg}{%
\begin{minipage}{\dimexpr\linewidth-2\fboxsep-2\fboxrule}
\small
In accordance with contemporary scientific transparency standards, the author explicitly declares the use of \textbf{Google Neon} (an AI-assisted agentic research and coding environment) during the execution of this independent spare-time project. Specifically, Google Neon assisted with:
\begin{enumerate}
  \item Software architecture and implementation of the HTTP Range Parquet streamer (\texttt{star\_finder}), Student-$t$ IRLS periodogram, simultaneous 9-parameter \texttt{emcee} joint astrometry+RVS sampler, and automated unit test suite (26 passing tests);
  \item Automated cross-matching queries against ESA Gaia DR4 supplementary NSS tables, Harvard CfA SIMBAD and VizieR (\texttt{I/357}), NASA MAST/TICv8/GALEX, and NASA TESS light curves;
  \item Publication-grade Matplotlib visualization scripts, LaTeX typesetting, and Zenodo reproducibility packaging.
\end{enumerate}
The human author (\textbf{__NAME__}) conceived the scientific goals, directed every survey and vetting decision (including independent TESS checks, Harvard mirror verification, blind calibration, visual inspection of diagnostic plots, exclusion of false positives/outliers, and honest reclassification of photocenter-diluted binaries), and assumes full responsibility for the scientific accuracy and integrity of all published data, code, and text.
\end{minipage}%
}

% ==============================================================================
\section*{Acknowledgments and Data Availability}
% ==============================================================================
__GAIA_ACK__

This research made use of the Harvard CfA SIMBAD and VizieR mirrors (\url{https://simbad.harvard.edu/}, \url{https://vizier.cfa.harvard.edu/}), the Mikulski Archive for Space Telescopes (MAST) hosting NASA TESS, TICv8, and GALEX data, and open-source Python scientific libraries (\texttt{NumPy}, \texttt{SciPy}, \texttt{Pandas}, \texttt{Matplotlib}, \texttt{emcee}, \texttt{Astropy}). As disclosed in Section~\ref{sec:ai_disclosure}, software engineering, modeling scripts, and manuscript preparation benefited from AI assistance via \textbf{Google Neon}.

All source code is openly available at \url{__REPO_URL__}. Complete machine-readable catalogs (\texttt{catalog\_joint\_3d\_orbits.csv}, \texttt{catalog\_joint\_3d\_orbits.json}, \texttt{catalog\_broader\_survey\_validated\_3d.csv}, \texttt{catalog\_blind\_calibration\_80s.csv}), all 30 astrometry and RVS epoch CSV tables, SHA-256 checksums, and all high-resolution figures are permanently archived on Zenodo (\texttt{[ZENODO\_DOI\_PLACEHOLDER]}).

\bibliographystyle{plainnat}
\bibliography{references}

% ==============================================================================
\clearpage
\appendix
\section{Complete Atlas of Simultaneous Joint 3D Orbital Fits (All 15 Targets)}
% ==============================================================================
__APPENDIX_FITS__

% ==============================================================================
\section{Complete Atlas of Joint Bayesian MCMC Corner Plots (All 15 Targets)}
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
        .replace("__N_BLIND__", str(counts.get("blind_80s", 7)))
        .replace("__N_BROADER__", str(counts.get("broader_unique_total", 65)))
        .replace("__BLIND_TABLE_BODY__", blind_table_body)
        .replace("__MASTER_TABLE_BODY__", master_table_body)
        .replace("__SUPP_TABLE_BODY__", supp_table_body)
        .replace("__GAIA_ACK__", GAIA_DR4_ACKNOWLEDGMENT)
        .replace("__APPENDIX_FITS__", appendix_fits_tex)
        .replace("__APPENDIX_CORNERS__", appendix_corners_tex)
    )

    ov_dir = out_dir / "overleaf_report"
    ov_dir.mkdir(parents=True, exist_ok=True)
    main_path = ov_dir / "main.tex"
    bib_path = ov_dir / "references.bib"
    main_path.write_text(main_tex, encoding="utf-8")
    bib_path.write_text(_shared_bibtex(), encoding="utf-8")
    return main_path, bib_path


def verify_overleaf_latex(main_tex_path: Path, bib_path: Path, fig_root: Path) -> None:
    """Deterministic static Overleaf pre-flight checker: verifies balanced environments,
    balanced braces, every referenced figure file exists, every citation key exists in
    references.bib, and zero custom .cls/.bst dependencies."""
    tex = main_tex_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")
    errors: list[str] = []

    # 1. Check standard documentclass
    if r"\documentclass[11pt,a4paper]{article}" not in tex:
        errors.append("Expected standard article documentclass for Overleaf compatibility.")

    # 2. Check balanced \begin{env} / \end{env}
    stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            if not stack or stack[-1] != env:
                errors.append(f"Mismatched \\end{{{env}}} (open stack: {stack[-3:]})")
            else:
                stack.pop()
    if stack:
        errors.append(f"Unclosed environments: {stack}")

    # 3. Check every \includegraphics{...} exists
    imgs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    for rel in imgs:
        p = fig_root / rel
        if not p.exists():
            errors.append(f"Missing included graphic: {rel} (looked at {p})")

    # 4. Check every citation key exists in references.bib
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+)", bib))
    for m in re.finditer(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex):
        for key in [k.strip() for k in m.group(1).split(",")]:
            if key not in bib_keys:
                errors.append(f"Missing BibTeX key: {key}")

    # 5. Check all \ref{...} match a \label{...}
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    for ref in re.findall(r"\\ref\{([^}]+)\}", tex):
        if ref not in labels:
            errors.append(f"Unresolved \\ref{{{ref}}}")

    # 6. Check for unescaped underscores in text mode (outside math, \url, \href first arg, \includegraphics, \label, \ref, \cite)
    cleaned = re.sub(r"(?<!\\)%.*$", "", tex, flags=re.MULTILINE)
    cleaned = re.sub(r"\\begin\{equation\*?\}.*?\\end\{equation\*?\}", " ", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"\$[^$]*\$", " ", cleaned)
    cleaned = re.sub(r"\\(url|includegraphics|label|ref|cite[a-z]*\*?)(?:\[[^\]]*\])*\{[^}]*\}", " ", cleaned)
    cleaned = re.sub(r"\\href\{[^}]*\}", " ", cleaned)
    bad_underscores = [
        (idx, ln.strip())
        for idx, ln in enumerate(cleaned.splitlines(), 1)
        if re.search(r"(?<!\\)_", ln)
    ]
    for ln_no, snippet in bad_underscores:
        errors.append(f"Unescaped underscore outside math/url on line {ln_no}: {snippet[:90]}")

    # 7. Check Google Neon disclosure & zero NTNU leak
    if "Google Neon" not in tex:
        errors.append("Missing Google Neon AI-assistance disclosure in main.tex")
    if re.search(r"\bNTNU\b", tex, flags=re.IGNORECASE):
        errors.append("Privacy violation: institutional name found in main.tex")

    if errors:
        for e in errors:
            print(f"  [OVERLEAF CHECK ERROR] {e}")
        raise SystemExit(1)

    print(
        f"OVERLEAF PRE-FLIGHT PASS: 0 errors | {len(imgs)} embedded figures verified | "
        f"{len(bib_keys)} BibTeX keys verified | {len(labels)} labels verified | Google Neon declared"
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_all_archives(
    out_dir: Path,
    tex_rnaas: Path,
    bib_rnaas: Path,
    main_ov: Path,
    bib_ov: Path,
    broader_csv: Path,
    blind_csv: Path,
    counts: dict[str, int],
) -> tuple[Path, Path]:
    auth = load_author_profile()
    today = date.today().isoformat()
    name_parts = auth.name.strip().split()
    given = " ".join(name_parts[:-1]) if len(name_parts) > 1 else auth.name
    family = name_parts[-1] if len(name_parts) > 1 else ""

    # 1. CITATION.cff
    cff = f"""cff-version: 1.2.0
message: "If you use this catalog, Overleaf report, figures, or epoch tables, please cite this Zenodo release."
type: dataset
title: "Simultaneous Joint Astrometric and RVS 3D Orbits for 15 Uncataloged Binaries, Brown Dwarfs, and Dark Compact Candidates in ESA Gaia DR4"
version: "1.0.0"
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
  - brown dwarfs
  - compact objects
  - Bayesian MCMC
  - Overleaf
"""
    cff_path = out_dir / "CITATION.cff"
    cff_path.write_text(cff, encoding="utf-8")

    # 2. README_ZENODO.md (comprehensive + Google Neon disclosure + Overleaf instructions)
    readme = f"""# Simultaneous Joint Astrometry + RVS 3D Orbits for 15 Uncataloged Gaia DR4 Systems (v1.0.0)

**Author:** {auth.name} (ORCID: [{auth.orcid}](https://orcid.org/{auth.orcid}), {auth.affiliation})  
**Source Code:** {auth.repo_url}  
**Release Date:** {today}  
**License:** CC-BY-4.0 (data, report, figures, and manuscript); MIT (companion `star_finder` software)

---

## Overview

This comprehensive Zenodo release provides:
1. **A full, Overleaf-compilable LaTeX Technical Report & Visual Atlas** (`overleaf_report/main.tex` — also available standalone as `star_finder_gaia_dr4_overleaf_report_v1.0.zip`) using 100% standard TeX Live packages (`article`, `amsmath`, `graphicx`, `booktabs`, `natbib`, `hyperref`, `pdflscape`) so anyone can upload it directly to Overleaf and compile the complete PDF with equations, master tables, blind calibration benchmarks, and all 30 embedded figures & corner plots in one click.
2. **A lint-verified Research Notes of the AAS (RNAAS) submission manuscript** (`rnaas_manuscript/rnaas_catalog_manuscript.tex`, AASTeX v7, $\\le 1500$ words, 1 table).
3. **Complete machine-readable orbital catalogs** for:
   - The **15 flagship verified-novel Gaia DR4 systems** fit with simultaneous 9-parameter Student-$t$ astrometry + RVS `emcee` MCMC (`catalog/catalog_joint_3d_orbits.csv` and `.json`).
   - All **{counts.get('broader_unique_total', 65)} unique dual-validated 3D orbits** discovered across our 166-region Gaia DR4 survey (`catalog/catalog_broader_survey_validated_3d.csv`).
   - Our **80-region blind astrometric calibration catalog** (`catalog/catalog_blind_calibration_80s.csv`), recovering $\\zeta$ Aurigae, HD 8673 b ($12.6\\,M_{{\\rm J}}$, missed by Gaia DR4's `GaiaExoplanetCandidates`), 35 Ari, 15 Tri, and nearby M-dwarf wide-orbit candidate LSPM J0430+3601.
   - Independent **NASA TESS light-curve audit summaries** (`catalog/tess_exotic_audit.json`, `catalog/tess_joint_audit.json`).
4. **All 30 raw epoch CSVs** (`epochs/<source_id>_epoch_astrometry.csv` and `_epoch_rvs.csv`) and **all 30 high-resolution figures** (`200 dpi` joint fits + `160 dpi` MCMC corner plots) for 100% offline reproducibility.

### Scientific Highlights
- **0 / 15** flagship targets appear in Gaia DR4 orbital catalogs (`NssTwoBodyOrbit`, `NssTwoBodyOrbitSupp`, `NssMultipleOrbits`, `NssMultipleOrbitsSupp`, `GaiaExoplanetCandidates`, `BhTwoBodyOrbit`) or in any of the 17 Gaia DR3 `I/357` astrometric orbital tables (verified via Harvard CfA VizieR with positive control DR3 `3163997167381537152` and Harvard CfA SIMBAD); **5 / 15** appear only in `NssAccelerationAstro`.
- **4 Dark Compact Companion Candidates ($M_{{2,\\mathrm{{dyn}}}} = 1.38$--$1.62\\,M_\\odot$, $a_0/a_1 = 0.76$--$0.92$):** Gaia DR4 `224549037792719616`, `152172757177972864` (4 TESS sectors flat), `121928387753553152` (detrended TESS flat), and `1088876468413417984`. *Ground-based high-resolution spectroscopy is required to distinguish massive cool white dwarfs or neutron stars from tight inner main-sequence binaries (hierarchical triples).*
- **2 Substellar 3D Brown Dwarf Candidates:** Gaia DR4 `315779670777808896` ($61.5^{{+13.8}}_{{-13.9}}\\,M_{{\\rm J}}$, $a_0/a_1=1.04$) and `1362692311548464256` ($G=9.48$, $45.8^{{+24.0}}_{{-11.5}}\\,M_{{\\rm J}}$).
- **5 Photocenter-Diluted Luminous Binaries ($a_0/a_1 = 0.35$--$0.48$):** Cleanly separated and transparently flagged via the joint MCMC photocenter dilution diagnostic.

---

## Compiling the Comprehensive PDF in Overleaf (1 Click)

1. Download **`star_finder_gaia_dr4_overleaf_report_v1.0.zip`** (or zip the `overleaf_report/` folder from the master archive).
2. In Overleaf, click **New Project -> Upload Project** and select the `.zip` file.
3. Click **Recompile** (`pdfLaTeX`, default compiler) — zero extra `.cls` or `.bst` files are needed!

---

## AI-Assisted Development Disclosure (Google Neon)

{AI_DISCLOSURE_SHORT} Specifically, **Google Neon** assisted with software engineering of the HTTP Range Parquet streamer, simultaneous Bayesian MCMC implementation, archival cross-matching automation, publication visualization scripts, and LaTeX typesetting.

---

## Acknowledgments

{GAIA_DR4_ACKNOWLEDGMENT}
"""
    readme_path = out_dir / "README_ZENODO.md"
    readme_path.write_text(readme, encoding="utf-8")

    # 3. Build standalone 1-click Overleaf ZIP (main.tex + references.bib + figures/*.png at root)
    overleaf_zip = out_dir / "star_finder_gaia_dr4_overleaf_report_v1.0.zip"
    with zipfile.ZipFile(overleaf_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(main_ov, arcname="main.tex")
        zf.write(bib_ov, arcname="references.bib")
        for sid in ORDERED_SIDS:
            zf.write(out_dir / "figures" / f"{sid}_joint_fit.png", arcname=f"figures/{sid}_joint_fit.png")
            zf.write(out_dir / "figures" / f"{sid}_joint_corner.png", arcname=f"figures/{sid}_joint_corner.png")

    # 4. Build comprehensive Master Zenodo Deposit Archive
    entries: list[tuple[Path, str]] = [
        (main_ov, "overleaf_report/main.tex"),
        (bib_ov, "overleaf_report/references.bib"),
        (tex_rnaas, "rnaas_manuscript/rnaas_catalog_manuscript.tex"),
        (bib_rnaas, "rnaas_manuscript/references.bib"),
        (out_dir / "catalog_joint_3d_orbits.csv", "catalog/catalog_joint_3d_orbits.csv"),
        (out_dir / "catalog_joint_3d_orbits.json", "catalog/catalog_joint_3d_orbits.json"),
        (broader_csv, "catalog/catalog_broader_survey_validated_3d.csv"),
        (blind_csv, "catalog/catalog_blind_calibration_80s.csv"),
        (cff_path, "CITATION.cff"),
        (readme_path, "README_ZENODO.md"),
    ]
    tess_exotic = Path("runs/dr4_exotic_hunt_40s/tess_verification/exotic_tess_audit.json")
    tess_joint = Path("runs/dr4_joint_3d_hunt/tess_verification/tess_audit_summary.json")
    if tess_exotic.exists():
        entries.append((tess_exotic, "catalog/tess_exotic_audit.json"))
    if tess_joint.exists():
        entries.append((tess_joint, "catalog/tess_joint_audit.json"))

    for sid in ORDERED_SIDS:
        fit_png = out_dir / "figures" / f"{sid}_joint_fit.png"
        cor_png = out_dir / "figures" / f"{sid}_joint_corner.png"
        ast_csv = out_dir / "epochs" / f"{sid}_epoch_astrometry.csv"
        rvs_csv = out_dir / "epochs" / f"{sid}_epoch_rvs.csv"
        entries.extend([
            (fit_png, f"overleaf_report/figures/{sid}_joint_fit.png"),
            (cor_png, f"overleaf_report/figures/{sid}_joint_corner.png"),
            (ast_csv, f"epochs/{sid}_epoch_astrometry.csv"),
            (rvs_csv, f"epochs/{sid}_epoch_rvs.csv"),
        ])

    sha_lines = [f"{_sha256(src)}  {arc}" for src, arc in entries]
    sha_path = out_dir / "SHA256SUMS.txt"
    sha_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    entries.append((sha_path, "SHA256SUMS.txt"))

    zenodo_zip = out_dir / "star_finder_gaia_dr4_joint_3d_orbits_v1.0.zip"
    with zipfile.ZipFile(zenodo_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arc in entries:
            zf.write(src, arcname=arc)

    # 5. Updated Turnkey ZENODO_METADATA_COPY_PASTE.md
    zen_mb = zenodo_zip.stat().st_size / (1024 * 1024)
    ov_mb = overleaf_zip.stat().st_size / (1024 * 1024)
    meta_md = f"""# Turnkey Zenodo + Overleaf Upload Guide & Copy-Paste Metadata

Follow these steps to compile your PDF in Overleaf and mint a permanent citable DOI on Zenodo.

---

## Step 1: Compile the Full Technical Report PDF in Overleaf (1 Minute)

1. Go to **https://www.overleaf.com/** -> **New Project** -> **Upload Project**.
2. Upload **`runs/zenodo_upload_ready/star_finder_gaia_dr4_overleaf_report_v1.0.zip`** ({ov_mb:.2f} MB).
3. Click **Recompile** (`pdfLaTeX`) — it uses 100% standard Overleaf packages (`article`, `amsmath`, `graphicx`, `booktabs`, `natbib`, `pdflscape`) and compiles immediately into the full ~25-page Technical Report + Visual Atlas of all 15 simultaneous joint fits and corner plots!
4. *(Tip)* After you reserve your Zenodo DOI in Step 2, replace `[ZENODO_DOI_PLACEHOLDER]` in `main.tex`, recompile, and download **`Gaia_DR4_Joint_3D_Orbits_Report_v1.0.pdf`** to upload directly onto Zenodo so Zenodo renders the PDF inline in every visitor's browser!

---

## Step 2: Upload Files on Zenodo

1. Go to **https://zenodo.org/uploads/new** and click **"Reserve DOI"** right away to obtain your permanent `10.5281/zenodo.XXXXXXX` DOI.
2. Upload these files from `runs/zenodo_upload_ready/`:
   - **`Gaia_DR4_Joint_3D_Orbits_Report_v1.0.pdf`** *(downloaded from Overleaf in Step 1 — gives visitors instant in-browser PDF preview!)*
   - **`star_finder_gaia_dr4_joint_3d_orbits_v1.0.zip`** ({zen_mb:.2f} MB — complete self-contained dataset: Overleaf source + 30 figures, RNAAS LaTeX manuscript, Top-15 simultaneous joint MCMC catalogs, broader {counts.get('broader_unique_total', 65)}-star survey catalog, 80-sector blind calibration catalog, TESS audit JSONs, all 30 astrometry+RVS epoch CSVs, `CITATION.cff`, `README_ZENODO.md`, `SHA256SUMS.txt`)
   - **`catalog_joint_3d_orbits.csv`** *(standalone upload for instant Zenodo table preview)*
   - **`README_ZENODO.md`** *(standalone upload for quick reading)*

---

## Step 3: Copy-Paste Exact Zenodo Metadata Fields

- **Resource type:** `Dataset` *(or `Publication -> Technical note` if you highlight the PDF first; `Dataset` is ideal when bundling the full CSVs, epochs, and report)*
- **Title:**
  ```
  Simultaneous Joint Astrometric and RVS 3D Orbits for 15 Uncataloged Binaries, Brown Dwarfs, and Dark Compact Candidates in ESA Gaia DR4
  ```
- **Publication date:** `{today}`
- **Creators:**
  - **Family name:** `{family}`
  - **Given name:** `{given}`
  - **ORCID:** `{auth.orcid}`
  - **Affiliation:** `{auth.affiliation}`  *(Independent — no institutional affiliation)*
- **Version:** `1.0.0`
- **License:** `Creative Commons Attribution 4.0 International (CC-BY-4.0)`

- **Description (copy-paste as-is):**
  ```markdown
  This comprehensive data release and accompanying Overleaf-compilable Technical Report present simultaneous joint astrometric and radial-velocity (RVS) 3D Keplerian orbital posteriors, publication-grade diagnostic figures (200 dpi), Bayesian MCMC corner plots (160 dpi), and raw epoch astrometry + RVS CSV tables for 15 verified-novel ESA Gaia Data Release 4 (DR4) systems discovered with the open-source `star_finder` streaming pipeline across 166 sky regions, together with our broader validated 3D catalog ({counts.get('broader_unique_total', 65)} unique orbits) and an independent 80-region blind astrometric calibration catalog (recovering Zeta Aurigae and HD 8673 b).

  None of the 15 flagship targets appear in Gaia DR4 orbital catalogs (`NssTwoBodyOrbit`, `NssTwoBodyOrbitSupp`, `NssMultipleOrbits`, `NssMultipleOrbitsSupp`, `GaiaExoplanetCandidates`, or `BhTwoBodyOrbit`) or in any of the 17 Gaia DR3 `I/357` astrometric orbital tables (verified via Harvard CfA VizieR with positive control DR3 3163997167381537152 and Harvard CfA SIMBAD); five appear only in `NssAccelerationAstro`.

  Each flagship orbit was fit with a 9-parameter simultaneous Student-t Bayesian MCMC (`emcee`, differential-evolution moves) coupling along-scan epoch astrometry (nu=4) and RVS radial velocities (nu=6 with additive RV jitter), uniquely breaking the 180-degree astrometric node degeneracy and simultaneously measuring dilution-free dynamical companion masses (M2_dyn) and photocenter dilution ratios (a0/a1).

  Highlights:
  - 4 dark-consistent compact companion candidates (M2_dyn = 1.38–1.62 M_sun, a0/a1 = 0.76–0.92: Gaia DR4 224549037792719616, 152172757177972864, 121928387753553152, 1088876468413417984), with independent NASA TESS detrended light curves verified flat for 152172757177972864 and 121928387753553152 (ground-based high-resolution spectroscopy is required to distinguish massive cool white dwarfs or neutron stars from tight inner hierarchical triples).
  - 2 dark-consistent 3D brown dwarf candidates: Gaia DR4 315779670777808896 (61.5 +13.8/-13.9 M_Jup, a0/a1 = 1.04) and Gaia DR4 1362692311548464256 (G = 9.48, 45.8 +24.0/-11.5 M_Jup).
  - 1 massive dark white dwarf candidate (1263491490568880896), 1 UV-excess low-mass white dwarf candidate (515698789120355328), 1 undiluted edge-on binary (1102758455550081920), 1 VLM/BD-boundary eccentric system (1563629607712730496), and 5 photocenter-diluted luminous binaries (a0/a1 = 0.35–0.48) explicitly flagged via joint MCMC.

  AI-Assisted Development Disclosure: Portions of the software pipeline, statistical modeling scripts, visualization code, and manuscript drafting were developed with AI assistance from Google Neon. The author (Anders Hagen Jarmund) directed all scientific objectives, inspected all diagnostic figures and archival audits, and assumes full responsibility for the published results and data.

  Acknowledgment: {GAIA_DR4_ACKNOWLEDGMENT}
  ```

- **Keywords:**
  `Gaia DR4`, `astrometric binaries`, `radial velocity`, `brown dwarfs`, `compact objects`, `white dwarfs`, `Bayesian MCMC`, `astronomy`

- **Related Works:**
  - **Relation:** `Is derived from` / `Is supplement to`
  - **Identifier:** `{auth.repo_url}` (`Software`)

---

## Step 4: Optional RNAAS Submission

Once your Zenodo DOI is minted, replace `[ZENODO_DOI_PLACEHOLDER]` in `runs/zenodo_upload_ready/rnaas_catalog_manuscript.tex` and submit it with `references.bib` to **Research Notes of the AAS** (https://journals.aas.org/research-notes-of-the-aas/, zero publication fees).
"""
    (out_dir / "ZENODO_METADATA_COPY_PASTE.md").write_text(meta_md, encoding="utf-8")
    return overleaf_zip, zenodo_zip


def main() -> None:
    out_dir = Path("runs/zenodo_upload_ready")
    rows = json.loads((out_dir / "catalog_joint_3d_orbits.json").read_text(encoding="utf-8"))
    rows_by_id = {str(r["source_id"]): r for r in rows}

    blind_path = Path("runs/dr4_blind_exo_compact_80s/blind_discoveries_catalog.json")
    blind_recs = json.loads(blind_path.read_text(encoding="utf-8")) if blind_path.exists() else []

    broader_csv, blind_csv, counts = export_broader_survey_catalogs(out_dir)
    print(f"BROADER CATALOGS: {broader_csv.name} ({counts['broader_unique_total']} unique 3D orbits), {blind_csv.name} ({counts['blind_80s']} blind hits)")

    tex_rnaas, bib_rnaas = build_rnaas_manuscript(rows_by_id, out_dir)
    lint = lint_rnaas_manuscript(tex_rnaas, bib_rnaas)
    print(
        f"RNAAS LINT: passed={lint.passed} | total_words={lint.total_words}/1500 | "
        f"abstract_words={lint.abstract_words}/150 | tables={lint.n_tables} | figures={lint.n_figures} | gaia_ack={lint.has_gaia_acknowledgment}"
    )
    if not lint.passed:
        for err in lint.errors:
            print(f"  [LINT ERROR] {err}")
        raise SystemExit(1)

    main_ov, bib_ov = build_overleaf_comprehensive_report(rows_by_id, blind_recs, counts, out_dir)
    verify_overleaf_latex(main_ov, bib_ov, out_dir)

    overleaf_zip, zenodo_zip = build_all_archives(
        out_dir, tex_rnaas, bib_rnaas, main_ov, bib_ov, broader_csv, blind_csv, counts
    )
    with zipfile.ZipFile(overleaf_zip, "r") as zf:
        n_ov = len(zf.namelist())
    with zipfile.ZipFile(zenodo_zip, "r") as zf:
        n_zen = len(zf.namelist())
    print(f"OVERLEAF 1-CLICK ZIP: {overleaf_zip} ({overleaf_zip.stat().st_size / 1048576:.2f} MB, {n_ov} files)")
    print(f"ZENODO MASTER ZIP:    {zenodo_zip} ({zenodo_zip.stat().st_size / 1048576:.2f} MB, {n_zen} files)")


if __name__ == "__main__":
    main()
