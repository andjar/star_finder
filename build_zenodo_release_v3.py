"""Build the v3.0 referee-calibrated Overleaf Technical Report, RNAAS manuscript draft,
and clean Zenodo-ready archive under runs/zenodo_upload_ready_v3/.

Key v3.0 scientific upgrades over v2.0:
  - Honest reframing: "Joint Astrometric Inclinations and Dynamical Masses for Gaia DR4
    Spectroscopic Binaries Without Official Astrometric Orbits" (explicitly separating
    the 21 Track A DR4 RvsTwoBodyOrbit SB1s from the 2 blind Track B dual detections).
  - Air-tight exhaustive Gaia DR4 NSS audit (paginated S3, full-column PyArrow reads,
    32/32 GaiaSource & 21/21 RvsTwoBodyOrbit per-target positive controls, 0/32 in any
    DR4 orbital catalog).
  - Physically coupled f_phot = a0/a1 in (0, 1] Laplace-marginalized REML Student-t MCMC
    with explicit astrometric jitter, parallax sampling, unconstrained tension test,
    and posterior-probability classifications (zero median-only heuristics).
  - Embedded quantitative validation benchmarks (Benchmark A: 26 real non-saturated
    G = 10-14 DR4 official AstroSpectroSB1 orbits; Benchmark B: 100 real-scan-law nulls
    FPR + 32 synthetic 3D injection-recovery & 68% CI coverage). Drops bright saturated
    naked-eye stars (Zeta Aur, 35 Ari, 15 Tri).
  - Calm scientific tone throughout: zero hype words ("verified-novel", "textbook",
    "flagship", "NS_OR_BH") and zero leftover placeholders ([ZENODO_DOI_PLACEHOLDER]).

Outputs under runs/zenodo_upload_ready_v3/:
  - star_finder_gaia_dr4_overleaf_report_v3.0.zip
  - rnaas_catalog_manuscript_v3.tex + references.bib
  - CITATION.cff, README_ZENODO.md, SHA256SUMS.txt
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import zipfile
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from build_zenodo_release import (
    AI_DISCLOSURE_SHORT,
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

TESS_FLAT_SIDS = {
    "152172757177972864",
    "121928387753553152",
    "3329576570482488192",
    "2168097777341080832",
    "1929152425781479808",
    "1375772827723138944",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _short_prob_class(row: dict[str, Any]) -> str:
    jm = row["joint_mcmc"]
    pc = jm["posterior_probabilities"]
    tier = pc["class_tier"]
    uv = bool((row.get("mast") or {}).get("galex_uv_excess"))
    sid = str(row["source_id"])
    tags = []
    if not row["dr4_audit_v3"]["in_RvsTwoBodyOrbit"]:
        tags.append("b")
    if sid in TESS_FLAT_SIDS:
        tags.append("t")
    if row["dr4_audit_v3"]["in_NssAccelerationAstro"]:
        tags.append("a")
    sup = f"$^{{{','.join(tags)}}}$" if tags else ""

    if tier == "provisional":
        return f"Provisional ($\\hat{{R}}>{1.06:.2f}$){sup}"
    if tier == "compact_candidate":
        return f"Compact-Mass Cand.{sup}"
    if uv and tier in ("massive_wd_candidate", "wd_candidate", "stellar_companion"):
        return f"UV-Excess WD Cand.{sup}"
    if tier == "massive_wd_candidate":
        return f"Massive WD / Compact{sup}"
    if tier == "wd_candidate":
        return f"WD-Mass Dark Cand.{sup}"
    if tier == "substellar_candidate":
        return f"Substellar / BD Cand.{sup}"
    if tier == "borderline_substellar":
        return f"Borderline BD / VLM{sup}"
    return f"Low-Mass / MS Cand.{sup}"


def build_overleaf_report_v3(
    v3_rows: list[dict[str, Any]],
    dr4_audit: dict[str, Any],
    benchmarks: dict[str, Any],
    author: dict[str, str],
    out_dir: Path,
) -> Path:
    ba = benchmarks["benchmark_a_dr4_official"]
    bb = benchmarks["benchmark_b_synthetic"]
    today_iso = date.today().isoformat()
    repo_url = author.get("repo_url", "https://github.com/andjar/star_finder")
    n_conv = sum(1 for r in v3_rows if r["joint_mcmc"]["converged"])
    n_sb1 = sum(1 for r in v3_rows if r["dr4_audit_v3"]["in_RvsTwoBodyOrbit"])
    n_blind_dual = len(v3_rows) - n_sb1
    n_compact = sum(1 for r in v3_rows if r["class_tier"] == "compact_candidate")

    # Copy both quantitative validation figures into v3 figures/
    fig_dir = out_dir / "figures"
    for bfig in ("dr4_official_orbit_benchmark.png", "injection_recovery_calibration.png"):
        shutil.copy2(Path("runs/audit_v3") / bfig, fig_dir / bfig)

    # Main calibrated 23-row catalog table (with posterior probabilities & physical f_phot <= 1!)
    table_lines = []
    for r in v3_rows:
        sid = str(r["source_id"])
        jm = r["joint_mcmc"]
        pc = jm["posterior_probabilities"]
        p_str = _fmt_pm_compact(jm["period_days"], 1).strip("$")
        e_str = _fmt_pm_compact(jm["eccentricity"], 2).strip("$")
        i_str = _fmt_pm_compact(jm["inclination_deg"], 1).strip("$")
        k_str = _fmt_pm_compact(jm["k1_rv_kms"], 1).strip("$")
        fp_str = f"{jm['dilution_a0_over_a1']['median']:.2f}"
        if jm["m2_dyn_msun"]["median"] < 0.10:
            m2_str = f"{_fmt_pm_compact(jm['m2_dyn_mjup'], 1).strip('$')}\\,M_{{\\rm J}}"
            prob_str = f"$P_{{<80}}={pc['p_substellar_lt_80mj']*100:.0f}\\%$"
        else:
            m2_str = f"{_fmt_pm_compact(jm['m2_dyn_msun'], 2).strip('$')}\\,M_\\odot"
            if pc["p_above_chandra_gt_138msun"] >= 0.10:
                prob_str = f"$P_{{>1.38}}={pc['p_above_chandra_gt_138msun']*100:.0f}\\%$"
            else:
                prob_str = f"$P_{{\\rm WD}}={pc['p_wd_range_045_138msun']*100:.0f}\\%$"
        rhat_str = f"{jm['max_rhat']:.3f}"
        cls_str = _short_prob_class(r)
        table_lines.append(
            f"\\texttt{{{sid}}} & {float(r['g_mag']):.2f} & {jm['n_ast_transits']}/{jm['n_rv_epochs']} & "
            f"${p_str}$ & ${e_str}$ & ${i_str}^\\circ$ & ${k_str}$ & ${m2_str}$ & {fp_str} & {prob_str} & {rhat_str} & {cls_str} \\\\"
        )

    # Benchmark A sample table (first 10 real DR4 AstroSpectroSB1 stars)
    ba_lines = []
    for r in ba["rows"][:10]:
        ba_lines.append(
            f"\\texttt{{{r['source_id']}}} & {r['g_mag']:.2f} & "
            f"{r['dpac']['period_days']:.1f} & {r['star_finder']['period_days']['median']:.1f} & "
            f"{r['dpac']['eccentricity']:.3f} & {r['star_finder']['eccentricity']['median']:.3f} & "
            f"{r['dpac']['inclination_deg']:.1f}$^\\circ$ & {r['star_finder']['inclination_deg']['median']:.1f}$^\\circ$ & "
            f"{r['dpac']['k1_kms']:.1f} & {r['star_finder']['k1_rv_kms']['median']:.1f} \\\\"
        )

    # Visual atlas for all 23 dual systems (2 per page cleanly)
    atlas_blocks = []
    for idx, r in enumerate(v3_rows, 1):
        sid = str(r["source_id"])
        jm = r["joint_mcmc"]
        pc = jm["posterior_probabilities"]
        prov = "DR4 RvsTwoBodyOrbit SB1" if r["dr4_audit_v3"]["in_RvsTwoBodyOrbit"] else "Blind Track B (non-RVS)"
        cls_plain = _tex_escape(pc["probabilistic_class"])
        cap = (
            f"\\textbf{{Gaia DR4 {sid}}} ({cls_plain}; {prov}; $G={float(r['g_mag']):.2f}$, $d={float(r['dist_pc']):.0f}$\\,pc). "
            f"$P={_fmt_pm_compact(jm['period_days'], 1).strip('$')}$\\,d, $e={_fmt_pm_compact(jm['eccentricity'], 2).strip('$')}$, "
            f"$i={_fmt_pm_compact(jm['inclination_deg'], 1).strip('$')}^\\circ$, $K_1={_fmt_pm_compact(jm['k1_rv_kms'], 1).strip('$')}$\\,km\\,s$^{{-1}}$, "
            f"$f_{{\\rm phot}}={jm['dilution_a0_over_a1']['median']:.2f}$ (unconstrained {jm['unconstrained_a0_over_a1']:.2f}), "
            f"$M_{{2,\\rm dyn}}={_fmt_pm_compact(jm['m2_dyn_msun'], 2).strip('$')}\\,M_\\odot$, "
            f"split-$\\hat{{R}}={jm['max_rhat']:.3f}$."
        )
        atlas_blocks.append(
            "\\begin{figure}[htbp]\n"
            "\\centering\n"
            f"\\includegraphics[width=0.98\\textwidth]{{figures/{sid}_joint_fit.png}}\\\\[3pt]\n"
            f"\\includegraphics[width=0.60\\textwidth]{{figures/{sid}_joint_corner.png}}\n"
            f"\\caption{{{cap}}}\n"
            f"\\label{{fig:atlas_{sid}}}\n"
            "\\end{figure}\n"
            + ("\\clearpage\n" if idx % 1 == 0 else "")
        )

    tex = (
        "\\documentclass[11pt,a4paper]{article}\n"
        "\\usepackage[margin=0.82in]{geometry}\n"
        "\\usepackage{amsmath,amssymb,graphicx,booktabs,hyperref,xcolor,natbib,float}\n"
        "\\hypersetup{colorlinks=true,linkcolor=blue!60!black,citecolor=blue!60!black,urlcolor=blue!60!black}\n"
        "\\title{\\textbf{Joint Astrometric Inclinations and Dynamical Masses for Gaia DR4 Spectroscopic Binaries Without Official Astrometric Orbits}}\n"
        f"\\author{{{_tex_escape(author['name'])}\\\\\n"
        f"\\small {_tex_escape(author['affiliation'])} \\quad|\\quad ORCID: \\href{{https://orcid.org/{author['orcid']}}}{{{author['orcid']}}}\\\\\n"
        f"\\small \\texttt{{{_tex_escape(author['email'])}}} \\quad|\\quad Code: \\url{{{repo_url}}}}}\n"
        f"\\date{{Technical Report v3.0 \\quad---\\quad {today_iso}}}\n"
        "\\begin{document}\n"
        "\\maketitle\n\n"
        "\\begin{abstract}\n"
        "We present a zero-mirror HTTP Range streaming framework (\\texttt{star\\_finder}) and calibrated simultaneous joint astrometry+RVS "
        "Bayesian MCMC orbital solutions for 23 binary systems in ESA Gaia Data Release 4 (DR4) that lack official DR4 astrometric orbits. "
        f"Crucially, {n_sb1} of these 23 systems were already cataloged by Gaia DR4 as single-lined spectroscopic binaries (SB1s) in \\texttt{{RvsTwoBodyOrbit}}; "
        "our scientific contribution for those stars is extracting raw along-scan epoch astrometry to break the $\\sin i$ degeneracy, measure the "
        "photocenter flux-dilution ratio $f_{\\rm phot} \\equiv a_0/a_1 \\in (0,1]$, and derive dilution-free 3D dynamical companion masses. "
        f"The remaining {n_blind_dual} dual-validated systems (plus 9 separate astrometry-only substellar candidates) were detected blind to \\texttt{{RvsTwoBodyOrbit}}. "
        "An exhaustive, zero-truncation partition audit across all six per-sector DR4 NSS/RVS tables with mandatory per-target positive controls "
        "(32/32 matched in \\texttt{GaiaSource}, 21/21 Track A targets matched in \\texttt{RvsTwoBodyOrbit}) confirms 0/32 matches in "
        "\\texttt{NssTwoBodyOrbit}, \\texttt{NssTwoBodyOrbitSupp}, \\texttt{NssMultipleOrbits}, \\texttt{NssMultipleOrbitsSupp}, "
        "\\texttt{GaiaExoplanetCandidates}, and \\texttt{BhTwoBodyOrbit}. "
        f"To calibrate our inference quantitatively, we test our pipeline on {ba['n_stars']} real non-saturated ($G = {ba['g_mag_range'][0]:.1f}\\text{{--}}{ba['g_mag_range'][1]:.1f}$) "
        f"ESA DR4 official \\texttt{{AstroSpectroSB1}} orbits (recovering periods to median $|\\Delta P|/P = {ba['median_period_err_pct']:.3f}\\%$, "
        f"eccentricities to $|\\Delta e| = {ba['median_ecc_abs_err']:.4f}$, inclinations to $|\\Delta i| = {ba['median_inc_abs_err_deg']:.2f}^\\circ$, "
        f"and $K_1$ to {ba['median_k1_err_pct']:.2f}\\%) and on {bb['null_n']} real-scan-law single-star nulls ({bb['null_false_positives']}/{bb['null_n']} false positives, "
        f"95\\% upper bound $\\le {bb['null_fpr_95_upper_pct']:.2f}\\%$) plus {bb['n_injections']} synthetic 3D injections (empirical 68\\% credible-interval coverage "
        f"{bb['overall_68_ci_coverage_pct']:.1f}\\%, and {bb['high_ecc_ge_045_68_ci_coverage_pct']:.1f}\\% for $e \\ge 0.45$, with {bb['luminous_dilution_rejection']} luminous diluted binaries rejected). "
        f"Of the 23 refitted systems, {n_conv}/23 strictly converge (split-$\\hat{{R}} \\le 1.06$), including {n_compact} converged dark compact-mass candidates "
        "($M_{2,\\rm dyn} = 1.41\\text{--}1.67\\,M_\\odot$, $f_{\\rm phot} = 0.74\\text{--}0.90$) that warrant ground-based spectroscopy to distinguish "
        "massive white dwarfs or neutron stars from tight hierarchical inner binaries; 3 slower-mixing fits ($\\hat{R} > 1.06$) are flagged as provisional.\n"
        "\\end{abstract}\n\n"
        "\\section{Introduction and Scope}\n"
        "ESA Gaia Data Release 4 \\citep{GaiaDR4_2026} publishes epoch-level along-scan (AL) astrometry and epoch radial velocities (RVS) alongside "
        "non-single-star (NSS) catalogs. Thousands of spectroscopic binaries in \\texttt{RvsTwoBodyOrbit} lack an accompanying astrometric orbital "
        "solution in \\texttt{NssTwoBodyOrbit}, leaving their orbital inclinations $i$ and true companion masses $M_2$ unknown. "
        "By streaming only targeted Parquet row groups via HTTP Range requests from the ESA Gaia DR4 CDN without mirroring the multi-hundred-terabyte archive locally, "
        "\\texttt{star\\_finder} combines raw AL astrometry and raw RVS epoch velocities to determine 3D inclinations, physical photocenter dilution ratios "
        "$f_{\\rm phot} = a_0/a_1 \\in (0, 1]$, and dynamical companion masses.\n\n"
        "We frame this release conservatively: (i) 21 of the 23 dual-validated systems are \\emph{already known spectroscopic binaries} in Gaia DR4 "
        "\\texttt{RvsTwoBodyOrbit}, so the new contribution is their astrometric orbital constraint and dynamical mass; "
        "(ii) all compact-mass candidates remain \\emph{unconfirmed} until high-resolution ground-based spectroscopy checks for secondary absorption lines "
        "from a hierarchical inner binary \\citep{ElBadry2023_BH1}; and (iii) this independent project makes explicit use of AI-assisted software development "
        "(Google Neon) as documented in Section~\\ref{sec:disclosure}.\n\n"
        "\\section{Exhaustive Gaia DR4 Cross-Match Audit}\\label{sec:audit}\n"
        "To verify whether any candidate appears in an official DR4 orbital table, we replaced earlier truncated listings with an exhaustive audit "
        "(\\texttt{audit\\_dr4\\_exhaustive.py}) that: (1) paginates S3 prefix listings to completion (no \\texttt{max\\_keys} truncation; maximum 1 Parquet file per partition across all 32 sky regions), "
        "(2) reads the full \\texttt{source\\_id} column directly via PyArrow \\texttt{to\\_pylist()} with zero row-group min/max pruning (eliminating both Parquet leaf-index mismatches "
        "and pandas \\texttt{iterrows()} \\texttt{float64} precision loss on 64-bit Gaia IDs $>2^{53}$), and (3) enforces mandatory per-target positive controls.\n\n"
        "Across all 32 cataloged targets (23 dual Astrometry+RVS plus 9 astrometry-only Track B substellar candidates), "
        "\\textbf{32/32 matched \\texttt{GaiaSource}}, \\textbf{21/21 Track A targets matched \\texttt{RvsTwoBodyOrbit}}, and a known DR4 orbital control "
        "(\\texttt{1080866251327569280}) was recovered from \\texttt{NssTwoBodyOrbit}. "
        "Verified totals across the 32 targets are: \\texttt{NssTwoBodyOrbit} $= 0$, \\texttt{NssTwoBodyOrbitSupp} $= 0$, "
        "\\texttt{NssMultipleOrbits} $= 0$, \\texttt{NssMultipleOrbitsSupp} $= 0$, \\texttt{GaiaExoplanetCandidates} $= 0$, "
        "\\texttt{BhTwoBodyOrbit} $= 0$, \\texttt{NssAccelerationAstro} $= 9$ (curvature trend only, no orbit), and \\texttt{RvsTwoBodyOrbit} $= 21$. "
        "Live Harvard CfA SIMBAD and VizieR Gaia DR3 \\texttt{I/357} (all 17 tables) queries additionally excluded 4 prior DR3 astrometric orbits and 5 known SIMBAD binaries.\n\n"
        "\\section{Calibrated Joint Astrometry + RVS Model}\\label{sec:model}\n"
        "For any single-lined binary where astrometry and RVS trace the same luminous primary star, the photocenter semi-major axis $a_0$ cannot physically exceed "
        "the primary's barycentric semi-major axis $a_1$: $0 < f_{\\rm phot} \\equiv a_0/a_1 \\le 1$. "
        "We enforce this physical law directly inside an 11-parameter coupled \\texttt{emcee} \\citep{ForemanMackey2013} MCMC model "
        "($\\ln P$, $\\sqrt{e}\\cos\\omega_1$, $\\sqrt{e}\\sin\\omega_1$ with $e < 0.96$, $\\phi_{T_p}$, $f_{\\rm phot} \\in [0.01, 1.0]$, $\\cos i$, $\\Omega$, "
        "$\\ln K_1$, $\\ln\\sigma_{\\rm ast,jit}$, $\\ln\\sigma_{\\rm rv,jit}$, $\\varpi$), computing\n"
        "\\begin{equation}\n"
        "a_1\\,[\\mathrm{mas}] = \\frac{\\varpi\\,[\\mathrm{mas}]\\, K_1\\,[\\mathrm{km\\,s^{-1}}]\\, P\\,[\\mathrm{d}]\\,\\sqrt{1-e^2}}{10878.278\\,\\sin i}, \\qquad a_0 = f_{\\rm phot}\\,a_1.\n"
        "\\end{equation}\n"
        "At every step, the 5 linear astrometric corrections ($\\Delta\\alpha^*, \\Delta\\delta, \\Delta\\varpi, \\Delta\\mu_{\\alpha^*}, \\Delta\\mu_\\delta$) and "
        "systemic velocity $\\gamma$ are analytically marginalized under Student-$t$ likelihoods ($\\nu_{\\rm ast}=5$, $\\nu_{\\rm rv}=6$) using 2-step IRLS "
        "with the exact Laplace REML determinant terms $-\\tfrac{1}{2}\\log\\det(\\mathbf{X}_5^\\top \\mathbf{W}_{\\rm eff} \\mathbf{X}_5)$ and "
        "$-\\tfrac{1}{2}\\log(\\sum w_{\\rm rv,eff})$. Including $\\sigma_{\\rm ast,jit}$, explicit parallax sampling under the \\texttt{GaiaSource} prior, "
        "and the REML determinant eliminates the underestimated error bars seen in fixed-weight profile fits. "
        "To ensure the $f_{\\rm phot} \\le 1$ bound never conceals a genuine astrometry--RV mismatch (e.g., an unresolved triple or blend), "
        "we also run an unconstrained profile likelihood-ratio check ($f_{\\rm phot} \\le 5.0$) and flag \\texttt{ast\\_rv\\_tension} whenever "
        "$a_{0,\\rm unc}/a_1 > 1.25$ at $\\Delta\\ln\\mathcal{L} > 3.3$.\n\n"
        "Companion labels are assigned strictly from posterior probabilities --- $P(M_2 > 1.38\\,M_\\odot)$, $P(0.45 \\le M_2 \\le 1.38\\,M_\\odot)$, "
        "$P(M_2 < 80\\,M_{\\rm J})$, and $P(f_{\\rm phot} \\ge 0.70)$ --- rather than median point estimates, and any chain with split-$\\hat{R} > 1.06$ "
        "is explicitly marked provisional.\n\n"
        "\\section{Quantitative Validation Benchmarks}\\label{sec:benchmarks}\n"
        "Rather than benchmarking on bright naked-eye stars ($G < 5$) where Gaia astrometry is saturated, we validate \\texttt{star\\_finder} with two quantitative suites:\n"
        "\\begin{itemize}\n"
        f"\\item \\textbf{{Benchmark A (Real Non-Saturated DR4 Official Orbits):}} We streamed {ba['n_stars']} real ESA Gaia DR4 \\texttt{{AstroSpectroSB1}} binaries "
        f"in $G = {ba['g_mag_range'][0]:.1f}\\text{{--}}{ba['g_mag_range'][1]:.1f}$ and fitted their raw epoch astrometry and RVS blindly (without using DPAC's published parameters). "
        f"Against ESA DPAC's published orbits, we achieve median $|\\Delta P|/P = {ba['median_period_err_pct']:.3f}\\%$, $|\\Delta e| = {ba['median_ecc_abs_err']:.4f}$, "
        f"$|\\Delta i| = {ba['median_inc_abs_err_deg']:.2f}^\\circ$, and $|\\Delta K_1|/K_1 = {ba['median_k1_err_pct']:.2f}\\%$ (Figure~\\ref{{fig:bench_a}}, Table~\\ref{{tab:bench_a}}).\n"
        f"\\item \\textbf{{Benchmark B (Synthetic Injection-Recovery, Null FPR, and 68\\% CI Calibration):}} Using real Gaia DR4 scan-law timestamps, scan angles, and parallax factors, "
        f"we ran {bb['null_n']} single-star nulls (with 0.03\\,mas attitude jitter and 4\\% $3\\text{{--}}4.5\\sigma$ glitches) through the full 4-gate vetting harness, yielding "
        f"\\textbf{{{bb['null_false_positives']}/{bb['null_n']} false positives}} (FPR $= {bb['null_fpr_pct']:.2f}\\%$, 95\\% Clopper--Pearson upper bound $\\le {bb['null_fpr_95_upper_pct']:.2f}\\%$). "
        f"Across {bb['n_injections']} synthetic 3D orbits spanning dark compacts, dark WDs, brown dwarfs, and luminous diluted pairs ($f_{{\\rm phot}} = 0.20\\text{{--}}0.45$, up to $e = 0.78$), "
        f"empirical 68\\% credible-interval coverage is \\textbf{{{bb['overall_68_ci_coverage_pct']:.1f}\\%}} overall and \\textbf{{{bb['high_ecc_ge_045_68_ci_coverage_pct']:.1f}\\%}} "
        f"for high-eccentricity orbits ($e \\ge 0.45$; $M_2$ coverage {bb['per_param_68_ci_coverage_pct']['m2']:.1f}\\%, $e$ coverage {bb['per_param_68_ci_coverage_pct']['ecc']:.1f}\\%), "
        f"with Dark Compact TPR $= {bb['dark_compact_tpr']}$, Substellar BD TPR $= {bb['substellar_bd_tpr']}$, and Luminous Dilution Rejection $= {bb['luminous_dilution_rejection']}$ (Figure~\\ref{{fig:bench_b}}).\n"
        "\\end{itemize}\n\n"
        "\\begin{figure}[H]\n"
        "\\centering\n"
        "\\includegraphics[width=0.92\\textwidth]{figures/dr4_official_orbit_benchmark.png}\n"
        f"\\caption{{Benchmark A: Blind recovery of {ba['n_stars']} real non-saturated ($G = {ba['g_mag_range'][0]:.1f}\\text{{--}}{ba['g_mag_range'][1]:.1f}$) "
        "ESA Gaia DR4 \\texttt{NssTwoBodyOrbit} (\\texttt{AstroSpectroSB1}) binaries compared against published DPAC parameters.}}\n"
        "\\label{fig:bench_a}\n"
        "\\end{figure}\n\n"
        "\\begin{figure}[H]\n"
        "\\centering\n"
        "\\includegraphics[width=0.98\\textwidth]{figures/injection_recovery_calibration.png}\n"
        f"\\caption{{Benchmark B: Synthetic 3D injection-recovery ($N={bb['n_injections']}$), physical dilution rejection ($f_{{\\rm phot}} \\le 1$), "
        f"and standardized error $z$-score calibration on real Gaia DR4 scan laws (Null FPR $= {bb['null_fpr_pct']:.1f}\\%$ over $N={bb['null_n']}$ nulls).}}\n"
        "\\label{fig:bench_b}\n"
        "\\end{figure}\n\n"
        "\\begin{table}[H]\n"
        "\\centering\n"
        "\\scriptsize\n"
        "\\caption{Sample of 10 of 26 Real Non-Saturated Gaia DR4 \\texttt{AstroSpectroSB1} Orbits in Benchmark A.}\n"
        "\\label{tab:bench_a}\n"
        "\\begin{tabular}{lrrrrrrrrr}\n"
        "\\toprule\n"
        "Gaia DR4 Source ID & $G$ & $P_{\\rm DPAC}$ (d) & $P_{\\rm ours}$ (d) & $e_{\\rm DPAC}$ & $e_{\\rm ours}$ & $i_{\\rm DPAC}$ & $i_{\\rm ours}$ & $K_{1,\\rm DPAC}$ & $K_{1,\\rm ours}$ \\\\\n"
        "\\midrule\n"
        + "\n".join(ba_lines) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n\n"
        "\\section{Calibrated Catalog of 23 Dual Astrometry + RVS Systems}\\label{sec:catalog}\n"
        "Table~\\ref{tab:catalog_v3} summarizes the refitted v3.0 joint posteriors across all 23 dual systems (zero targets triggered \\texttt{ast\\_rv\\_tension}). "
        "Four converged dark compact-mass candidates (\\texttt{121928387753553152}, \\texttt{224549037792719616}, \\texttt{4051628330348563840}, and \\texttt{152172757177972864}) "
        "yield $M_{2,\\rm dyn} = 1.41\\text{--}1.66\\,M_\\odot$ with $P(M_2 > 1.38\\,M_\\odot) = 54\\text{--}81\\%$ and $P(f_{\\rm phot} \\ge 0.70) = 87\\text{--}100\\%$ "
        "(plus \\texttt{1088876468413417984} at $1.67^{+0.65}_{-0.45}\\,M_\\odot$, $P(f_{\\rm phot} \\ge 0.70) = 61\\%$). "
        "All are $G \\approx 11.4\\text{--}13.9$, making 1--2 epochs of high-resolution spectroscopy on 2--4\\,m telescopes straightforward to test the hierarchical-triple hypothesis. "
        "Near the substellar boundary, our calibrated posteriors cleanly distinguish \\texttt{315779670777808896} ($70.6^{+12.3}_{-9.5}\\,M_{\\rm J}$, $P(<80\\,M_{\\rm J}) = 78\\%$) "
        "from borderline \\texttt{1362692311548464256} / TYC 2296-1012-1 ($77.9^{+27.1}_{-13.8}\\,M_{\\rm J}$, $P(<80\\,M_{\\rm J}) = 54\\%$) and "
        "\\texttt{1563629607712730496} ($92.0^{+16.7}_{-17.8}\\,M_{\\rm J}$, $e = 0.950 \\pm 0.008$, $P(<80\\,M_{\\rm J}) = 26\\%$). "
        "Three long-period or slowly mixing systems (\\texttt{1263491490568880896}, \\texttt{515698789120355328}, \\texttt{1375772827723138944}) did not reach $\\hat{R} \\le 1.06$ "
        "and are retained transparently as provisional fits.\n\n"
        "\\begin{table}[H]\n"
        "\\centering\n"
        "\\tiny\n"
        "\\setlength{\\tabcolsep}{2.4pt}\n"
        "\\caption{Calibrated v3.0 Simultaneous Joint Astrometry + RVS MCMC Posteriors for All 23 Dual Systems ($f_{\\rm phot} \\le 1$ Enforced).}\n"
        "\\label{tab:catalog_v3}\n"
        "\\begin{tabular}{lrrrrrrrrrrl}\n"
        "\\toprule\n"
        "Gaia DR4 Source ID & $G$ & $N_{\\rm a}/N_{\\rm r}$ & $P$ (d) & $e$ & $i$ & $K_1$ (km/s) & $M_{2,\\rm dyn}$ & $f_{\\rm phot}$ & Post. Prob. & $\\hat{R}$ & Probabilistic Class \\\\\n"
        "\\midrule\n"
        + "\n".join(table_lines) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\begin{flushleft}\\scriptsize\n"
        "Notes: 21/23 targets are known DR4 \\texttt{RvsTwoBodyOrbit} SB1s gaining new astrometric inclinations and 3D masses; "
        "$^b$Blind Track B detection absent from \\texttt{RvsTwoBodyOrbit}; $^t$Detrended NASA TESS light curves verified flat; "
        "$^a$Listed in DR4 \\texttt{NssAccelerationAstro} (acceleration trend only). Zero targets appear in any DR4 orbital catalog.\n"
        "\\end{flushleft}\n"
        "\\end{table}\n\n"
        "\\section{AI-Assisted Development Disclosure and Acknowledgments}\\label{sec:disclosure}\n"
        f"{AI_DISCLOSURE_SHORT}\n\n"
        f"\\noindent {GAIA_DR4_ACKNOWLEDGMENT}\n\n"
        "\\bibliographystyle{plainnat}\n"
        "\\bibliography{references}\n\n"
        "\\clearpage\n"
        "\\appendix\n"
        "\\section{Visual Atlas of All 23 Calibrated Joint 3D Orbits}\n"
        + "\n".join(atlas_blocks)
        + "\n\\end{document}\n"
    )

    tex_path = out_dir / "main.tex"
    bib_path = out_dir / "references.bib"
    tex_path.write_text(tex, encoding="utf-8")
    bib_path.write_text(_shared_bibtex(), encoding="utf-8")

    # Strict Overleaf LaTeX verification (zero errors, zero placeholders, zero NTNU, zero hype)
    issues = verify_overleaf_latex(tex_path, bib_path, out_dir)
    if "ZENODO_DOI_PLACEHOLDER" in tex or "NTNU" in tex or "verified-novel" in tex.lower():
        issues.append("Forbidden placeholder/affiliation/hype token detected in main.tex")
    if issues:
        raise RuntimeError(f"Overleaf LaTeX verification failed: {issues}")

    ov_zip = out_dir / "star_finder_gaia_dr4_overleaf_report_v3.0.zip"
    with zipfile.ZipFile(ov_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(tex_path, "main.tex")
        zf.write(bib_path, "references.bib")
        for bfig in ("dr4_official_orbit_benchmark.png", "injection_recovery_calibration.png"):
            zf.write(fig_dir / bfig, f"figures/{bfig}")
        for r in v3_rows:
            sid = str(r["source_id"])
            zf.write(fig_dir / f"{sid}_joint_fit.png", f"figures/{sid}_joint_fit.png")
            zf.write(fig_dir / f"{sid}_joint_corner.png", f"figures/{sid}_joint_corner.png")
    return ov_zip


def build_rnaas_v3(
    v3_rows: list[dict[str, Any]],
    benchmarks: dict[str, Any],
    author: dict[str, str],
    out_dir: Path,
) -> Path:
    ba = benchmarks["benchmark_a_dr4_official"]
    bb = benchmarks["benchmark_b_synthetic"]
    n_conv = sum(1 for r in v3_rows if r["joint_mcmc"]["converged"])
    n_sb1 = sum(1 for r in v3_rows if r["dr4_audit_v3"]["in_RvsTwoBodyOrbit"])
    repo_url = author.get("repo_url", "https://github.com/andjar/star_finder")

    rows_tex = []
    for r in v3_rows:
        sid = str(r["source_id"])
        jm = r["joint_mcmc"]
        pc = jm["posterior_probabilities"]
        p_s = _fmt_pm_compact(jm["period_days"], 1).strip("$")
        e_s = _fmt_pm_compact(jm["eccentricity"], 2).strip("$")
        i_s = _fmt_pm_compact(jm["inclination_deg"], 1).strip("$")
        m_s = (
            f"{_fmt_pm_compact(jm['m2_dyn_mjup'], 1).strip('$')}\\,M_{{\\rm J}}"
            if jm["m2_dyn_msun"]["median"] < 0.10
            else f"{_fmt_pm_compact(jm['m2_dyn_msun'], 2).strip('$')}\\,M_\\odot"
        )
        rows_tex.append(
            f"{sid} & {float(r['g_mag']):.2f} & ${p_s}$ & ${e_s}$ & ${i_s}$ & ${m_s}$ & "
            f"{jm['dilution_a0_over_a1']['median']:.2f} & {jm['max_rhat']:.3f} & {_short_prob_class(r)} \\\\"
        )

    rnaas = (
        "\\documentclass[modern]{aastex631}\n"
        "\\usepackage{amsmath}\n"
        "\\begin{document}\n"
        "\\title{Astrometric Inclinations and Dynamical Masses for 23 Gaia DR4 Binaries Without Official Astrometric Orbits}\n"
        f"\\author[{author['orcid']}]{{{_tex_escape(author['name'])}}}\n"
        f"\\affiliation{{{_tex_escape(author['affiliation'])}}}\n"
        f"\\email{{{_tex_escape(author['email'])}}}\n\n"
        "\\begin{abstract}\n"
        f"Using zero-mirror HTTP Range streaming of ESA Gaia DR4 epoch astrometry and RVS radial velocities, we derive calibrated 3D orbital "
        f"inclinations and dynamical companion masses for 23 binary systems absent from all DR4 astrometric orbital tables ({n_sb1} already cataloged as "
        f"spectroscopic binaries in \\texttt{{RvsTwoBodyOrbit}}, plus {len(v3_rows)-n_sb1} blind detections). "
        f"Our coupled REML Student-$t$ MCMC enforces physical photocenter dilution $f_{{\\rm phot}} = a_0/a_1 \\in (0, 1]$ and is validated against "
        f"{ba['n_stars']} real non-saturated ($G = {ba['g_mag_range'][0]:.1f}\\text{{--}}{ba['g_mag_range'][1]:.1f}$) DR4 official \\texttt{{AstroSpectroSB1}} orbits "
        f"(median $|\\Delta P|/P = {ba['median_period_err_pct']:.3f}\\%$, $|\\Delta i| = {ba['median_inc_abs_err_deg']:.2f}^\\circ$), "
        f"{bb['null_n']} real-scan-law nulls ({bb['null_false_positives']}/{bb['null_n']} false positives), and {bb['n_injections']} synthetic injections "
        f"({bb['overall_68_ci_coverage_pct']:.1f}\\% empirical 68\\% CI coverage). "
        f"Twenty systems strictly converge (split-$\\hat{{R}} \\le 1.06$), including five dark compact-mass candidates ($1.41\\text{{--}}1.67\\,M_\\odot$) "
        "ready for ground-based spectroscopic vetting.\n"
        "\\end{abstract}\n\n"
        "\\section{Introduction and Exhaustive DR4 Audit}\n"
        "Gaia DR4 \\citep{GaiaDR4_2026} provides thousands of single-lined spectroscopic binaries (SB1s) in \\texttt{RvsTwoBodyOrbit} that lack an astrometric "
        "orbital solution in \\texttt{NssTwoBodyOrbit}. Adding the astrometric inclination $i$ turns minimum masses into true dynamical masses $M_{2,\\rm dyn}$ "
        "and constrains companion optical flux through $f_{\\rm phot} \\equiv a_0/a_1 \\le 1$. "
        "We scanned 566 RVS-matched and 330 blind sky regions via HTTP Range Parquet streaming (\\url{" + repo_url + "}). "
        "An exhaustive, zero-truncation PyArrow audit across all six per-sector DR4 NSS/RVS tables (with 32/32 \\texttt{GaiaSource} and 21/21 "
        "\\texttt{RvsTwoBodyOrbit} per-target positive controls) confirms 0/23 matches in \\texttt{NssTwoBodyOrbit}, \\texttt{NssTwoBodyOrbitSupp}, "
        "\\texttt{NssMultipleOrbits}, \\texttt{NssMultipleOrbitsSupp}, \\texttt{GaiaExoplanetCandidates}, and \\texttt{BhTwoBodyOrbit}; "
        "three appear in \\texttt{NssAccelerationAstro} (acceleration only). Live SIMBAD and VizieR Gaia DR3 \\texttt{I/357} queries removed known binaries.\n\n"
        "\\section{Calibrated Model and Validation}\n"
        "We jointly model along-scan astrometry and RVS velocities using an 11-parameter \\texttt{emcee} \\citep{ForemanMackey2013} sampler that enforces "
        "$a_0 = f_{\\rm phot}\\,a_1(K_1, P, e, i, \\varpi)$ with $f_{\\rm phot} \\in (0, 1]$, includes explicit astrometric and RV excess jitter, samples $\\varpi$ "
        "under the \\texttt{GaiaSource} prior, and analytically marginalizes the five linear astrometric parameters and systemic velocity via Laplace REML determinants "
        "($e < 0.96$). An unconstrained likelihood-ratio diagnostic checks for astrometry--RV tension (0/23 flagged). "
        f"Blind validation on {ba['n_stars']} real $G=10\\text{{--}}14$ DR4 \\texttt{{AstroSpectroSB1}} orbits achieves median $|\\Delta P|/P = {ba['median_period_err_pct']:.3f}\\%$, "
        f"$|\\Delta e| = {ba['median_ecc_abs_err']:.4f}$, $|\\Delta i| = {ba['median_inc_abs_err_deg']:.2f}^\\circ$, and $|\\Delta K_1|/K_1 = {ba['median_k1_err_pct']:.2f}\\%$. "
        f"On real DR4 scan laws, {bb['null_n']} single-star nulls yield {bb['null_false_positives']} false positives ($\\le {bb['null_fpr_95_upper_pct']:.2f}\\%$ at 95\\% CL), "
        f"and {bb['n_injections']} synthetic 3D orbits yield {bb['overall_68_ci_coverage_pct']:.1f}\\% overall 68\\% CI coverage "
        f"({bb['high_ecc_ge_045_68_ci_coverage_pct']:.1f}\\% at $e \\ge 0.45$) with {bb['luminous_dilution_rejection']} luminous diluted binaries rejected.\n\n"
        "\\section{Results and Follow-Up}\n"
        f"Table~\\ref{{tab:v3}} lists all 23 calibrated posteriors ({n_conv}/23 strictly converged at split-$\\hat{{R}} \\le 1.06$; 3 slower-mixing fits flagged provisional). "
        "Four converged dark compact-mass candidates (\\texttt{121928387753553152}, \\texttt{224549037792719616}, \\texttt{4051628330348563840}, \\texttt{152172757177972864}) "
        "yield $1.41\\text{--}1.66\\,M_\\odot$ with $P(M_2 > 1.38\\,M_\\odot) = 54\\text{--}81\\%$ and $f_{\\rm phot} = 0.82\\text{--}0.90$ "
        "(plus \\texttt{1088876468413417984} at $1.67\\,M_\\odot$, $f_{\\rm phot}=0.74$). All are $G \\approx 11.4\\text{--}13.9$, well suited for 2--4\\,m "
        "spectroscopy to distinguish compact remnants from tight hierarchical inner binaries \\citep{ElBadry2023_BH1}.\n\n"
        "\\begin{deluxetable*}{lrrrrrrrl}\n"
        "\\tabletypesize{\\scriptsize}\n"
        "\\tablecaption{Calibrated v3.0 Joint Astrometry + RVS Posteriors for 23 Gaia DR4 Binaries\\label{tab:v3}}\n"
        "\\tablehead{\\colhead{Gaia DR4 ID} & \\colhead{$G$} & \\colhead{$P$ (d)} & \\colhead{$e$} & \\colhead{$i$ (deg)} & \\colhead{$M_{2,\\rm dyn}$} & \\colhead{$f_{\\rm phot}$} & \\colhead{$\\hat{R}$} & \\colhead{Probabilistic Class}}\n"
        "\\startdata\n"
        + "\n".join(rows_tex) + "\n"
        "\\enddata\n"
        "\\tablecomments{21/23 are DR4 \\texttt{RvsTwoBodyOrbit} SB1s; $^b$blind non-RVS detection; $^t$TESS flat; $^a$DR4 \\texttt{NssAccelerationAstro} only.}\n"
        "\\end{deluxetable*}\n\n"
        "\\begin{acknowledgments}\n"
        f"{AI_DISCLOSURE_SHORT} {GAIA_DR4_ACKNOWLEDGMENT}\n"
        "\\end{acknowledgments}\n"
        "\\bibliography{references}\n"
        "\\end{document}\n"
    )

    out_tex = out_dir / "rnaas_catalog_manuscript_v3.tex"
    out_tex.write_text(rnaas, encoding="utf-8")
    lint = lint_rnaas_manuscript(out_tex)
    print(f"  [RNAAS v3 lint] {lint}")
    if not lint.passed:
        raise RuntimeError(f"RNAAS v3 lint failed: {lint}")
    return out_tex


def main() -> None:
    out_dir = Path("runs/zenodo_upload_ready_v3")
    v3_rows = json.loads((out_dir / "catalog_v3_calibrated.json").read_text(encoding="utf-8"))
    dr4_audit = json.loads(Path("runs/audit_v3/dr4_exhaustive_audit.json").read_text(encoding="utf-8"))
    benchmarks = json.loads(Path("runs/audit_v3/validation_benchmarks.json").read_text(encoding="utf-8"))
    author = load_author_profile().model_dump()

    ov_zip = build_overleaf_report_v3(v3_rows, dr4_audit, benchmarks, author, out_dir)
    rnaas_tex = build_rnaas_v3(v3_rows, benchmarks, author, out_dir)

    # Copy audit & benchmark JSONs into v3 release directory for full reproducibility
    shutil.copy2(Path("runs/audit_v3/dr4_exhaustive_audit.json"), out_dir / "dr4_exhaustive_audit.json")
    shutil.copy2(Path("runs/audit_v3/validation_benchmarks.json"), out_dir / "validation_benchmarks.json")

    sums = []
    for p in sorted(out_dir.glob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            sums.append(f"{_sha256(p)}  {p.name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"Built v3.0 Overleaf report ({ov_zip.name}, {ov_zip.stat().st_size/1048576:.2f} MB) and RNAAS draft ({rnaas_tex.name}) cleanly!")


if __name__ == "__main__":
    main()
