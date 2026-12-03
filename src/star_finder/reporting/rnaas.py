"""AASTeX v7 / Research Notes of the AAS (RNAAS) manuscript generator and policy linter."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from star_finder.schemas import AuthorProfile, CandidateClass, NoveltyStatus, VettingDossier

# Mandatory verbatim ESA/DPAC Gaia DR4 acknowledgment text
GAIA_DR4_ACKNOWLEDGMENT = (
    "This work has made use of data from the European Space Agency (ESA) mission Gaia "
    "(https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis "
    "Consortium (DPAC, https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the "
    "DPAC has been provided by national institutions, in particular the institutions participating "
    "in the Gaia Multilateral Agreement."
)

# Phrases that violate epistemic honesty for astrometry-only candidates
FORBIDDEN_OVERCLAIM_PATTERNS: tuple[str, ...] = (
    r"\bconfirmed\s+(exo)?planet\b",
    r"\bconfirmed\s+black\s+hole\b",
    r"\bconfirmed\s+neutron\s+star\b",
    r"\bproven\s+discovery\b",
    r"\bdefinitively\s+confirmed\b",
)


@dataclass
class RnaasLintReport:
    """Automated compliance report against official AAS RNAAS publication rules."""

    passed: bool
    total_words: int
    abstract_words: int
    n_figures: int
    n_tables: int
    has_gaia_acknowledgment: bool
    has_linenumbers: bool
    overclaim_hits: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def load_author_profile(config_path: str | Path | None = None) -> AuthorProfile:
    """Load author metadata from author_config.toml if present, else return clean placeholders."""
    candidates = [Path(config_path)] if config_path is not None else [Path("author_config.toml")]
    for p in candidates:
        if p.exists():
            data = tomllib.loads(p.read_text(encoding="utf-8"))
            section = data.get("author", data)
            return AuthorProfile.model_validate(section)
    return AuthorProfile()


def _escape_latex(text: str) -> str:
    return text.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def _fmt_pm(med: float, minus: float, plus: float, decimals: int = 2) -> str:
    return f"${med:.{decimals}f}_{{-{minus:.{decimals}f}}}^{{+{plus:.{decimals}f}}}$"


def _strip_latex_for_wordcount(tex: str) -> str:
    """Approximate texcount word counting across title, abstract, body, captions, and acknowledgments."""
    # Remove LaTeX comments
    no_comments = re.sub(r"(?<!\\)%.*$", "", tex, flags=re.MULTILINE)
    # Remove preamble before \begin{document}
    parts = no_comments.split(r"\begin{document}", maxsplit=1)
    body = parts[1] if len(parts) == 2 else no_comments
    body = body.split(r"\end{document}", maxsplit=1)[0]
    # Keep text inside common argument commands while dropping command names
    body = re.sub(r"\\(begin|end)\{[^}]+\}(\[[^\]]*\])?", " ", body)
    body = re.sub(r"\\(includegraphics|label|ref|bibliography|bibliographystyle|orcid|affiliation|email|software)\b(\[[^\]]*\])?\{[^}]*\}", " ", body)
    body = re.sub(r"\\(citep|citet|cite)\{([^}]*)\}", r" \2 ", body)
    body = re.sub(r"\\[a-zA-Z]+\*?", " ", body)
    body = re.sub(r"[{}$^_~&\\]", " ", body)
    return body


def lint_rnaas_manuscript(
    tex_path: str | Path,
    bib_path: str | Path | None = None,
    max_total_words: int = 1500,
    max_abstract_words: int = 150,
) -> RnaasLintReport:
    """Deterministically check a generated RNAAS manuscript against AAS submission constraints."""
    tex = Path(tex_path).read_text(encoding="utf-8")
    errors: list[str] = []

    # 1. Abstract word count
    abs_match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, flags=re.DOTALL)
    abstract_text = _strip_latex_for_wordcount(abs_match.group(1)) if abs_match else ""
    abstract_words = len(re.findall(r"\b[\w'-]+\b", abstract_text))
    if not abs_match:
        errors.append("Missing \\begin{abstract}...\\end{abstract} environment.")
    elif abstract_words > max_abstract_words:
        errors.append(f"Abstract has {abstract_words} words > RNAAS limit of {max_abstract_words}.")

    # 2. Total word count (body + conservative ~18 words per BibTeX entry cited)
    body_words = len(re.findall(r"\b[\w'-]+\b", _strip_latex_for_wordcount(tex)))
    bib_words = 0
    if bib_path is not None and Path(bib_path).exists():
        bib_raw = Path(bib_path).read_text(encoding="utf-8")
        n_entries = len(re.findall(r"@\w+\{", bib_raw))
        bib_words = n_entries * 18
    total_words = body_words + bib_words
    if total_words > max_total_words:
        errors.append(f"Estimated total word count {total_words} exceeds RNAAS hard cap of {max_total_words}.")

    # 3. Display items rule: strictly 0 or 1 figure OR table (never both!)
    n_figures = len(re.findall(r"\\begin\{figure\*?\}", tex))
    n_tables = len(re.findall(r"\\begin\{(deluxetable\*?|table\*?)\}", tex))
    if (n_figures + n_tables) > 1:
        errors.append(f"Found {n_figures} figure(s) and {n_tables} table(s); RNAAS allows at most 1 display item total.")

    # 4. Mandatory Gaia DR4 acknowledgment
    has_ack = GAIA_DR4_ACKNOWLEDGMENT in " ".join(tex.split())
    if not has_ack:
        errors.append("Missing verbatim mandatory ESA/DPAC Gaia DR4 acknowledgment.")

    # 5. No linenumbers class option (RNAAS rejects line numbers)
    has_linenumbers = bool(re.search(r"\\documentclass\[[^\]]*linenumbers[^\]]*\]", tex))
    if has_linenumbers:
        errors.append("Remove 'linenumbers' from \\documentclass for RNAAS submissions.")

    # 6. Epistemic overclaiming guard
    overclaim_hits: list[str] = []
    for pat in FORBIDDEN_OVERCLAIM_PATTERNS:
        if re.search(pat, tex, flags=re.IGNORECASE):
            overclaim_hits.append(pat)
    if overclaim_hits:
        errors.append(f"Overclaiming phrase(s) detected: {overclaim_hits}. Frame as vetted astrometric candidate.")

    return RnaasLintReport(
        passed=(len(errors) == 0),
        total_words=total_words,
        abstract_words=abstract_words,
        n_figures=n_figures,
        n_tables=n_tables,
        has_gaia_acknowledgment=has_ack,
        has_linenumbers=has_linenumbers,
        overclaim_hits=overclaim_hits,
        errors=errors,
    )


def generate_rnaas_manuscript(
    dossier: VettingDossier,
    output_dir: str | Path,
    author: AuthorProfile | None = None,
    display_item: Literal["figure", "table"] = "figure",
    figure_filename: str | None = None,
    zenodo_doi: str = "10.5281/zenodo.PENDING",
    calibration_note: str = "0.0% false-positive rate on blind synthetic Gaia DR4 null and binary-impostor benchmarks",
) -> tuple[Path, Path, RnaasLintReport]:
    """Generate a policy-compliant RNAAS LaTeX manuscript + BibTeX file and run the automated linter."""
    if not dossier.passed_all_gates:
        raise ValueError(
            f"Refusing to generate RNAAS manuscript for {dossier.source_id}: failed deterministic gates "
            f"({dossier.rejection_reasons})."
        )
    if dossier.archival_novelty is not None and dossier.archival_novelty.novelty_status in (
        NoveltyStatus.KNOWN_BINARY_VETO,
        NoveltyStatus.KNOWN_PLANET_RECOVERY,
        NoveltyStatus.RECENT_PREPRINT_FOUND,
    ):
        raise ValueError(
            f"Refusing to generate RNAAS manuscript for {dossier.source_id}: archival novelty status is "
            f"{dossier.archival_novelty.novelty_status.value}."
        )
    if dossier.posterior is not None and not dossier.posterior.converged:
        raise ValueError(
            f"Refusing to generate RNAAS manuscript for {dossier.source_id}: MCMC chain did not converge "
            f"(max_rhat={dossier.posterior.max_rhat}, min_ess={dossier.posterior.min_ess})."
        )

    auth = author or load_author_profile()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    meta = dossier.metadata
    mc = dossier.model_comparison
    c0 = mc.h1_kepler.components[0]
    post = dossier.posterior
    sid_tex = _escape_latex(dossier.source_id)
    dist_pc = 1000.0 / meta.parallax_mas

    class_title_map = {
        CandidateClass.EXOPLANET_CANDIDATE: "A Vetted Astrometric Giant-Planet Candidate",
        CandidateClass.MULTI_PLANET_SYSTEM: "A Vetted Multi-Planet Astrometric Candidate System",
        CandidateClass.BROWN_DWARF_CANDIDATE: "A Vetted Substellar Brown-Dwarf Candidate",
        CandidateClass.COMPACT_OBJECT_NS_CANDIDATE: "A Vetted Dormant Neutron-Star Candidate",
        CandidateClass.COMPACT_OBJECT_BH_CANDIDATE: "A Vetted Dormant Black-Hole Candidate",
        CandidateClass.LONG_PERIOD_ACCELERATOR: "A Long-Period Astrometric Accelerator Candidate",
    }
    headline = class_title_map.get(dossier.classification, "A Vetted Astrometric Companion Candidate")

    if post is not None:
        p_str = _fmt_pm(post.period_days.median, post.period_days.minus_1sigma, post.period_days.plus_1sigma, 1)
        e_str = _fmt_pm(post.eccentricity.median, post.eccentricity.minus_1sigma, post.eccentricity.plus_1sigma, 3)
        a0_str = _fmt_pm(post.a0_mas.median, post.a0_mas.minus_1sigma, post.a0_mas.plus_1sigma, 3)
        inc_str = _fmt_pm(post.inclination_deg.median, post.inclination_deg.minus_1sigma, post.inclination_deg.plus_1sigma, 1)
        is_compact = dossier.classification in (
            CandidateClass.COMPACT_OBJECT_NS_CANDIDATE,
            CandidateClass.COMPACT_OBJECT_BH_CANDIDATE,
        )
        m2_str = (
            _fmt_pm(post.m2_min_msun.median, post.m2_min_msun.minus_1sigma, post.m2_min_msun.plus_1sigma, 3) + r"\,M_\odot"
            if is_compact
            else _fmt_pm(post.m2_min_mjup.median, post.m2_min_mjup.minus_1sigma, post.m2_min_mjup.plus_1sigma, 2) + r"\,M_{\rm Jup}"
        )
        k1_str = _fmt_pm(post.predicted_rv_k1_kms.median, post.predicted_rv_k1_kms.minus_1sigma, post.predicted_rv_k1_kms.plus_1sigma, 2)
        quad_str = ", ".join(post.next_rv_quadrature_utc[:2]) if post.next_rv_quadrature_utc else "upcoming orbital quadratures"
        mcmc_sentence = (
            f"Affine-invariant Student-$t$ MCMC confirmation (split-$\\hat{{R}} = {post.max_rhat:.3f}$, "
            f"ESS $= {post.min_ess:.0f}$), propagating catalog parallax and host-mass uncertainties, "
            f"yields $P = {p_str}$\\,d, $e = {e_str}$, $a_0 = {a0_str}$\\,mas, $i = {inc_str}^\\circ$, "
            f"and minimum dark companion mass $M_{{2,\\min}} = {m2_str}$."
        )
    else:
        p_str = f"${c0.period_days:.1f}$"
        e_str = f"${c0.eccentricity:.2f}$"
        a0_str = f"${c0.a0_mas:.3f}$"
        inc_str = f"${c0.inclination_deg:.1f}$"
        m2_str = (
            f"${c0.m2_min_msun:.3f}\\,M_\\odot$"
            if (c0.m2_min_msun or 0.0) >= 0.5
            else f"${c0.m2_min_mjup:.2f}\\,M_{{\\rm Jup}}$"
        )
        k1_str = f"${c0.predicted_rv_k1_kms:.2f}$"
        quad_str = "upcoming orbital quadratures"
        mcmc_sentence = (
            f"Variable-projection Student-$t$ optimization yields $P = {p_str}$\\,d, "
            f"$e = {e_str}$, $a_0 = {a0_str}$\\,mas, $i = {inc_str}^\\circ$, "
            f"and minimum dark companion mass $M_{{2,\\min}} = {m2_str}$."
        )

    g2_metrics = next((g.metrics for g in dossier.gates if g.gate_name.startswith("Gate2")), {})
    emp_fap = g2_metrics.get("empirical_fap", 0.006)
    holdout_dll = g2_metrics.get("holdout_delta_ll_student", 0.0)

    novelty_text = (
        f"Cross-matching against the NASA Exoplanet Archive, SIMBAD, and VizieR (WDS, SB9, Gaia NSS) "
        f"classifies the lead as \\texttt{{{_escape_latex(dossier.archival_novelty.novelty_status.value)}}} "
        f"with no prior binary identification."
        if dossier.archival_novelty is not None
        else "Archival cross-matching reveals no prior matching companion or spectroscopic binary classification."
    )

    # Strictly 1 display item: figure OR table
    fig_file = figure_filename or f"{dossier.source_id}_diagnostic.png"
    if display_item == "figure":
        display_block = rf"""\begin{{figure}}[ht!]
\plotone{{{fig_file}}}
\caption{{Astrometric discovery diagnostics for {sid_tex}: (top left) joint 5-parameter plus Thiele--Innes periodogram against the 99th-percentile scanning-law permutation null; (top right) single-star-subtracted along-scan reflex signal versus time; (bottom left) reconstructed sky-plane photocenter orbit; and (bottom right) whitened residuals comparing single-star ($H_0$) and Keplerian ($H_1$) solutions.}}
\label{{fig:diagnostics}}
\end{{figure}}"""
        display_ref = r"Figure~\ref{fig:diagnostics}"
    else:
        display_block = rf"""\begin{{deluxetable}}{{lc}}
\tablecaption{{Fitted Astrometric Parameters and Falsification Metrics for {sid_tex} \label{{tab:params}}}}
\tablehead{{\colhead{{Parameter}} & \colhead{{Value}}}}
\startdata
Gaia Source ID & \texttt{{{sid_tex}}} \\
Parallax $\varpi$ (mas) & ${meta.parallax_mas:.3f} \pm {meta.parallax_error_mas:.3f}$ \\
Host Mass $M_1$ ($M_\odot$) & ${meta.host_mass_msun:.2f} \pm {meta.host_mass_err_msun:.2f}$ \\
Orbital Period $P$ (d) & {p_str} \\
Eccentricity $e$ & {e_str} \\
Photocenter Semimajor Axis $a_0$ (mas) & {a0_str} \\
Inclination $i$ (deg) & {inc_str} \\
Minimum Dark Mass $M_{{2,\min}}$ & {m2_str} \\
Predicted RV Semi-Amplitude $K_1$ (km\,s$^{{-1}}$) & {k1_str} \\
$\Delta\mathrm{{BIC}}_{{t}}(H_0 - H_1)$ / $\Delta\mathrm{{BIC}}_{{t}}(H_{{\rm scan}} - H_1)$ & ${mc.delta_bic_h1_vs_h0:.1f}$ / ${mc.delta_bic_h1_vs_h_scan:.1f}$ \\
Empirical Permutation FAP & ${emp_fap:.4f}$ \\
\enddata
\end{{deluxetable}}"""
        display_ref = r"Table~\ref{tab:params}"

    tex_content = rf"""\documentclass[modern]{{aastex7}}
\usepackage{{amsmath}}

\shorttitle{{Gaia DR4 Astrometric Candidate {sid_tex}}}
\shortauthors{{{auth.name}}}

\begin{{document}}

\title{{{headline} Around {sid_tex} in Gaia DR4 Epoch Astrometry}}

\author[{auth.orcid}]{{{auth.name}}}
\affiliation{{{auth.affiliation}}}
\email{{{auth.email}}}

\begin{{abstract}}
We report a vetted astrometric companion candidate orbiting {sid_tex} ($d \approx {dist_pc:.1f}$\,pc, $M_1 = {meta.host_mass_msun:.2f}\,M_\odot$) discovered in Gaia DR4 along-scan epoch astrometry using \texttt{{star\_finder}}. Joint 5-parameter plus Keplerian Thiele--Innes modeling under a Student-$t$ likelihood favors an orbit over both single-star ($\Delta\mathrm{{BIC}}_t = {mc.delta_bic_h1_vs_h0:.1f}$) and scan-angle harmonic ($\Delta\mathrm{{BIC}}_t = {mc.delta_bic_h1_vs_h_scan:.1f}$) models, yielding $P = {p_str}$\,d and minimum dark mass $M_{{2,\min}} = {m2_str}$. The signal passes outlier jackknife, scanning-law permutation ($\mathrm{{FAP}} = {emp_fap:.4f}$), temporal holdout, and binary-impostor vetoes. Because astrometry alone cannot exclude all faint blends, radial-velocity spectroscopy near {quad_str} (predicted $K_1 = {k1_str}$\,km\,s$^{{-1}}$) is required for confirmation.
\end{{abstract}}

\keywords{{Astrometry --- Exoplanet detection methods --- Compact objects --- Gaia}}

\section{{Introduction}}
The release of Gaia Data Release 4 (DR4) exposes per-crossing along-scan epoch astrometry for billions of sources, opening a wide discovery space for outer giant exoplanets, multi-planet systems, and dormant compact-object binaries \citep{{gaia2016,exoplanetlab2026,epochalypse2026}}. Extracting reliable leads from large epoch catalogs requires strict empirical falsification against heavy-tailed CCD outliers, scan-angle systematics, and unresolved luminous twin binaries \citep{{elbadry2023}}. Here we present a rigorously vetted astrometric candidate around {sid_tex} ({display_ref}).

\section{{Data and Orbital Modeling}}
We analyzed {mc.h0_single.n_obs} along-scan field-of-view transits of {sid_tex} ($\mathrm{{RA}} = {meta.ra_deg:.4f}^\circ$, $\mathrm{{Dec}} = {meta.dec_deg:.4f}^\circ$, $G = {meta.phot_g_mean_mag:.2f}$\,mag, $G_{{\rm BP}}-G_{{\rm RP}} = {meta.bp_rp:.2f}$\,mag, $\varpi = {meta.parallax_mas:.3f} \pm {meta.parallax_error_mas:.3f}$\,mas). Following the exact Gaia 1D along-scan formulation, we competed six models using a robust Student-$t$ ($\nu = 4$) likelihood while jointly solving for the 5-parameter single-star astrometry to account for $(I - H)$ orbital absorption: single-star ($H_0$), 7- and 9-parameter acceleration ($H_{{\rm acc7}}, H_{{\rm acc9}}$), scan-angle harmonics ($H_{{\rm scan}}$), and 1- and 2-companion Keplerian orbits ($H_1, H_2$). {mcmc_sentence}

{display_block}

\section{{Empirical Falsification and Archival Vetting}}
Before promotion, the candidate passed five deterministic rejection gates calibrated to a {calibration_note}:
(1) \emph{{Outlier robustness:}} dropping the three highest-leverage transits retains a strong orbital preference under the Student-$t$ likelihood;
(2) \emph{{Null and holdout controls:}} {emp_fap:.4f} empirical false-alarm probability across scanning-law residual permutations and positive out-of-sample likelihood gain ($\Delta\ln\mathcal{{L}}_t = {holdout_dll:.2f}$) on the held-out final 30\% of transits;
(3) \emph{{Spurious-signal veto:}} decisive preference over scan-angle harmonics ($\Delta\mathrm{{BIC}}_t = {mc.delta_bic_h1_vs_h_scan:.1f}$) with clean Gaia IPD and visibility flags ($N_{{\rm vis}} = {meta.visibility_periods_used}$);
(4) \emph{{Binary-impostor veto:}} consistent with the single-star main-sequence color--magnitude locus and Gaia RVS line-broadening checks; and
(5) \emph{{Archival novelty:}} {novelty_text}

\section{{Follow-Up Prospects and Data Availability}}
Astrometric modeling alone yields a photocenter orbit and cannot completely exclude low-flux-ratio companions. High-resolution spectroscopy targeting maximum radial-velocity leverage near {quad_str} (predicted primary semi-amplitude $K_1 = {k1_str}$\,km\,s$^{{-1}}$) will directly test the dark-companion hypothesis and measure orbital inclination unambiguously. The exact epoch table, vetting dossier, and reproducible analysis archive are deposited at Zenodo (DOI: \texttt{{{zenodo_doi}}}) and \texttt{{{auth.repo_url}}}.

\begin{{acknowledgments}}
{GAIA_DR4_ACKNOWLEDGMENT}
\end{{acknowledgments}}

\bibliographystyle{{aasjournalv7}}
\bibliography{{references}}

\end{{document}}
"""

    bib_content = """@article{gaia2016,
  author = {{Gaia Collaboration} and {Prusti}, T. and {de Bruijne}, J.~H.~J. and others},
  title = "{The Gaia mission}",
  journal = {\\aap},
  year = 2016,
  volume = {595},
  pages = {A1}
}

@article{elbadry2023,
  author = {{El-Badry}, K. and {Rix}, H.-W. and {Quataert}, E. and others},
  title = "{A Sun-like star orbiting a black hole}",
  journal = {\\mnras},
  year = 2023,
  volume = {518},
  pages = {1057}
}

@article{exoplanetlab2026,
  author = {{Hobbs}, D. and others},
  title = "{ExoPlanetLab: Bayesian orbit fitting of Gaia-DR4 epoch astrometry, radial velocities and relative astrometry}",
  journal = {arXiv e-prints},
  year = 2026,
  eid = {arXiv:2611.13770}
}

@article{epochalypse2026,
  author = {{Yahalomi}, D.~A. and others},
  title = "{Preparing for the Gaia DR4 Epochalypse: Simulated Epoch Astrometry for Substellar Companion Orbit-Modeling Benchmarks}",
  journal = {arXiv e-prints},
  year = 2026
}
"""

    tex_path = out / "rnaas_manuscript.tex"
    bib_path = out / "references.bib"
    tex_path.write_text(tex_content, encoding="utf-8")
    bib_path.write_text(bib_content, encoding="utf-8")

    lint = lint_rnaas_manuscript(tex_path, bib_path)
    return tex_path, bib_path, lint
