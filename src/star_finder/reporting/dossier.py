"""Generate 4-panel diagnostic PNGs, JSON dossiers, and RNAAS-ready Markdown summaries."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from star_finder.models.fitter import PeriodogramResult
from star_finder.models.likelihood import solve_student_t_irls
from star_finder.physics.astrometry import design_matrix_5param, design_matrix_keplerian
from star_finder.physics.kepler import JULIAN_YEAR_DAYS, elliptical_rectangular_coords
from star_finder.schemas import EpochData, VettingDossier


def render_diagnostic_plot(
    epochs: EpochData,
    dossier: VettingDossier,
    pgram: PeriodogramResult,
    output_path: str | Path,
) -> Path:
    """Render a publication-grade 4-panel diagnostic figure for a vetted candidate."""
    t_yr = np.asarray(epochs.obs_time_tcb_yr, dtype=np.float64)
    y = np.asarray(epochs.centroid_pos_al_mas, dtype=np.float64)
    sigma = np.asarray(epochs.centroid_pos_error_al_mas, dtype=np.float64)
    psi = np.asarray(epochs.scan_pos_angle_rad, dtype=np.float64)
    pi_al = np.asarray(epochs.parallax_factor_al, dtype=np.float64)

    x5 = design_matrix_5param(t_yr, psi, pi_al)
    _, resid_h0, _ = solve_student_t_irls(x5, y, sigma)

    comp0 = dossier.model_comparison.h1_kepler.components[0]
    p_yr = comp0.period_days / JULIAN_YEAR_DAYS
    xk = design_matrix_keplerian(t_yr, psi, pi_al, [(p_yr, comp0.eccentricity, comp0.tp_yr)])
    theta_k, resid_h1, _ = solve_student_t_irls(xk, y, sigma)
    orb_signal = xk[:, 5:9] @ theta_k[5:9]
    y_no5 = y - x5 @ theta_k[:5]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), dpi=130)
    fig.suptitle(
        f"{dossier.source_id} — {dossier.classification.value} [{dossier.confidence_tier}]\n"
        f"P={comp0.period_days:.1f} d, e={comp0.eccentricity:.2f}, a0={comp0.a0_mas:.3f} mas, "
        f"M2_min={comp0.m2_min_mjup:.2f} Mjup ({comp0.m2_min_msun:.3f} Msun)",
        fontsize=11,
        fontweight="bold",
    )

    # Panel 1: Joint Thiele-Innes Periodogram + Null p99 threshold
    ax = axes[0, 0]
    ax.plot(pgram.periods_days, pgram.delta_chi2, color="#1f77b4", lw=1.2)
    ax.set_xscale("log")
    ax.axvline(comp0.period_days, color="#d62728", ls="--", lw=1.1, label=f"Best P={comp0.period_days:.1f} d")
    null_p99 = next(
        (g.metrics.get("null_p99_delta_chi2") for g in dossier.gates if g.gate_name.startswith("Gate2")),
        None,
    )
    if null_p99 is not None:
        ax.axhline(null_p99, color="#ff7f0e", ls=":", lw=1.2, label=f"Perm Null p99={null_p99:.1f}")
    ax.set_xlabel("Trial Period (days)")
    ax.set_ylabel(r"Joint $\Delta\chi^2$ vs H0")
    ax.set_title("1. Joint 5-Param + Thiele-Innes Periodogram")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 2: Along-Scan Signal vs Time (5-param subtracted)
    ax = axes[0, 1]
    ax.errorbar(t_yr, y_no5, yerr=sigma, fmt="o", ms=3.5, alpha=0.65, color="#1f77b4", label="Data - 5p")
    ax.scatter(t_yr, orb_signal, s=16, color="#d62728", zorder=4, label="Keplerian AL model")
    ax.set_xlabel("Time relative to DR4 ref epoch (yr)")
    ax.set_ylabel("Along-scan displacement (mas)")
    ax.set_title("2. Along-Scan Reflex Signal vs Time")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 3: Reconstructed 2D Sky-Plane Photocenter Orbit
    ax = axes[1, 0]
    t_dense = np.linspace(0.0, p_yr, 250)
    X_d, Y_d = elliptical_rectangular_coords(t_dense, p_yr, comp0.eccentricity, comp0.tp_yr)
    ra_orb = comp0.thiele_innes_b_mas * X_d + comp0.thiele_innes_g_mas * Y_d
    dec_orb = comp0.thiele_innes_a_mas * X_d + comp0.thiele_innes_f_mas * Y_d
    ax.plot(ra_orb, dec_orb, color="#2ca02c", lw=1.8, label="Primary photocenter orbit")
    ax.scatter([0.0], [0.0], marker="+", s=80, color="black", label="Barycenter")
    ax.invert_xaxis()  # Astronomical East-left convention
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel(r"$\Delta\alpha^*$ (mas, East left)")
    ax.set_ylabel(r"$\Delta\delta$ (mas, North up)")
    ax.set_title("3. Reconstructed Sky-Plane Orbit")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 4: H0 vs H1 Normalized Residuals
    ax = axes[1, 1]
    ax.scatter(t_yr, resid_h0 / sigma, s=18, alpha=0.5, color="#7f7f7f", label="H0 single-star resid")
    ax.scatter(t_yr, resid_h1 / sigma, s=18, alpha=0.85, color="#2ca02c", label="H1 Keplerian resid")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.axhline(3.0, color="#d62728", ls=":", lw=0.8)
    ax.axhline(-3.0, color="#d62728", ls=":", lw=0.8)
    ax.set_xlabel("Time relative to DR4 ref epoch (yr)")
    ax.set_ylabel(r"Normalized residual ($\sigma$)")
    ax.set_title("4. Residual Whitening (H0 vs H1)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def write_vetting_dossier(
    dossier: VettingDossier,
    output_dir: str | Path,
    epochs: EpochData | None = None,
    pgram: PeriodogramResult | None = None,
) -> tuple[Path, Path]:
    """Write reproducible JSON + RNAAS-style Markdown vetting dossier (and optional diagnostic PNG)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / f"{dossier.source_id}_dossier.json"
    json_path.write_text(json.dumps(dossier.model_dump(), indent=2), encoding="utf-8")

    plot_name = f"{dossier.source_id}_diagnostic.png"
    if epochs is not None and pgram is not None:
        render_diagnostic_plot(epochs, dossier, pgram, out / plot_name)

    mc = dossier.model_comparison
    comp_lines = []
    active_comps = (
        mc.h2_kepler.components
        if (mc.h2_kepler is not None and (mc.delta_bic_h2_vs_h1 or 0.0) >= 15.0)
        else mc.h1_kepler.components
    )
    for idx, c in enumerate(active_comps, start=1):
        comp_lines.append(
            f"| Companion {idx} | {c.period_days:.2f} | {c.eccentricity:.3f} | {c.a0_mas:.4f} | "
            f"{c.inclination_deg:.1f} | {c.m2_min_mjup:.2f} | {c.m2_min_msun:.4f} | {c.predicted_rv_k1_kms:.2f} |"
        )

    gate_lines = []
    for g in dossier.gates:
        status = "PASS" if g.passed else "FAIL"
        detail = "; ".join(g.reasons) if g.reasons else json.dumps(g.metrics)
        gate_lines.append(f"| `{g.gate_name}` | **{status}** | {detail} |")

    md = "\n".join(
        [
            f"# Vetting Dossier: `{dossier.source_id}`",
            "",
            f"- **Classification:** `{dossier.classification.value}`",
            f"- **Confidence Tier:** `{dossier.confidence_tier}`",
            f"- **Passed All 4 Deterministic Gates:** `{dossier.passed_all_gates}`",
            f"- **Best Model (Student-$t$ BIC):** `{mc.best_model_name}`",
            f"- **Parallax:** {dossier.metadata.parallax_mas:.3f} ± {dossier.metadata.parallax_error_mas:.3f} mas "
            f"($d \\approx {1000.0 / dossier.metadata.parallax_mas:.1f}$ pc), Host Mass: {dossier.metadata.host_mass_msun:.2f} $M_\\odot$",
            "",
            "## Fitted Orbital Solution",
            "",
            "| Component | Period (d) | Ecc | $a_0$ (mas) | Inc (deg) | $M_{2,\\min}$ ($M_{\\rm Jup}$) | $M_{2,\\min}$ ($M_\\odot$) | Pred $K_1$ (km/s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            *comp_lines,
            "",
            "## Model Competition (Student-$t$ BIC)",
            "",
            f"- `H0_single`: {mc.h0_single.bic_student_t:.1f}",
            f"- `H_acc7`: {mc.h_acc7.bic_student_t:.1f} | `H_acc9`: {mc.h_acc9.bic_student_t:.1f}",
            f"- `H_scan` (scan-angle harmonic): {mc.h_scan.bic_student_t:.1f}",
            f"- `H1_kepler`: {mc.h1_kepler.bic_student_t:.1f} ($\\Delta\\mathrm{{BIC}}_{{H0-H1}} = {mc.delta_bic_h1_vs_h0:.1f}$, $\\Delta\\mathrm{{BIC}}_{{\\mathrm{{scan}}-H1}} = {mc.delta_bic_h1_vs_h_scan:.1f}$)",
            (
                f"- `H2_kepler`: {mc.h2_kepler.bic_student_t:.1f} ($\\Delta\\mathrm{{BIC}}_{{H1-H2}} = {mc.delta_bic_h2_vs_h1:.1f}$)"
                if mc.h2_kepler is not None
                else "- `H2_kepler`: not triggered"
            ),
            "",
            "## Deterministic 4-Gate Falsification Results",
            "",
            "| Gate | Status | Metrics / Rejection Reasons |",
            "|---|---|---|",
            *gate_lines,
            "",
            f"![Diagnostic Plot]({plot_name})" if epochs is not None else "",
            "",
        ]
    )
    md_path = out / f"{dossier.source_id}_dossier.md"
    md_path.write_text(md, encoding="utf-8")
    return json_path, md_path
