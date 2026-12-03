"""Publication-grade 4-panel 2D Sky-Plane Orbit + Shahaf Triple-Exclusion + CMD/SED Visualizer.

Generates a 200-dpi 4-panel dossier figure for any dual Astrometry+RVS or RV-locked candidate:
  (a) True 2D Sky-Plane Photocenter Orbit (d_alpha*, d_delta in mas, East left / North up)
      with Gaia's 1D along-scan epoch measurements projected along their scan angles psi_k.
  (b) Phase-Folded Radial Velocity Curve (or 1D AL Wobble Time Series for astrometry-only).
  (c) Shahaf et al. (2019, 2023) Darkness-vs-Mass-Ratio Exclusion Diagram (q = M2/M1 vs f_phot)
      showing the single-MS locus, equal-mass inner-MS-binary ceiling, and Class III compact zone.
  (d) Extinction-Corrected Gaia CMD (M_G,0 vs (BP-RP)_0) showing the single-star main sequence,
      +0.75 mag equal-mass twin locus, and 2MASS/WISE NIR excess + 5" neighbor status.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from star_finder.physics.astrometry import design_matrix_5param
from star_finder.physics.kepler import (
    JULIAN_YEAR_DAYS,
    campbell_to_thiele_innes,
    solve_kepler,
)
from star_finder.physics.shahaf import f_phot_single_ms, f_phot_triple_max
from star_finder.vetting.astrophysics import _MS_BP_RP, _MS_MG


def render_4panel_sky_shahaf_figure(
    source_id: str,
    title_subtitle: str,
    orbit: dict[str, float],
    t_ast_yr: np.ndarray,
    y_ast_mas: np.ndarray,
    s_ast_mas: np.ndarray,
    psi_rad: np.ndarray,
    pi_al: np.ndarray,
    m1_msun: float,
    mg_0: float,
    bp_rp_0: float,
    q_med: float,
    q_err: float,
    f_phot_med: float,
    f_phot_err: float,
    shahaf_info: dict[str, Any],
    neighbor_info: dict[str, Any] | None = None,
    sed_info: dict[str, Any] | None = None,
    t_rv_yr: np.ndarray | None = None,
    y_rv_kms: np.ndarray | None = None,
    s_rv_kms: np.ndarray | None = None,
    output_path: Path | None = None,
) -> Path:
    """Render and save the 4-panel 2D sky-orbit + Shahaf exclusion diagnostic PNG."""
    assert output_path is not None
    p_d = float(orbit["period_days"])
    p_yr = p_d / JULIAN_YEAR_DAYS
    ecc = float(np.clip(orbit["eccentricity"], 0.0, 0.95))
    tp_yr = float(orbit.get("tp_yr", 0.0))
    a0 = float(orbit["a0_mas"])
    inc_r = math.radians(float(orbit["inclination_deg"]))
    om_r = math.radians(float(orbit.get("omega_deg", 0.0)))
    Om_r = math.radians(float(orbit.get("big_omega_deg", 0.0)))
    k1 = float(orbit.get("k1_kms", 0.0))

    A, B, F, G = campbell_to_thiele_innes(a0, inc_r, om_r, Om_r)

    # Full 2D ellipse curve
    E_grid = np.linspace(0.0, 2.0 * math.pi, 320)
    X_g = np.cos(E_grid) - ecc
    Y_g = math.sqrt(max(1e-12, 1.0 - ecc * ecc)) * np.sin(E_grid)
    ra_g = B * X_g + G * Y_g   # East (+alpha*)
    dec_g = A * X_g + F * Y_g  # North (+delta)

    # Model 2D position at each Gaia transit + 1D residual projection onto 2D sky plane!
    M_ep = (2.0 * np.pi / p_yr) * (t_ast_yr - tp_yr)
    E_ep = solve_kepler(M_ep, ecc)
    X_ep = np.cos(E_ep) - ecc
    Y_ep = math.sqrt(max(1e-12, 1.0 - ecc * ecc)) * np.sin(E_ep)
    ra_ep = B * X_ep + G * Y_ep
    dec_ep = A * X_ep + F * Y_ep
    pred_al = ra_ep * np.sin(psi_rad) + dec_ep * np.cos(psi_rad)

    x5 = design_matrix_5param(t_ast_yr, psi_rad, pi_al)
    inv_v = 1.0 / (s_ast_mas * s_ast_mas)
    th5 = np.linalg.solve(x5.T @ (x5 * inv_v[:, None]) + 1e-12 * np.eye(5), x5.T @ ((y_ast_mas - pred_al) * inv_v))
    obs_al = y_ast_mas - x5 @ th5
    resid_al = obs_al - pred_al
    # Shift each transit's model (ra, dec) along its scan direction psi by resid_al!
    ra_obs = ra_ep + resid_al * np.sin(psi_rad)
    dec_obs = dec_ep + resid_al * np.cos(psi_rad)

    rc_style = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.85,
        "axes.labelcolor": "#1e293b",
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "axes.labelsize": 9.2,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#e2e8f0",
        "legend.framealpha": 0.92,
    }

    with plt.rc_context(rc_style):
        fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.2), dpi=200, facecolor="white")
        for ax in axes.flat:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(True, color="#e2e8f0", ls="--", lw=0.6, zorder=0)

        # ---- Panel (a): True 2D Sky-Plane Photocenter Orbit (East left, North up) ----
        ax = axes[0, 0]
        lim = max(float(np.max(np.abs(ra_g))), float(np.max(np.abs(dec_g))), float(np.percentile(np.abs(ra_obs), 95)), 0.1) * 1.25
        ax.axhline(0.0, color="#cbd5e1", lw=0.75, zorder=1)
        ax.axvline(0.0, color="#cbd5e1", lw=0.75, zorder=1)
        ax.plot(0.0, 0.0, "+", ms=8, color="#64748b", mew=1.3, zorder=2, label="System barycenter")
        ax.plot(ra_g, dec_g, color="#1d4ed8", lw=2.0, zorder=3, label=f"2D orbit ($a_0 = {a0:.2f}$ mas)")
        # Periastron marker (E = 0)
        ax.plot(ra_g[0], dec_g[0], "*", ms=10, color="#dc2626", zorder=6, label="Periastron")
        # Direction arrow
        ax.annotate(
            "", xy=(ra_g[22], dec_g[22]), xytext=(ra_g[10], dec_g[10]),
            arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.8), zorder=5,
        )
        # Plot Gaia 1D along-scan error segments & projected transit points
        for r_o, d_o, r_m, d_m, s_i, ps_i in zip(ra_obs, dec_obs, ra_ep, dec_ep, s_ast_mas, psi_rad):
            ax.plot([r_m, r_o], [d_m, d_o], color="#94a3b8", lw=0.7, alpha=0.65, zorder=2)
            dx = s_i * math.sin(ps_i)
            dy = s_i * math.cos(ps_i)
            ax.plot([r_o - dx, r_o + dx], [d_o - dy, d_o + dy], color="#0f766e", lw=1.0, alpha=0.65, zorder=3)
        ax.scatter(ra_obs, dec_obs, s=16, color="#0d9488", edgecolor="#0f172a", linewidth=0.35, alpha=0.88, zorder=4, label=f"Gaia transits ($N={len(t_ast_yr)}$)")
        ax.set_xlim(lim, -lim)  # Standard astronomical sky orientation: East to the LEFT!
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(r"$\Delta\alpha^*$ (mas, East $\leftarrow$)")
        ax.set_ylabel(r"$\Delta\delta$ (mas, North $\uparrow$)")
        ax.set_title("(a) 2D Sky-Plane Photocenter Orbit", loc="left", fontsize=9.8, fontweight="bold")
        ax.legend(fontsize=7.6, loc="upper right")

        # ---- Panel (b): Phase-Folded RVS or 1D AL Wobble ----
        ax = axes[0, 1]
        if t_rv_yr is not None and y_rv_kms is not None and s_rv_kms is not None and len(t_rv_yr) >= 5 and k1 > 0:
            ph_g = np.linspace(0.0, 1.0, 260)
            t_g = tp_yr + ph_g * p_yr
            E_rv_g = solve_kepler((2.0 * np.pi / p_yr) * (t_g - tp_yr), ecc)
            nu_g = 2.0 * np.arctan2(math.sqrt(1 + ecc) * np.sin(0.5 * E_rv_g), math.sqrt(1 - ecc) * np.cos(0.5 * E_rv_g))
            u_g = np.cos(nu_g + om_r) + ecc * math.cos(om_r)

            E_rv = solve_kepler((2.0 * np.pi / p_yr) * (t_rv_yr - tp_yr), ecc)
            nu_rv = 2.0 * np.arctan2(math.sqrt(1 + ecc) * np.sin(0.5 * E_rv), math.sqrt(1 - ecc) * np.cos(0.5 * E_rv))
            u_rv = np.cos(nu_rv + om_r) + ecc * math.cos(om_r)
            w_rv = 1.0 / np.maximum(s_rv_kms ** 2, 0.25)
            gamma = float(np.sum(w_rv * (y_rv_kms - k1 * u_rv)) / np.sum(w_rv))
            ph_rv = ((t_rv_yr - tp_yr) / p_yr) % 1.0

            ax.axhline(gamma, color="#94a3b8", ls=":", lw=0.9)
            ax.errorbar(ph_rv, y_rv_kms, yerr=s_rv_kms, fmt="o", ms=3.5, color="#475569", alpha=0.55, elinewidth=0.8, label=f"RVS epochs ($N={len(t_rv_yr)}$)")
            ax.plot(ph_g, gamma + k1 * u_g, color="#b91c1c", lw=2.0, label=f"Joint RV ($K_1={k1:.1f}$ km s$^{{-1}}$)")
            ax.set_xlim(-0.03, 1.03)
            ax.set_xlabel(f"Orbital phase ($P = {p_d:.1f}$ d, $e = {ecc:.2f}$)")
            ax.set_ylabel("Radial velocity (km s$^{-1}$)")
            ax.set_title("(b) Phase-Folded Gaia RVS Velocities", loc="left", fontsize=9.8, fontweight="bold")
            ax.legend(fontsize=7.8, loc="best")
        else:
            ax.axhline(0.0, color="#cbd5e1", lw=0.8)
            ax.errorbar(t_ast_yr + 2017.5, obs_al, yerr=s_ast_mas, fmt="o", ms=3.8, color="#1d4ed8", alpha=0.8, elinewidth=0.8, label="Observed AL wobble")
            ax.plot(t_ast_yr + 2017.5, pred_al, "s", ms=3.2, color="#b91c1c", alpha=0.8, label="Model AL prediction")
            ax.set_xlabel("Observation epoch (Julian year)")
            ax.set_ylabel("Along-scan orbital offset (mas)")
            ax.set_title(f"(b) Along-Scan Orbital Signal ($P = {p_d:.1f}$ d)", loc="left", fontsize=9.8, fontweight="bold")
            ax.legend(fontsize=7.8, loc="best")

        # ---- Panel (c): Shahaf Darkness-vs-Mass-Ratio Exclusion Diagram ----
        ax = axes[1, 0]
        q_grid = np.linspace(0.05, max(2.2, q_med + 3.0 * q_err + 0.3), 260)
        fp_ms_curve = f_phot_single_ms(q_grid, m1_msun, mg_primary=mg_0)
        fp_tr_curve = f_phot_triple_max(q_grid, m1_msun, mg_primary=mg_0)

        ax.axhspan(1.0, 1.12, color="#94a3b8", alpha=0.20, label="Unphysical ($f_{\\rm phot} > 1$)")
        ax.fill_between(q_grid, fp_tr_curve, 1.0, where=(fp_tr_curve < 1.0), color="#0d9488", alpha=0.14, label="Class III: Compact Remnant Zone")
        ax.plot(q_grid, fp_ms_curve, "--", color="#d97706", lw=1.7, label="Single MS companion")
        ax.plot(q_grid, fp_tr_curve, "-", color="#b91c1c", lw=1.8, label="Max equal-mass MS inner binary")
        ax.errorbar(
            [q_med], [f_phot_med], xerr=[q_err], yerr=[f_phot_err],
            fmt="o", ms=8.0, color="#1d4ed8", markeredgecolor="white", markeredgewidth=1.0,
            ecolor="#1d4ed8", elinewidth=1.8, capsize=3.5, zorder=6,
            label=f"This system ({shahaf_info.get('shahaf_code', '')})",
        )
        ax.set_xlim(0.0, float(q_grid[-1]))
        ax.set_ylim(0.0, 1.12)
        ax.set_xlabel(r"Companion-to-host mass ratio $q = M_2 / M_1$")
        ax.set_ylabel(r"Photocenter ratio $f_{\mathrm{phot}} = a_0 / a_1$")
        ax.set_title(
            f"(c) Shahaf Triple Exclusion ($P_{{\\rm Class\\,III}} = {shahaf_info.get('p_above_triple_max', 0)*100:.0f}\\%$)",
            loc="left", fontsize=9.8, fontweight="bold",
        )
        ax.legend(fontsize=7.3, loc="lower right")

        # ---- Panel (d): Extinction-Corrected Gaia CMD + Vetting Summary Box ----
        ax = axes[1, 1]
        ax.plot(_MS_BP_RP, _MS_MG, "-", color="#334155", lw=1.8, label="Single-star Main Sequence")
        ax.plot(_MS_BP_RP, _MS_MG - 0.75, "--", color="#b91c1c", lw=1.3, alpha=0.8, label="Equal-mass twin binary ($-0.75$ mag)")
        ax.scatter([bp_rp_0], [mg_0], s=110, marker="*", color="#1d4ed8", edgecolor="#0f172a", linewidth=0.7, zorder=6, label="Host star (de-reddened)")
        ax.invert_yaxis()
        ax.set_xlim(-0.1, 3.6)
        ax.set_ylim(14.5, -0.5)
        ax.set_xlabel(r"De-reddened Gaia color $(BP - RP)_0$ (mag)")
        ax.set_ylabel(r"Absolute magnitude $M_{G,0}$ (mag)")
        ax.set_title("(d) Host Star CMD & Multi-Archive Vetting", loc="left", fontsize=9.8, fontweight="bold")
        ax.legend(fontsize=7.6, loc="lower left")

        # Concise anti-impostor summary box in upper-right of CMD panel
        notes = [f"Host $M_1 = {m1_msun:.2f}\\,M_\\odot$, $M_{{G,0}} = {mg_0:.2f}$"]
        if neighbor_info:
            notes.append(f"5\" Gaia neighbors: {neighbor_info.get('status', 'N/A')} (N={neighbor_info.get('n_neighbors_5arcsec', 0)})")
        if sed_info:
            nir = sed_info.get("nir_excess_mag")
            if nir is not None:
                notes.append(f"2MASS $(G-K_s)_0$ excess: {nir:+.2f} mag")
            sp = sed_info.get("archival_spectra") or []
            notes.append(f"Public spectra: {', '.join(s['survey'] for s in sp) if sp else 'None in LAMOST/APOGEE/GALAH'}")
        ax.text(
            0.97, 0.96, "\n".join(notes), transform=ax.transAxes,
            ha="right", va="top", fontsize=7.6, color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.94),
        )

        fig.suptitle(f"Gaia DR4 {source_id}  —  {title_subtitle}", fontsize=11.0, fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.955])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, facecolor="white")
        plt.close(fig)
    return output_path
