"""Simultaneous Joint Astrometry + RVS Bayesian MCMC Orbit Fitter.

Couples Gaia DR4 along-scan epoch astrometry (Student-t, nu=4) and independent Gaia DR4
RVS radial velocities (Student-t, nu=6, with additive RV jitter) under a single shared 3D
Keplerian orbit (P, e, Tp, omega_1, Omega, i, a_0, K1_RV):
  - Enforces exact physical phase/sign coupling between astrometric Thiele-Innes (A,B,F,G)
    and RVS radial velocity v(t) = gamma + K1_RV * (cos(nu + omega_1) + e*cos(omega_1)),
    uniquely breaking the 180-deg astrometric node degeneracy (omega_1, Omega) <-> (+pi, +pi).
  - Analytically profiles out the 5 linear astrometric parameters (d_alpha, d_delta, plx,
    pm_ra, pm_dec) and systemic RV (gamma) at every step (Rao-Blackwellized / conditional).
  - Separately constrains photocenter semi-major axis a_0 and true primary RV semi-amplitude
    K1_RV, yielding BOTH the exact dilution-free dynamical companion mass M2_dyn (from K1_RV
    + astrometric sin(i)) AND the photocenter dilution ratio a_0 / a_1 = K1_ast / K1_RV!
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import emcee
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from star_finder.models.likelihood import solve_student_t_irls, solve_wls
from star_finder.models.posterior import _render_corner_plot, compute_split_rhat_and_ess
from star_finder.physics.astrometry import design_matrix_5param, design_matrix_keplerian
from star_finder.physics.kepler import (
    JULIAN_YEAR_DAYS,
    M_SUN_PER_M_JUP,
    campbell_to_thiele_innes,
    predicted_rv_semiamplitude_kms,
    solve_dark_companion_mass,
    solve_kepler,
)
from star_finder.schemas import EpochData, SourceMetadata

# f(M) [Msun] = 1.036149e-7 * P_days * K1_kms^3 * (1 - e^2)^(3/2)
MASS_FUNC_CONST = 1.036149e-7
# Gaia RVS obs_time_rv is BJD - 2455197.5 (days since J2010.0); J2017.5 = 2740.375 d
GAIA_RVS_REF_DAYS_J2017_5 = 2740.375


def _clean_rvs_dataframe(rvs_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter raw Gaia DR4 RvsEpochParametersSingle rows with robust MAD outlier clipping."""
    clean = rvs_df[
        rvs_df["radial_velocity"].notna()
        & rvs_df["radial_velocity_error"].notna()
        & (rvs_df["radial_velocity_error"] > 0)
        & (rvs_df["outlier_status"].fillna(0) == 0)
        & (rvs_df["rv_outlier_probability"].fillna(0.0) < 0.7)
    ]
    if "rv_validity_flag" in clean.columns and (clean["rv_validity_flag"].fillna(False) == True).sum() >= 8:
        clean = clean[clean["rv_validity_flag"] == True]
    if len(clean) < 5:
        return np.array([]), np.array([]), np.array([])

    t_rv_yr = (clean["obs_time_rv"].to_numpy(dtype=np.float64) - GAIA_RVS_REF_DAYS_J2017_5) / JULIAN_YEAR_DAYS
    rv = clean["radial_velocity"].to_numpy(dtype=np.float64)
    rv_err = clean["radial_velocity_error"].to_numpy(dtype=np.float64)

    rv_med = float(np.median(rv))
    rv_mad = float(max(1.4826 * np.median(np.abs(rv - rv_med)), 5.0))
    inlier = (np.abs(rv - rv_med) <= max(6.0 * rv_mad, 80.0)) & (rv_err <= 40.0)
    if int(np.sum(inlier)) >= 5:
        t_rv_yr, rv, rv_err = t_rv_yr[inlier], rv[inlier], rv_err[inlier]
    return t_rv_yr, rv, rv_err


def _student_t_loglike(resid: np.ndarray, sigma: np.ndarray, nu: float) -> float:
    """Exact normalized Student-t log-likelihood (excluding constant gamma factor)."""
    z2 = (resid / sigma) ** 2
    return float(-np.sum(np.log(sigma)) - 0.5 * (nu + 1.0) * np.sum(np.log1p(z2 / nu)))


def _rv_unit_curve(t_yr: np.ndarray, p_yr: float, ecc: float, tp_yr: float, omega_rad: float) -> np.ndarray:
    M = (2.0 * np.pi / p_yr) * (t_yr - tp_yr)
    E = solve_kepler(M, ecc)
    nu = 2.0 * np.arctan2(math.sqrt(1.0 + ecc) * np.sin(0.5 * E), math.sqrt(1.0 - ecc) * np.cos(0.5 * E))
    return np.cos(nu + omega_rad) + ecc * math.cos(omega_rad)


def _summarize(arr: np.ndarray) -> dict[str, float]:
    p16, p50, p84 = np.percentile(arr, [16.0, 50.0, 84.0])
    return {
        "median": round(float(p50), 4),
        "err_plus": round(float(p84 - p50), 4),
        "err_minus": round(float(p50 - p16), 4),
        "p16": round(float(p16), 4),
        "p84": round(float(p84), 4),
    }


def run_simultaneous_joint_mcmc(
    epochs: EpochData,
    metadata: SourceMetadata,
    init_comp: dict[str, Any],
    rvs_df: pd.DataFrame,
    k1_rv_init: float,
    host_mass_override: float | None = None,
    n_walkers: int = 32,
    n_steps: int = 1200,
    n_burn: int = 450,
    seed: int = 42,
    figure_path: Path | None = None,
    corner_path: Path | None = None,
    pretty_class_label: str = "3D Binary Candidate",
) -> dict[str, Any]:
    """Run simultaneous joint astrometry + RVS emcee MCMC on one star."""
    t_ast = np.asarray(epochs.obs_time_tcb_yr, dtype=np.float64)
    y_ast = np.asarray(epochs.centroid_pos_al_mas, dtype=np.float64)
    s_ast = np.asarray(epochs.centroid_pos_error_al_mas, dtype=np.float64)
    psi_ast = np.asarray(epochs.scan_pos_angle_rad, dtype=np.float64)
    pi_ast = np.asarray(epochs.parallax_factor_al, dtype=np.float64)

    t_rv, y_rv, s_rv = _clean_rvs_dataframe(rvs_df)
    if len(t_rv) < 5:
        raise ValueError(f"Insufficient clean RVS epochs ({len(t_rv)}) for joint MCMC on {metadata.source_id}")

    # Precompute weighted 5-parameter astrometric projector (exact conditional Gaussian/WLS profile)
    x5 = design_matrix_5param(t_ast, psi_ast, pi_ast)
    inv_s2 = 1.0 / (s_ast * s_ast)
    x5_w = x5 * inv_s2[:, None]
    xtx_inv_xt = np.linalg.solve(x5.T @ x5_w + 1e-12 * np.eye(5), x5_w.T)  # (5, N_ast)

    # Initial Campbell values & unique 180-deg sign resolution using raw RVS!
    p0_days = float(init_comp["period_days"])
    p0_yr = p0_days / JULIAN_YEAR_DAYS
    e0 = float(np.clip(init_comp["eccentricity"], 0.02, 0.85))
    tp0_yr = float(init_comp["tp_yr"])
    a0_init = max(0.03, float(init_comp["a0_mas"]))
    inc0_rad = math.radians(float(np.clip(init_comp["inclination_deg"], 5.0, 175.0)))
    om0_rad = math.radians(float(init_comp["omega_deg"])) % (2.0 * math.pi)
    Om0_rad = math.radians(float(init_comp["big_omega_deg"])) % (2.0 * math.pi)

    # Test both (omega, Omega) and (omega + pi, Omega + pi) against RVS to uniquely break the node flip!
    def _eval_rv_sign(om_try: float) -> tuple[float, float]:
        u = _rv_unit_curve(t_rv, p0_yr, e0, tp0_yr, om_try)
        th, _, _ = solve_wls(np.column_stack([np.ones_like(u), u]), y_rv, s_rv)
        return float(th[1]), float(th[0])

    k_plus, _ = _eval_rv_sign(om0_rad)
    k_flip, _ = _eval_rv_sign((om0_rad + math.pi) % (2.0 * math.pi))
    if k_flip > k_plus:
        om0_rad = (om0_rad + math.pi) % (2.0 * math.pi)
        Om0_rad = (Om0_rad + math.pi) % (2.0 * math.pi)
        k_best_raw = max(0.5, k_flip)
    else:
        k_best_raw = max(0.5, k_plus)

    # Blend initial K1 between catalog RVS K1 and locked raw RVS fit
    k1_0 = float(np.clip(0.5 * (k_best_raw + max(0.5, k1_rv_init)), 0.3, 180.0))
    phase0 = (tp0_yr / p0_yr) % 1.0

    # Parameter vector (9D physical orbital parameters):
    # [0] ln_P_yr
    # [1] sqrt_e * cos(omega_1)
    # [2] sqrt_e * sin(omega_1)
    # [3] phase_tp in [0, 1)  (wrapped smoothly via sin/cos? Using linear phase with periodic wrap works cleanly with DEMove)
    # [4] ln_a0_mas
    # [5] cos_i in (-1, 1)
    # [6] Omega_rad (periodic mod 2pi)
    # [7] ln_K1_kms  (K1 > 0 enforced -> breaks astrometric node flip uniquely!)
    # [8] ln_sigma_jit_kms
    ln_p_min = math.log(max(10.0, 0.72 * p0_days) / JULIAN_YEAR_DAYS)
    ln_p_max = math.log(min(3000.0, 1.32 * p0_days) / JULIAN_YEAR_DAYS)
    cos_psi = np.cos(psi_ast)
    sin_psi = np.sin(psi_ast)

    def _model_ast_wobble(p_yr: float, ecc: float, tp_yr: float, a0: float, inc_r: float, om_r: float, Om_r: float) -> np.ndarray:
        A, B, F, G = campbell_to_thiele_innes(a0, inc_r, om_r, Om_r)
        M = (2.0 * np.pi / p_yr) * (t_ast - tp_yr)
        E = solve_kepler(M, ecc)
        X = np.cos(E) - ecc
        Y = math.sqrt(max(1e-12, 1.0 - ecc * ecc)) * np.sin(E)
        d_ra_star = B * X + G * Y
        d_dec = A * X + F * Y
        return d_ra_star * sin_psi + d_dec * cos_psi

    def log_prob(theta: np.ndarray) -> float:
        ln_p, se_c, se_s, ph, ln_a0, cos_i, Om_r, ln_k1, ln_jit = theta
        if not (ln_p_min <= ln_p <= ln_p_max):
            return -np.inf
        ecc = se_c * se_c + se_s * se_s
        if ecc >= 0.90:
            return -np.inf
        if not (-0.9995 <= cos_i <= 0.9995):
            return -np.inf
        if not (-4.5 <= ln_a0 <= 3.0):
            return -np.inf
        if not (-2.0 <= ln_k1 <= 5.5):
            return -np.inf
        if not (-3.5 <= ln_jit <= 3.5):
            return -np.inf

        p_yr = math.exp(ln_p)
        om_r = math.atan2(se_s, se_c) % (2.0 * math.pi)
        tp_yr = (ph % 1.0) * p_yr
        a0 = math.exp(ln_a0)
        inc_r = math.acos(cos_i)
        k1 = math.exp(ln_k1)
        jit = math.exp(ln_jit)

        # 1. Astrometric Student-t (nu=4) log-likelihood profiling out 5 linear single-star params
        w_orb = _model_ast_wobble(p_yr, ecc, tp_yr, a0, inc_r, om_r, Om_r)
        y_rem = y_ast - w_orb
        th5 = xtx_inv_xt @ y_rem
        resid_ast = y_rem - x5 @ th5
        ll_ast = _student_t_loglike(resid_ast, s_ast, nu=4.0)

        # 2. Independent RVS Student-t (nu=6) log-likelihood profiling out systemic velocity gamma
        u_rv = _rv_unit_curve(t_rv, p_yr, ecc, tp_yr, om_r)
        s_rv_eff = np.sqrt(s_rv * s_rv + jit * jit)
        w_rv = 1.0 / (s_rv_eff * s_rv_eff)
        v_rem = y_rv - k1 * u_rv
        gamma = float(np.sum(w_rv * v_rem) / np.sum(w_rv))
        resid_rv = v_rem - gamma
        ll_rv = _student_t_loglike(resid_rv, s_rv_eff, nu=6.0)

        # Weakly informative regularization on RV jitter (half-Cauchy-like penalty against huge jitter)
        lp_jit = -0.5 * (jit / 15.0) ** 2
        # Mild physical prior on ln_a0 / ln_k1 (flat in log-space = Jeffreys scale prior)
        return ll_ast + ll_rv + lp_jit

    ndim = 9
    center = np.array([
        math.log(p0_yr),
        math.sqrt(e0) * math.cos(om0_rad),
        math.sqrt(e0) * math.sin(om0_rad),
        phase0,
        math.log(a0_init),
        math.cos(inc0_rad),
        Om0_rad,
        math.log(k1_0),
        math.log(2.0),
    ], dtype=np.float64)

    scales = np.array([0.008, 0.04, 0.04, 0.02, 0.05, 0.04, 0.08, 0.08, 0.25], dtype=np.float64)
    rng = np.random.default_rng(seed)
    p0 = np.empty((n_walkers, ndim), dtype=np.float64)
    for w_idx in range(n_walkers):
        for _ in range(80):
            cand = center + rng.normal(0.0, scales)
            cand[1] = np.clip(cand[1], -0.92, 0.92)
            cand[2] = np.clip(cand[2], -0.92, 0.92)
            if cand[1] ** 2 + cand[2] ** 2 >= 0.88:
                continue
            cand[5] = np.clip(cand[5], -0.995, 0.995)
            if np.isfinite(log_prob(cand)):
                p0[w_idx] = cand
                break
        else:
            p0[w_idx] = center

    moves = [(emcee.moves.DEMove(), 0.7), (emcee.moves.DESnookerMove(), 0.3)]
    sampler = emcee.EnsembleSampler(n_walkers, ndim, log_prob, moves=moves)
    sampler.run_mcmc(p0, n_steps, progress=False)

    chain = sampler.get_chain(discard=n_burn)  # (n_keep, n_walkers, 9)
    # Wrap periodic coordinates (phase & Omega) around their circular mean before split-Rhat!
    chain_rhat = chain.copy()
    for col, period_w in ((3, 1.0), (6, 2.0 * math.pi)):
        ang = (chain_rhat[:, :, col] / period_w) * (2.0 * math.pi)
        mean_ang = math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang))))
        diff = ((ang - mean_ang + math.pi) % (2.0 * math.pi)) - math.pi
        chain_rhat[:, :, col] = diff * (period_w / (2.0 * math.pi))

    # Compute split-Rhat on physical core parameters (P, sqrt_e*cos, sqrt_e*sin, a0, cos_i, K1)
    core_chain = chain_rhat[:, :, [0, 1, 2, 4, 5, 7]]
    max_rhat, min_ess = compute_split_rhat_and_ess(core_chain)

    flat = chain.reshape(-1, ndim)
    flat_lp = sampler.get_log_prob(discard=n_burn).reshape(-1)
    best_idx = int(np.argmax(flat_lp))
    best_theta = flat[best_idx]

    if len(flat) > 2000:
        pick = rng.choice(len(flat), size=2000, replace=False)
        flat_sub = flat[pick]
    else:
        flat_sub = flat

    n_draws = len(flat_sub)
    p_days_arr = np.exp(flat_sub[:, 0]) * JULIAN_YEAR_DAYS
    ecc_arr = flat_sub[:, 1] ** 2 + flat_sub[:, 2] ** 2
    om_deg_arr = np.degrees(np.arctan2(flat_sub[:, 2], flat_sub[:, 1]) % (2.0 * math.pi))
    a0_arr = np.exp(flat_sub[:, 4])
    inc_rad_arr = np.arccos(np.clip(flat_sub[:, 5], -0.9999, 0.9999))
    inc_deg_arr = np.degrees(inc_rad_arr)
    Om_deg_arr = np.degrees(flat_sub[:, 6] % (2.0 * math.pi))
    k1_rv_arr = np.exp(flat_sub[:, 7])
    jit_arr = np.exp(flat_sub[:, 8])

    # Propagate host mass (prefer NASA TIC mass if supplied, with honest 12% systematic floor) and parallax!
    m1_med = float(host_mass_override) if (host_mass_override and host_mass_override > 0.1) else float(metadata.host_mass_msun)
    m1_sig = max(0.12 * m1_med, float(metadata.host_mass_err_msun))
    m1_draws = np.maximum(0.10, rng.normal(m1_med, m1_sig, size=n_draws))
    plx_draws = np.maximum(0.05, rng.normal(metadata.parallax_mas, max(metadata.parallax_error_mas, 0.01), size=n_draws))

    # Exact dilution-free dynamical companion mass M2_dyn from (P, e, K1_RV, sin i, M1)!
    # f(M) / sin^3(i) = M2^3 / (M1 + M2)^2
    sin_i_arr = np.maximum(0.05, np.sin(inc_rad_arr))
    fm_spec_arr = MASS_FUNC_CONST * p_days_arr * (k1_rv_arr ** 3) * np.power(np.maximum(1e-6, 1.0 - ecc_arr ** 2), 1.5)
    fm_true_arr = fm_spec_arr / (sin_i_arr ** 3)
    m2_dyn_msun_arr = np.array([solve_dark_companion_mass(float(fm), float(m1)) for fm, m1 in zip(fm_true_arr, m1_draws)])
    m2_dyn_mjup_arr = m2_dyn_msun_arr * M_SUN_PER_M_JUP

    # Predicted photocenter RV amplitude K1_ast and exact photocenter dilution ratio a0/a1 = K1_ast / K1_RV!
    k1_ast_arr = np.array([
        predicted_rv_semiamplitude_kms(float(a0), float(plx), float(pd_i), float(ec), float(ir))
        for a0, plx, pd_i, ec, ir in zip(a0_arr, plx_draws, p_days_arr, ecc_arr, inc_rad_arr)
    ])
    dilution_ratio_arr = k1_ast_arr / np.maximum(k1_rv_arr, 0.05)

    # Render publication-grade 200-dpi 3-panel Joint Posterior figure if requested
    corr_r = 0.0
    if figure_path is not None:
        corr_r = _render_joint_posterior_figure(
            t_ast=t_ast,
            y_ast=y_ast,
            s_ast=s_ast,
            psi_ast=psi_ast,
            pi_ast=pi_ast,
            x5=x5,
            xtx_inv_xt=xtx_inv_xt,
            t_rv=t_rv,
            y_rv=y_rv,
            s_rv=s_rv,
            best_theta=best_theta,
            flat_sub=flat_sub,
            source_id=metadata.source_id,
            pretty_class_label=pretty_class_label,
            m2_dyn_msun_sum=_summarize(m2_dyn_msun_arr),
            m2_dyn_mjup_sum=_summarize(m2_dyn_mjup_arr),
            inc_sum=_summarize(inc_deg_arr),
            p_sum=_summarize(p_days_arr),
            dil_sum=_summarize(dilution_ratio_arr),
            output_path=figure_path,
        )

    if corner_path is not None:
        use_mjup = float(np.median(m2_dyn_mjup_arr)) < 120.0
        _render_corner_plot(
            samples_dict={
                "Period (d)": p_days_arr,
                "Eccentricity": ecc_arr,
                "Inc (deg)": inc_deg_arr,
                r"$K_1$ (km s$^{-1}$)": k1_rv_arr,
                r"$M_{2,\mathrm{dyn}}$ ($M_{\mathrm{Jup}}$)" if use_mjup else r"$M_{2,\mathrm{dyn}}$ ($M_\odot$)": (
                    m2_dyn_mjup_arr if use_mjup else m2_dyn_msun_arr
                ),
                r"$a_0 / a_1$": np.clip(dilution_ratio_arr, 0.0, 2.5),
            },
            title=f"Gaia DR4 {metadata.source_id} Joint Posterior (split-$\\hat{{R}}$ = {max_rhat:.3f})",
            output_path=corner_path,
        )

    return {
        "source_id": metadata.source_id,
        "sampler": "simultaneous_joint_ast_rvs_emcee",
        "n_ast_transits": int(len(t_ast)),
        "n_rv_epochs": int(len(t_rv)),
        "host_mass_used_msun": round(m1_med, 3),
        "host_mass_err_used_msun": round(m1_sig, 3),
        "max_rhat": round(float(max_rhat), 4),
        "min_ess": round(float(min_ess), 1),
        "converged": bool(max_rhat <= 1.10 and min_ess >= 30.0),
        "ast_corr_r": round(float(corr_r), 3),
        "period_days": _summarize(p_days_arr),
        "eccentricity": _summarize(ecc_arr),
        "a0_mas": _summarize(a0_arr),
        "inclination_deg": _summarize(inc_deg_arr),
        "omega_deg": _summarize(om_deg_arr),
        "big_omega_deg": _summarize(Om_deg_arr),
        "k1_rv_kms": _summarize(k1_rv_arr),
        "k1_ast_kms": _summarize(k1_ast_arr),
        "rv_jitter_kms": _summarize(jit_arr),
        "dilution_a0_over_a1": _summarize(dilution_ratio_arr),
        "m2_dyn_msun": _summarize(m2_dyn_msun_arr),
        "m2_dyn_mjup": _summarize(m2_dyn_mjup_arr),
    }


def _render_joint_posterior_figure(
    t_ast: np.ndarray,
    y_ast: np.ndarray,
    s_ast: np.ndarray,
    psi_ast: np.ndarray,
    pi_ast: np.ndarray,
    x5: np.ndarray,
    xtx_inv_xt: np.ndarray,
    t_rv: np.ndarray,
    y_rv: np.ndarray,
    s_rv: np.ndarray,
    best_theta: np.ndarray,
    flat_sub: np.ndarray,
    source_id: str,
    pretty_class_label: str,
    m2_dyn_msun_sum: dict[str, float],
    m2_dyn_mjup_sum: dict[str, float],
    inc_sum: dict[str, float],
    p_sum: dict[str, float],
    dil_sum: dict[str, float],
    output_path: Path,
) -> float:
    ln_p, se_c, se_s, ph, ln_a0, cos_i, Om_r, ln_k1, ln_jit = best_theta
    p_yr = math.exp(ln_p)
    p_days = p_yr * JULIAN_YEAR_DAYS
    ecc = se_c * se_c + se_s * se_s
    om_r = math.atan2(se_s, se_c) % (2.0 * math.pi)
    tp_yr = (ph % 1.0) * p_yr
    a0 = math.exp(ln_a0)
    inc_r = math.acos(float(np.clip(cos_i, -0.9999, 0.9999)))
    k1 = math.exp(ln_k1)
    jit = math.exp(ln_jit)

    A, B, F, G = campbell_to_thiele_innes(a0, inc_r, om_r, Om_r)
    M = (2.0 * np.pi / p_yr) * (t_ast - tp_yr)
    E = solve_kepler(M, ecc)
    X = np.cos(E) - ecc
    Y = math.sqrt(max(1e-12, 1.0 - ecc * ecc)) * np.sin(E)
    pred_w = (B * X + G * Y) * np.sin(psi_ast) + (A * X + F * Y) * np.cos(psi_ast)
    th5 = xtx_inv_xt @ (y_ast - pred_w)
    obs_w = y_ast - x5 @ th5
    resid_k = obs_w - pred_w
    _, resid_0, _ = solve_student_t_irls(x5, y_ast, s_ast)
    corr_r = float(np.corrcoef(pred_w, obs_w)[0, 1])

    # RVS best-fit + posterior credible band across 80 posterior draws!
    u_rv = _rv_unit_curve(t_rv, p_yr, ecc, tp_yr, om_r)
    s_rv_eff = np.sqrt(s_rv * s_rv + jit * jit)
    w_rv = 1.0 / (s_rv_eff * s_rv_eff)
    gamma_best = float(np.sum(w_rv * (y_rv - k1 * u_rv)) / np.sum(w_rv))
    ph_rv = ((t_rv - tp_yr) / p_yr) % 1.0
    ph_grid = np.linspace(0.0, 1.0, 260)
    rv_best_curve = gamma_best + k1 * _rv_unit_curve(tp_yr + ph_grid * p_yr, p_yr, ecc, tp_yr, om_r)

    draw_curves = []
    step = max(1, len(flat_sub) // 80)
    for row in flat_sub[::step][:80]:
        lp_i, c_i, s_i, ph_i, _, _, _, lk_i, lj_i = row
        py_i = math.exp(lp_i)
        ec_i = c_i * c_i + s_i * s_i
        om_i = math.atan2(s_i, c_i) % (2.0 * math.pi)
        tp_i = (ph_i % 1.0) * py_i
        k_i = math.exp(lk_i)
        j_i = math.exp(lj_i)
        u_i = _rv_unit_curve(t_rv, py_i, ec_i, tp_i, om_i)
        w_i = 1.0 / (s_rv * s_rv + j_i * j_i)
        g_i = float(np.sum(w_i * (y_rv - k_i * u_i)) / np.sum(w_i))
        # Evaluate on MAP phase grid (aligned to MAP epoch tp_yr + ph_grid * p_yr)
        t_eval = tp_yr + ph_grid * p_yr
        draw_curves.append(g_i + k_i * _rv_unit_curve(t_eval, py_i, ec_i, tp_i, om_i))
    draw_arr = np.asarray(draw_curves)
    rv_lo, rv_hi = np.percentile(draw_arr, [16.0, 84.0], axis=0)

    # Phase-binned RV means
    edges = np.linspace(0.0, 1.0, 7)
    bc, bm, be = [], [], []
    for b0, b1 in zip(edges[:-1], edges[1:]):
        m = (ph_rv >= b0) & (ph_rv < b1)
        if np.any(m):
            wb = 1.0 / (s_rv_eff[m] ** 2)
            bc.append(float(np.mean(ph_rv[m])))
            bm.append(float(np.sum(wb * y_rv[m]) / np.sum(wb)))
            be.append(float(math.sqrt(1.0 / np.sum(wb))))

    rc_style = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.85,
        "axes.labelcolor": "#1e293b",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.labelsize": 9.5,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#e2e8f0",
        "legend.framealpha": 0.92,
    }

    with plt.rc_context(rc_style):
        fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5), dpi=200, facecolor="white")
        for ax in axes:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(direction="out", length=3.5, width=0.8)
            ax.grid(True, color="#e2e8f0", linestyle="--", linewidth=0.6, alpha=0.85, zorder=0)

        # Panel (a): Astrometry
        ax = axes[0]
        lim = max(float(np.max(np.abs(pred_w))), float(np.max(np.abs(obs_w)))) * 1.14
        ax.axhline(0.0, color="#cbd5e1", lw=0.75, zorder=1)
        ax.axvline(0.0, color="#cbd5e1", lw=0.75, zorder=1)
        ax.plot([-lim, lim], [-lim, lim], color="#b91c1c", lw=1.45, ls="--", zorder=2, label=f"1:1 identity ($r = {corr_r:.2f}$)")
        ax.errorbar(
            pred_w, obs_w, yerr=s_ast, fmt="o", ms=3.9, color="#1d4ed8",
            markeredgecolor="#0f172a", markeredgewidth=0.35, ecolor="#64748b",
            elinewidth=0.8, alpha=0.85, zorder=3, label=f"Gaia transits ($N = {len(t_ast)}$)",
        )
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Predicted AL offset (mas)")
        ax.set_ylabel("Observed AL offset (mas)")
        ax.set_title("(a) Along-Scan Astrometry", loc="left", fontsize=10.0, fontweight="bold", color="#0f172a", pad=8)
        ax.legend(fontsize=8.0, loc="upper left")

        # Panel (b): Simultaneous Joint RVS Fit + 1-sigma Posterior Band
        ax = axes[1]
        ax.axhline(gamma_best, color="#94a3b8", ls=":", lw=0.95, zorder=1)
        ax.fill_between(ph_grid, rv_lo, rv_hi, color="#dc2626", alpha=0.16, zorder=2, label=r"Joint MCMC $1\sigma$ band")
        ax.errorbar(
            ph_rv, y_rv, yerr=s_rv, fmt="o", ms=2.8, alpha=0.34, color="#64748b",
            elinewidth=0.7, zorder=3, label=f"RVS epochs ($N = {len(t_rv)}$)",
        )
        ax.plot(ph_grid, rv_best_curve, color="#b91c1c", lw=1.85, zorder=4, label=f"Joint fit ($K_1 = {k1:.1f}$ km s$^{{-1}}$)")
        ax.errorbar(
            bc, bm, yerr=be, fmt="s", ms=6.2, color="#0369a1", markeredgecolor="white",
            markeredgewidth=0.8, ecolor="#0369a1", elinewidth=1.4, capsize=2.5, zorder=5, label="Phase-binned mean",
        )
        ax.set_xlim(-0.03, 1.03)
        ax.set_xlabel(f"Orbital phase ($P = {p_days:.2f}$ d)")
        ax.set_ylabel("Radial velocity (km s$^{-1}$)")
        ax.set_title("(b) Simultaneous Joint RVS Fit", loc="left", fontsize=10.0, fontweight="bold", color="#0f172a", pad=8)
        ax.legend(fontsize=7.6, loc="best")

        # Panel (c): Residuals
        ax = axes[2]
        z0 = np.clip(resid_0 / s_ast, -6.5, 6.5)
        z1 = np.clip(resid_k / s_ast, -6.5, 6.5)
        bins = np.linspace(-5.5, 5.5, 23)
        ax.hist(
            z0, bins=bins, histtype="stepfilled", alpha=0.20, color="#e11d48",
            edgecolor="#be123c", linewidth=0.85, zorder=2, label=f"Single-star null ($\\sigma = {np.std(resid_0 / s_ast):.2f}$)",
        )
        ax.hist(
            z1, bins=bins, alpha=0.72, color="#0d9488", edgecolor="white",
            linewidth=0.65, zorder=3, label=f"Joint 3D fit ($\\sigma = {np.std(resid_k / s_ast):.2f}$)",
        )
        xg = np.linspace(-5.0, 5.0, 220)
        yg = len(z1) * (bins[1] - bins[0]) * (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * xg * xg)
        ax.plot(xg, yg, color="#0f172a", lw=1.55, ls="--", zorder=4, label=r"Unit Gaussian $\mathcal{N}(0, 1)$")
        ax.set_xlim(-5.5, 5.5)
        ax.set_xlabel(r"Normalized residual ($\sigma$)")
        ax.set_ylabel("Number of transits")
        ax.set_title("(c) Astrometric Residual Distribution", loc="left", fontsize=10.0, fontweight="bold", color="#0f172a", pad=8)
        ax.legend(fontsize=7.8, loc="upper right")

        # Clean publication header with +/- 1-sigma joint posteriors!
        use_mjup = m2_dyn_mjup_sum["median"] < 120.0
        if use_mjup:
            m2_txt = rf"$M_{{2,\mathrm{{dyn}}}} = {m2_dyn_mjup_sum['median']:.1f}^{{+{m2_dyn_mjup_sum['err_plus']:.1f}}}_{{-{m2_dyn_mjup_sum['err_minus']:.1f}}}\,M_{{\mathrm{{Jup}}}}$"
        else:
            m2_txt = rf"$M_{{2,\mathrm{{dyn}}}} = {m2_dyn_msun_sum['median']:.2f}^{{+{m2_dyn_msun_sum['err_plus']:.2f}}}_{{-{m2_dyn_msun_sum['err_minus']:.2f}}}\,M_\odot$"
        sub_txt = (
            f"{pretty_class_label}  ·  "
            rf"$P = {p_sum['median']:.2f} \pm {0.5*(p_sum['err_plus']+p_sum['err_minus']):.2f}$ d  ·  "
            rf"$i = {inc_sum['median']:.1f}^\circ \pm {0.5*(inc_sum['err_plus']+inc_sum['err_minus']):.1f}^\circ$  ·  "
            f"{m2_txt}  ·  "
            rf"$a_0/a_1 = {dil_sum['median']:.2f}$"
        )
        fig.text(0.052, 0.955, f"Gaia DR4 {source_id}", fontsize=12.0, fontweight="bold", color="#0f172a", ha="left", va="top")
        fig.text(0.052, 0.892, sub_txt, fontsize=9.1, color="#475569", ha="left", va="top")

        fig.subplots_adjust(left=0.055, right=0.985, bottom=0.145, top=0.77, wspace=0.27)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, facecolor="white")
        plt.close(fig)
    return corr_r
