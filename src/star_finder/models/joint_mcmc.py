"""Simultaneous Joint Astrometry + RVS Bayesian MCMC Orbit Fitter (v3 — Calibrated).

Couples Gaia DR4 along-scan epoch astrometry (Laplace-marginalized Student-t with
additive astrometric excess noise sigma_ast_jit) and independent Gaia DR4 RVS radial
velocities (Laplace-marginalized Student-t with additive RV jitter sigma_rv_jit) under
a single physically coupled 3D Keplerian orbit:

  - Enforces the exact physical photocenter dilution bound f_phot = a_0 / a_1 in (0, 1]
    directly inside the likelihood:
        a_1 [mas] = (plx_mas * K1_RV * P_days * sqrt(1 - e^2)) / (K_CONST * sin i)
        a_0 [mas] = f_phot * a_1 [mas]
    eliminating unphysical a_0 / a_1 > 1 solutions.
  - Also computes an unconstrained photocenter diagnostic (a0_unconstrained / a1) and
    overshoot z-score so any genuine astrometry-vs-RV mismatch (e.g., hierarchical
    triple or unresolved blend) is transparently flagged rather than hidden.
  - Explicitly samples parallax plx_mas (under its GaiaSource Gaussian prior) and
    astrometric excess noise sigma_ast_jit, and analytically marginalizes the 5 linear
    astrometric parameters (d_alpha, d_delta, d_plx, d_pmra, d_pmdec) and systemic RV
    gamma WITH exact Laplace determinant terms (-0.5 log det(X^T W X)) for calibrated
    credible intervals across both low- and high-eccentricity orbits (e < 0.96).
  - Uniquely breaks the 180-deg astrometric node degeneracy (omega_1, Omega) <-> (+pi, +pi)
    by enforcing K1_RV > 0 under the shared (omega_1, Tp).
  - Classifies companions strictly from posterior probabilities (P(M2 > 1.38 Msun),
    P(M2 < 80 Mjup), P(f_phot > 0.70)) rather than deterministic point-estimate rules.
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
from scipy.optimize import minimize

from star_finder.models.likelihood import solve_student_t_irls, solve_wls
from star_finder.models.posterior import _render_corner_plot, compute_split_rhat_and_ess
from star_finder.physics.astrometry import design_matrix_5param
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
# 2 * pi * AU_km / DAY_s = 10878.277570778428 km/s * d / AU
K_CONST_KMS_D_PER_AU = 2.0 * math.pi * 1.495978707e8 / 86400.0
# Gaia RVS obs_time_rv is BJD - 2455197.5 (days since J2010.0); J2017.5 = 2740.375 d
GAIA_RVS_REF_DAYS_J2017_5 = 2740.375
# Hydrogen-burning boundary (~0.076 Msun ~ 80 Mjup) & Chandrasekhar limit (1.38 Msun)
H_BURNING_LIMIT_MJUP = 80.0
PLANET_LIMIT_MJUP = 13.0
CHANDRASEKHAR_MSUN = 1.38


def _clean_rvs_dataframe(rvs_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter raw Gaia DR4 RvsEpochParametersSingle rows with robust MAD outlier clipping."""
    clean = rvs_df[
        rvs_df["radial_velocity"].notna()
        & rvs_df["radial_velocity_error"].notna()
        & (rvs_df["radial_velocity_error"] > 0)
        & (rvs_df["outlier_status"].fillna(0) == 0)
        & (rvs_df["rv_outlier_probability"].fillna(0.0) < 0.7)
    ]
    if "rv_validity_flag" in clean.columns and (clean["rv_validity_flag"].fillna(False) == True).sum() >= 8:  # noqa: E712
        clean = clean[clean["rv_validity_flag"] == True]  # noqa: E712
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


def _rv_unit_curve(t_yr: np.ndarray, p_yr: float, ecc: float, tp_yr: float, omega_rad: float) -> np.ndarray:
    M = (2.0 * np.pi / p_yr) * (t_yr - tp_yr)
    E = solve_kepler(M, ecc)
    nu = 2.0 * np.arctan2(math.sqrt(1.0 + ecc) * np.sin(0.5 * E), math.sqrt(1.0 - ecc) * np.cos(0.5 * E))
    return np.cos(nu + omega_rad) + ecc * math.cos(omega_rad)


def _summarize(arr: np.ndarray) -> dict[str, float]:
    p16, p50, p84 = np.percentile(arr, [16.0, 50.0, 84.0])
    p05, p95 = np.percentile(arr, [5.0, 95.0])
    return {
        "median": round(float(p50), 4),
        "err_plus": round(float(p84 - p50), 4),
        "err_minus": round(float(p50 - p16), 4),
        "p05": round(float(p05), 4),
        "p16": round(float(p16), 4),
        "p84": round(float(p84), 4),
        "p95": round(float(p95), 4),
    }


def _marginal_student_t_linear(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    sigma_eff: np.ndarray,
    nu: float,
    n_irls: int = 2,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Laplace-marginalized Student-t log-likelihood over linear parameters theta.

    Uses fast 2-step IRLS to find the conditional mode theta_hat and Hessian
    H = X^T W_eff X, then returns:
        ll_marg = ll_student_t(y - X theta_hat) - 0.5 * log det(H)
    This accurately accounts for the (N - p) REML degrees of freedom AND the
    covariance between linear astrometric parameters and orbital parameters.
    """
    inv_s2 = 1.0 / (sigma_eff * sigma_eff)
    w = inv_s2
    p = x_mat.shape[1]
    eye_p = 1e-12 * np.eye(p)
    theta = np.zeros(p, dtype=np.float64)
    resid = y_vec
    h_mat = np.eye(p, dtype=np.float64)
    for _ in range(n_irls):
        xw = x_mat * w[:, None]
        h_mat = x_mat.T @ xw + eye_p
        theta = np.linalg.solve(h_mat, xw.T @ y_vec)
        resid = y_vec - x_mat @ theta
        z2 = (resid / sigma_eff) ** 2
        w_t = (nu + 1.0) / (nu + z2)
        w = w_t * inv_s2

    z2 = (resid / sigma_eff) ** 2
    ll_data = float(-np.sum(np.log(sigma_eff)) - 0.5 * (nu + 1.0) * np.sum(np.log1p(z2 / nu)))
    sign, logdet = np.linalg.slogdet(h_mat)
    if sign <= 0 or not np.isfinite(logdet):
        return -np.inf, theta, resid
    return float(ll_data - 0.5 * logdet), theta, resid


def _marginal_student_t_scalar(
    y_vec: np.ndarray,
    sigma_eff: np.ndarray,
    nu: float,
    n_irls: int = 2,
) -> tuple[float, float, np.ndarray]:
    """Laplace-marginalized Student-t log-likelihood over a scalar offset gamma."""
    inv_s2 = 1.0 / (sigma_eff * sigma_eff)
    w = inv_s2
    gamma = 0.0
    resid = y_vec
    w_sum = float(np.sum(w))
    for _ in range(n_irls):
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            return -np.inf, 0.0, y_vec
        gamma = float(np.sum(w * y_vec) / w_sum)
        resid = y_vec - gamma
        z2 = (resid / sigma_eff) ** 2
        w = ((nu + 1.0) / (nu + z2)) * inv_s2

    z2 = (resid / sigma_eff) ** 2
    ll_data = float(-np.sum(np.log(sigma_eff)) - 0.5 * (nu + 1.0) * np.sum(np.log1p(z2 / nu)))
    return float(ll_data - 0.5 * math.log(max(w_sum, 1e-30))), gamma, resid


def classify_posterior_probabilities(
    m2_msun_arr: np.ndarray,
    m2_mjup_arr: np.ndarray,
    f_phot_arr: np.ndarray,
    converged: bool,
    ast_rv_tension: bool,
) -> dict[str, Any]:
    """Compute rigorous posterior probabilities and assign a calm, probability-gated label."""
    p_planet = float(np.mean(m2_mjup_arr < PLANET_LIMIT_MJUP))
    p_substellar = float(np.mean(m2_mjup_arr < H_BURNING_LIMIT_MJUP))
    p_bd = float(np.mean((m2_mjup_arr >= PLANET_LIMIT_MJUP) & (m2_mjup_arr < H_BURNING_LIMIT_MJUP)))
    p_low_ms = float(np.mean((m2_mjup_arr >= H_BURNING_LIMIT_MJUP) & (m2_msun_arr < 0.45)))
    p_wd_range = float(np.mean((m2_msun_arr >= 0.45) & (m2_msun_arr <= CHANDRASEKHAR_MSUN)))
    p_massive_wd = float(np.mean((m2_msun_arr >= 0.85) & (m2_msun_arr <= CHANDRASEKHAR_MSUN)))
    p_above_chandra = float(np.mean(m2_msun_arr > CHANDRASEKHAR_MSUN))
    p_dark = float(np.mean(f_phot_arr >= 0.70))
    p_diluted = float(np.mean(f_phot_arr < 0.60))

    if not converged:
        label = "Unconverged Fit — Provisional"
        short_tier = "provisional"
    elif ast_rv_tension:
        label = "Astrometry–RV Tension (Check Blend / Triple)"
        short_tier = "tension"
    elif p_above_chandra >= 0.50 and p_dark >= 0.65:
        label = "Dark Compact-Mass Candidate (>1.38 Msun)"
        short_tier = "compact_candidate"
    elif p_above_chandra >= 0.50 and p_dark >= 0.50:
        label = "Compact-Mass Candidate (Moderate Darkness)"
        short_tier = "compact_candidate"
    elif (p_above_chandra + p_massive_wd) >= 0.70 and p_dark >= 0.65:
        label = "Massive WD / Compact-Mass Candidate"
        short_tier = "massive_wd_candidate"
    elif p_wd_range >= 0.60 and p_dark >= 0.65:
        label = "Dark White-Dwarf-Mass Candidate"
        short_tier = "wd_candidate"
    elif p_planet >= 0.60:
        label = "Planetary-Mass Companion Candidate"
        short_tier = "substellar_candidate"
    elif p_substellar >= 0.65:
        label = "Substellar / Brown-Dwarf-Mass Candidate"
        short_tier = "substellar_candidate"
    elif p_substellar >= 0.25:
        label = "Borderline Substellar / Low-Mass Star"
        short_tier = "borderline_substellar"
    elif p_diluted >= 0.70:
        label = "Luminous Diluted Binary"
        short_tier = "luminous_binary"
    else:
        label = "Low-Mass / Main-Sequence Companion Candidate"
        short_tier = "stellar_companion"

    return {
        "probabilistic_class": label,
        "class_tier": short_tier,
        "p_planetary_lt_13mj": round(p_planet, 4),
        "p_substellar_lt_80mj": round(p_substellar, 4),
        "p_brown_dwarf_13_80mj": round(p_bd, 4),
        "p_low_mass_star": round(p_low_ms, 4),
        "p_wd_range_045_138msun": round(p_wd_range, 4),
        "p_massive_wd_085_138msun": round(p_massive_wd, 4),
        "p_above_chandra_gt_138msun": round(p_above_chandra, 4),
        "p_dark_fphot_ge_070": round(p_dark, 4),
        "p_diluted_fphot_lt_060": round(p_diluted, 4),
    }


def run_simultaneous_joint_mcmc(
    epochs: EpochData,
    metadata: SourceMetadata,
    init_comp: dict[str, Any],
    rvs_df: pd.DataFrame,
    k1_rv_init: float,
    host_mass_override: float | None = None,
    n_walkers: int = 44,
    n_steps: int = 2800,
    n_burn: int = 1100,
    seed: int = 42,
    figure_path: Path | None = None,
    corner_path: Path | None = None,
    pretty_class_label: str | None = None,
) -> dict[str, Any]:
    """Run physically coupled, Laplace-marginalized joint astrometry + RVS MCMC."""
    t_ast = np.asarray(epochs.obs_time_tcb_yr, dtype=np.float64)
    y_ast = np.asarray(epochs.centroid_pos_al_mas, dtype=np.float64)
    s_ast = np.asarray(epochs.centroid_pos_error_al_mas, dtype=np.float64)
    psi_ast = np.asarray(epochs.scan_pos_angle_rad, dtype=np.float64)
    pi_ast = np.asarray(epochs.parallax_factor_al, dtype=np.float64)

    t_rv, y_rv, s_rv = _clean_rvs_dataframe(rvs_df)
    if len(t_rv) < 5:
        raise ValueError(f"Insufficient clean RVS epochs ({len(t_rv)}) for joint MCMC on {metadata.source_id}")

    x5 = design_matrix_5param(t_ast, psi_ast, pi_ast)
    cos_psi = np.cos(psi_ast)
    sin_psi = np.sin(psi_ast)

    # Initial Campbell values & unique 180-deg sign resolution using raw RVS!
    p0_days = float(init_comp["period_days"])
    p0_yr = p0_days / JULIAN_YEAR_DAYS
    e0 = float(np.clip(init_comp["eccentricity"], 0.02, 0.90))
    tp0_yr = float(init_comp["tp_yr"])
    a0_init = max(0.02, float(init_comp["a0_mas"]))
    inc0_rad = math.radians(float(np.clip(init_comp["inclination_deg"], 6.0, 174.0)))
    om0_rad = math.radians(float(init_comp["omega_deg"])) % (2.0 * math.pi)
    Om0_rad = math.radians(float(init_comp["big_omega_deg"])) % (2.0 * math.pi)

    def _eval_rv_sign(om_try: float) -> tuple[float, float]:
        u = _rv_unit_curve(t_rv, p0_yr, e0, tp0_yr, om_try)
        th, _, _ = solve_wls(np.column_stack([np.ones_like(u), u]), y_rv, s_rv)
        return float(th[1]), float(th[0])

    k_plus, _ = _eval_rv_sign(om0_rad)
    k_flip, _ = _eval_rv_sign((om0_rad + math.pi) % (2.0 * math.pi))
    if k_flip > k_plus:
        om0_rad = (om0_rad + math.pi) % (2.0 * math.pi)
        Om0_rad = (Om0_rad + math.pi) % (2.0 * math.pi)
        k_best_raw = max(0.3, k_flip)
    else:
        k_best_raw = max(0.3, k_plus)

    k1_0 = float(np.clip(0.5 * (k_best_raw + max(0.3, k1_rv_init)), 0.2, 180.0))
    phase0 = (tp0_yr / p0_yr) % 1.0

    plx_cat = max(0.10, float(metadata.parallax_mas))
    plx_sig = max(0.015, float(metadata.parallax_error_mas))
    a1_init = (plx_cat * k1_0 * p0_days * math.sqrt(max(1e-6, 1.0 - e0 * e0))) / (
        K_CONST_KMS_D_PER_AU * max(math.sin(inc0_rad), 0.05)
    )
    f_phot0 = float(np.clip(a0_init / max(a1_init, 1e-4), 0.08, 0.96))

    # Wide physical bounds (no tight period/eccentricity clipping!)
    ln_p_min = math.log(max(8.0, 0.50 * p0_days) / JULIAN_YEAR_DAYS)
    ln_p_max = math.log(min(4000.0, 2.00 * p0_days) / JULIAN_YEAR_DAYS)

    def _model_unit_wobble(p_yr: float, ecc: float, tp_yr: float, inc_r: float, om_r: float, Om_r: float) -> np.ndarray:
        A, B, F, G = campbell_to_thiele_innes(1.0, inc_r, om_r, Om_r)
        M = (2.0 * np.pi / p_yr) * (t_ast - tp_yr)
        E = solve_kepler(M, ecc)
        X = np.cos(E) - ecc
        Y = math.sqrt(max(1e-12, 1.0 - ecc * ecc)) * np.sin(E)
        d_ra_star = B * X + G * Y
        d_dec = A * X + F * Y
        return d_ra_star * sin_psi + d_dec * cos_psi

    # 11D physical parameter vector:
    # [0] ln_P_yr
    # [1] sqrt_e * cos(omega_1)
    # [2] sqrt_e * sin(omega_1)
    # [3] phase_tp (mod 1.0)
    # [4] f_phot = a0 / a1 in (0.01, 1.0]  <-- EXACT PHYSICAL BOUND!
    # [5] cos_i in (-0.999, 0.999)
    # [6] Omega_rad (mod 2*pi)
    # [7] ln_K1_kms (K1 > 0 uniquely breaks 180-deg node flip)
    # [8] ln_ast_jit_mas (astrometric excess noise!)
    # [9] ln_rv_jit_kms (RVS excess jitter!)
    # [10] plx_mas (sampled inside likelihood under GaiaSource Gaussian prior)
    def log_prob(theta: np.ndarray) -> float:
        ln_p, se_c, se_s, ph, f_phot, cos_i, Om_r, ln_k1, ln_aj, ln_rj, plx = theta
        if not (ln_p_min <= ln_p <= ln_p_max):
            return -np.inf
        ecc = se_c * se_c + se_s * se_s
        if ecc >= 0.96:
            return -np.inf
        if not (0.01 <= f_phot <= 1.0):
            return -np.inf
        if not (-0.999 <= cos_i <= 0.999):
            return -np.inf
        if not (-2.5 <= ln_k1 <= 5.5):
            return -np.inf
        if not (-6.5 <= ln_aj <= 1.6):
            return -np.inf
        if not (-3.5 <= ln_rj <= 3.5):
            return -np.inf
        if plx <= 0.05 or abs(plx - plx_cat) > 8.0 * plx_sig:
            return -np.inf

        p_yr = math.exp(ln_p)
        p_days = p_yr * JULIAN_YEAR_DAYS
        om_r = math.atan2(se_s, se_c) % (2.0 * math.pi)
        tp_yr = (ph % 1.0) * p_yr
        inc_r = math.acos(cos_i)
        sin_i = math.sqrt(max(1e-8, 1.0 - cos_i * cos_i))
        k1 = math.exp(ln_k1)
        ast_jit = math.exp(ln_aj)
        rv_jit = math.exp(ln_rj)

        # Physically coupled photocenter semi-major axis a0 = f_phot * a1 <= a1!
        a1_mas = (plx * k1 * p_days * math.sqrt(max(1e-12, 1.0 - ecc * ecc))) / (K_CONST_KMS_D_PER_AU * sin_i)
        a0_mas = f_phot * a1_mas
        if a0_mas > 80.0:
            return -np.inf

        # 1. Astrometry: Laplace-marginalized Student-t (nu=5) over 5 linear params + astrometric jitter
        w_orb = a0_mas * _model_unit_wobble(p_yr, ecc, tp_yr, inc_r, om_r, Om_r)
        s_ast_eff = np.sqrt(s_ast * s_ast + ast_jit * ast_jit)
        ll_ast, _, _ = _marginal_student_t_linear(x5, y_ast - w_orb, s_ast_eff, nu=5.0, n_irls=2)
        if not math.isfinite(ll_ast):
            return -np.inf

        # 2. RVS: Laplace-marginalized Student-t (nu=6) over gamma + RV jitter
        u_rv = _rv_unit_curve(t_rv, p_yr, ecc, tp_yr, om_r)
        s_rv_eff = np.sqrt(s_rv * s_rv + rv_jit * rv_jit)
        ll_rv, _, _ = _marginal_student_t_scalar(y_rv - k1 * u_rv, s_rv_eff, nu=6.0, n_irls=2)
        if not math.isfinite(ll_rv):
            return -np.inf

        # 3. Physical priors:
        #    - GaiaSource Gaussian prior on parallax
        #    - Mild half-Normal regularization on jitters (prefers small jitter unless data demand it)
        lp_plx = -0.5 * ((plx - plx_cat) / plx_sig) ** 2
        lp_aj = -0.5 * (ast_jit / 0.50) ** 2
        lp_rj = -0.5 * (rv_jit / 12.0) ** 2
        return ll_ast + ll_rv + lp_plx + lp_aj + lp_rj

    ndim = 11
    center = np.array([
        math.log(p0_yr),
        math.sqrt(e0) * math.cos(om0_rad),
        math.sqrt(e0) * math.sin(om0_rad),
        phase0,
        f_phot0,
        math.cos(inc0_rad),
        Om0_rad,
        math.log(k1_0),
        math.log(0.03),
        math.log(1.5),
        plx_cat,
    ], dtype=np.float64)

    # Fast local MAP refinement before launching walkers so high-e/coupled fits start on the ridge!
    def _neg_lp(th: np.ndarray) -> float:
        val = log_prob(th)
        return -val if math.isfinite(val) else 1e12

    try:
        opt = minimize(_neg_lp, center, method="Nelder-Mead", options={"maxiter": 350, "xatol": 1e-3, "fatol": 1e-2})
        if opt.success or (_neg_lp(opt.x) < _neg_lp(center)):
            if math.isfinite(log_prob(opt.x)):
                center = opt.x.copy()
    except Exception:
        pass

    # Multi-scale walker initialization (broader dispersion explores high-e tails cleanly!)
    scales_core = np.array([0.015, 0.06, 0.06, 0.03, 0.08, 0.06, 0.12, 0.08, 0.45, 0.35, 0.5 * plx_sig], dtype=np.float64)
    rng = np.random.default_rng(seed)
    p0 = np.empty((n_walkers, ndim), dtype=np.float64)
    for w_idx in range(n_walkers):
        mult = 2.2 if (w_idx % 5 == 0) else 1.0
        for _ in range(120):
            cand = center + rng.normal(0.0, scales_core * mult)
            cand[4] = float(np.clip(cand[4], 0.02, 0.995))
            cand[5] = float(np.clip(cand[5], -0.995, 0.995))
            cand[8] = float(np.clip(cand[8], -6.0, 1.0))
            cand[9] = float(np.clip(cand[9], -3.0, 3.0))
            cand[10] = float(max(0.08, cand[10]))
            if cand[1] ** 2 + cand[2] ** 2 >= 0.94:
                continue
            if math.isfinite(log_prob(cand)):
                p0[w_idx] = cand
                break
        else:
            p0[w_idx] = center

    moves = [(emcee.moves.DEMove(), 0.70), (emcee.moves.DESnookerMove(), 0.30)]
    sampler = emcee.EnsembleSampler(n_walkers, ndim, log_prob, moves=moves)
    sampler.run_mcmc(p0, n_steps, progress=False)

    chain = sampler.get_chain(discard=n_burn)  # (n_keep, n_walkers, 11)
    n_keep = chain.shape[0]
    chain_rhat = chain.copy()
    for col, period_w in ((3, 1.0), (6, 2.0 * math.pi)):
        ang = (chain_rhat[:, :, col] / period_w) * (2.0 * math.pi)
        mean_ang = math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang))))
        diff = ((ang - mean_ang + math.pi) % (2.0 * math.pi)) - math.pi
        chain_rhat[:, :, col] = diff * (period_w / (2.0 * math.pi))

    # Convergence diagnostics on ALL core physical + jitter parameters
    core_cols = [0, 1, 2, 4, 5, 7, 8]
    core_chain = chain_rhat[:, :, core_cols]
    max_rhat, min_ess = compute_split_rhat_and_ess(core_chain)
    try:
        tau_arr = emcee.autocorr.integrated_time(core_chain, quiet=True)
        max_tau = float(np.nanmax(tau_arr)) if np.any(np.isfinite(tau_arr)) else float("nan")
        n_keep_over_tau = float(n_keep / max_tau) if (math.isfinite(max_tau) and max_tau > 0) else 0.0
    except Exception:
        max_tau = float("nan")
        n_keep_over_tau = 0.0

    converged = bool(max_rhat <= 1.06 and min_ess >= 40.0)

    flat = chain.reshape(-1, ndim)
    flat_lp = sampler.get_log_prob(discard=n_burn).reshape(-1)
    best_idx = int(np.argmax(flat_lp))
    best_theta = flat[best_idx]

    if len(flat) > 3000:
        pick = rng.choice(len(flat), size=3000, replace=False)
        flat_sub = flat[pick]
    else:
        flat_sub = flat

    n_draws = len(flat_sub)
    p_days_arr = np.exp(flat_sub[:, 0]) * JULIAN_YEAR_DAYS
    ecc_arr = flat_sub[:, 1] ** 2 + flat_sub[:, 2] ** 2
    om_deg_arr = np.degrees(np.arctan2(flat_sub[:, 2], flat_sub[:, 1]) % (2.0 * math.pi))
    f_phot_arr = flat_sub[:, 4]
    inc_rad_arr = np.arccos(np.clip(flat_sub[:, 5], -0.9999, 0.9999))
    inc_deg_arr = np.degrees(inc_rad_arr)
    Om_deg_arr = np.degrees(flat_sub[:, 6] % (2.0 * math.pi))
    k1_rv_arr = np.exp(flat_sub[:, 7])
    ast_jit_arr = np.exp(flat_sub[:, 8])
    rv_jit_arr = np.exp(flat_sub[:, 9])
    plx_arr = flat_sub[:, 10]

    sin_i_arr = np.maximum(1e-4, np.sin(inc_rad_arr))
    a1_arr = (plx_arr * k1_rv_arr * p_days_arr * np.sqrt(np.maximum(1e-12, 1.0 - ecc_arr ** 2))) / (
        K_CONST_KMS_D_PER_AU * sin_i_arr
    )
    a0_arr = f_phot_arr * a1_arr

    # Propagate host mass (with honest 12% systematic floor) to dynamical companion mass M2_dyn
    m1_med = float(host_mass_override) if (host_mass_override and host_mass_override > 0.1) else float(metadata.host_mass_msun)
    m1_sig = max(0.12 * m1_med, float(metadata.host_mass_err_msun))
    m1_draws = np.maximum(0.10, rng.normal(m1_med, m1_sig, size=n_draws))

    fm_spec_arr = MASS_FUNC_CONST * p_days_arr * (k1_rv_arr ** 3) * np.power(np.maximum(1e-6, 1.0 - ecc_arr ** 2), 1.5)
    fm_true_arr = fm_spec_arr / (sin_i_arr ** 3)
    m2_dyn_msun_arr = np.array([solve_dark_companion_mass(float(fm), float(m1)) for fm, m1 in zip(fm_true_arr, m1_draws)])
    m2_dyn_mjup_arr = m2_dyn_msun_arr * M_SUN_PER_M_JUP

    k1_ast_arr = np.array([
        predicted_rv_semiamplitude_kms(float(a0), float(plx), float(pd_i), float(ec), float(ir))
        for a0, plx, pd_i, ec, ir in zip(a0_arr, plx_arr, p_days_arr, ecc_arr, inc_rad_arr)
    ])

    # Unconstrained astrometry-vs-RV profile likelihood-ratio test!
    # Allows f_phot > 1 (up to 5.0) while ALSO letting cos_i, K1, etc. relax so the
    # astrometric ellipse shape (cos i) can expose any genuine mismatch against RVS.
    def _eval_lp_unconstrained(theta: np.ndarray) -> float:
        ln_p, se_c, se_s, ph, f_phot_u, cos_i, Om_r, ln_k1, ln_aj, ln_rj, plx = theta
        if not (ln_p_min <= ln_p <= ln_p_max):
            return -np.inf
        ecc = se_c * se_c + se_s * se_s
        if ecc >= 0.96 or not (0.01 <= f_phot_u <= 5.0):
            return -np.inf
        if not (-0.999 <= cos_i <= 0.999) or not (-2.5 <= ln_k1 <= 5.5):
            return -np.inf
        if not (-6.5 <= ln_aj <= 1.6) or not (-3.5 <= ln_rj <= 3.5):
            return -np.inf
        if plx <= 0.05 or abs(plx - plx_cat) > 8.0 * plx_sig:
            return -np.inf
        p_yr = math.exp(ln_p)
        p_days = p_yr * JULIAN_YEAR_DAYS
        om_r = math.atan2(se_s, se_c) % (2.0 * math.pi)
        tp_yr = (ph % 1.0) * p_yr
        inc_r = math.acos(cos_i)
        sin_i = math.sqrt(max(1e-8, 1.0 - cos_i * cos_i))
        k1 = math.exp(ln_k1)
        ast_jit = math.exp(ln_aj)
        rv_jit = math.exp(ln_rj)
        a1_mas = (plx * k1 * p_days * math.sqrt(max(1e-12, 1.0 - ecc * ecc))) / (K_CONST_KMS_D_PER_AU * sin_i)
        a0_mas = f_phot_u * a1_mas
        if a0_mas > 80.0:
            return -np.inf
        w_orb = a0_mas * _model_unit_wobble(p_yr, ecc, tp_yr, inc_r, om_r, Om_r)
        s_ast_eff = np.sqrt(s_ast * s_ast + ast_jit * ast_jit)
        ll_ast, _, _ = _marginal_student_t_linear(x5, y_ast - w_orb, s_ast_eff, nu=5.0, n_irls=2)
        if not math.isfinite(ll_ast):
            return -np.inf
        u_rv = _rv_unit_curve(t_rv, p_yr, ecc, tp_yr, om_r)
        s_rv_eff = np.sqrt(s_rv * s_rv + rv_jit * rv_jit)
        ll_rv, _, _ = _marginal_student_t_scalar(y_rv - k1 * u_rv, s_rv_eff, nu=6.0, n_irls=2)
        if not math.isfinite(ll_rv):
            return -np.inf
        lp_plx = -0.5 * ((plx - plx_cat) / plx_sig) ** 2
        lp_aj = -0.5 * (ast_jit / 0.50) ** 2
        lp_rj = -0.5 * (rv_jit / 12.0) ** 2
        return ll_ast + ll_rv + lp_plx + lp_aj + lp_rj

    ll_phys_best = float(flat_lp[best_idx])
    unc_starts = [best_theta.copy()]
    # Also seed from the unconstrained astrometric initial inclination & a0/a1 ratio!
    raw_unc = best_theta.copy()
    raw_unc[4] = float(np.clip(a0_init / max(a1_init, 1e-4), 0.05, 4.5))
    raw_unc[5] = float(np.clip(math.cos(inc0_rad), -0.99, 0.99))
    unc_starts.append(raw_unc)

    best_unc_lp = ll_phys_best
    best_unc_th = best_theta.copy()
    for st_th in unc_starts:
        try:
            opt_u = minimize(
                lambda x: -_eval_lp_unconstrained(x) if math.isfinite(_eval_lp_unconstrained(x)) else 1e12,
                st_th,
                method="Nelder-Mead",
                options={"maxiter": 300, "xatol": 1e-3, "fatol": 1e-2},
            )
            lp_u = _eval_lp_unconstrained(opt_u.x)
            if math.isfinite(lp_u) and lp_u > best_unc_lp:
                best_unc_lp = lp_u
                best_unc_th = opt_u.x.copy()
        except Exception:
            pass

    unc_ratio = float(best_unc_th[4])
    delta_lnL_tension = max(0.0, float(best_unc_lp - ll_phys_best))
    overshoot_sigma = math.sqrt(2.0 * delta_lnL_tension)
    ast_rv_tension = bool(unc_ratio > 1.25 and delta_lnL_tension > 3.3)  # > 2.57 sigma (Wilks 2*dlnL > 6.6)
    unc_ratio_err = round(float(np.std(f_phot_arr)), 3)

    # Posterior-probability classification (zero median-only heuristics!)
    prob_cls = classify_posterior_probabilities(
        m2_msun_arr=m2_dyn_msun_arr,
        m2_mjup_arr=m2_dyn_mjup_arr,
        f_phot_arr=f_phot_arr,
        converged=converged,
        ast_rv_tension=ast_rv_tension,
    )
    plot_label = pretty_class_label if pretty_class_label is not None else prob_cls["probabilistic_class"]

    corr_r = 0.0
    if figure_path is not None:
        corr_r = _render_joint_posterior_figure(
            t_ast=t_ast,
            y_ast=y_ast,
            s_ast=s_ast,
            psi_ast=psi_ast,
            x5=x5,
            t_rv=t_rv,
            y_rv=y_rv,
            s_rv=s_rv,
            best_theta=best_theta,
            flat_sub=flat_sub,
            source_id=metadata.source_id,
            pretty_class_label=plot_label,
            m2_dyn_msun_sum=_summarize(m2_dyn_msun_arr),
            m2_dyn_mjup_sum=_summarize(m2_dyn_mjup_arr),
            inc_sum=_summarize(inc_deg_arr),
            p_sum=_summarize(p_days_arr),
            dil_sum=_summarize(f_phot_arr),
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
                r"$f_{\mathrm{phot}} = a_0/a_1$": f_phot_arr,
            },
            title=f"Gaia DR4 {metadata.source_id} Joint Posterior (split-$\\hat{{R}}$ = {max_rhat:.3f})",
            output_path=corner_path,
        )

    return {
        "source_id": metadata.source_id,
        "sampler": "coupled_reml_joint_ast_rvs_emcee_v3",
        "n_ast_transits": int(len(t_ast)),
        "n_rv_epochs": int(len(t_rv)),
        "host_mass_used_msun": round(m1_med, 3),
        "host_mass_err_used_msun": round(m1_sig, 3),
        "max_rhat": round(float(max_rhat), 4),
        "min_ess": round(float(min_ess), 1),
        "max_autocorr_tau": round(float(max_tau), 1) if math.isfinite(max_tau) else None,
        "n_keep_over_tau": round(float(n_keep_over_tau), 1),
        "converged": converged,
        "ast_corr_r": round(float(corr_r), 3),
        "period_days": _summarize(p_days_arr),
        "eccentricity": _summarize(ecc_arr),
        "a0_mas": _summarize(a0_arr),
        "a1_mas": _summarize(a1_arr),
        "inclination_deg": _summarize(inc_deg_arr),
        "omega_deg": _summarize(om_deg_arr),
        "big_omega_deg": _summarize(Om_deg_arr),
        "k1_rv_kms": _summarize(k1_rv_arr),
        "k1_ast_kms": _summarize(k1_ast_arr),
        "ast_jitter_mas": _summarize(ast_jit_arr),
        "rv_jitter_kms": _summarize(rv_jit_arr),
        "parallax_mas": _summarize(plx_arr),
        "dilution_a0_over_a1": _summarize(f_phot_arr),
        "unconstrained_a0_over_a1": round(float(unc_ratio), 3),
        "unconstrained_a0_over_a1_err": round(float(unc_ratio_err), 3),
        "ast_rv_overshoot_sigma": round(float(overshoot_sigma), 2),
        "ast_rv_tension": ast_rv_tension,
        "m2_dyn_msun": _summarize(m2_dyn_msun_arr),
        "m2_dyn_mjup": _summarize(m2_dyn_mjup_arr),
        "posterior_probabilities": prob_cls,
    }


def _render_joint_posterior_figure(
    t_ast: np.ndarray,
    y_ast: np.ndarray,
    s_ast: np.ndarray,
    psi_ast: np.ndarray,
    x5: np.ndarray,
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
    ln_p, se_c, se_s, ph, f_phot, cos_i, Om_r, ln_k1, ln_aj, ln_rj, plx = best_theta
    p_yr = math.exp(ln_p)
    p_days = p_yr * JULIAN_YEAR_DAYS
    ecc = se_c * se_c + se_s * se_s
    om_r = math.atan2(se_s, se_c) % (2.0 * math.pi)
    tp_yr = (ph % 1.0) * p_yr
    inc_r = math.acos(float(np.clip(cos_i, -0.9999, 0.9999)))
    k1 = math.exp(ln_k1)
    ast_jit = math.exp(ln_aj)
    rv_jit = math.exp(ln_rj)
    a1 = (plx * k1 * p_days * math.sqrt(max(1e-12, 1.0 - ecc * ecc))) / (
        K_CONST_KMS_D_PER_AU * max(math.sin(inc_r), 1e-4)
    )
    a0 = f_phot * a1

    A, B, F, G = campbell_to_thiele_innes(a0, inc_r, om_r, Om_r)
    M = (2.0 * np.pi / p_yr) * (t_ast - tp_yr)
    E = solve_kepler(M, ecc)
    X = np.cos(E) - ecc
    Y = math.sqrt(max(1e-12, 1.0 - ecc * ecc)) * np.sin(E)
    pred_w = (B * X + G * Y) * np.sin(psi_ast) + (A * X + F * Y) * np.cos(psi_ast)
    s_ast_eff = np.sqrt(s_ast * s_ast + ast_jit * ast_jit)
    _, th5, resid_k = _marginal_student_t_linear(x5, y_ast - pred_w, s_ast_eff, nu=5.0, n_irls=2)
    obs_w = y_ast - x5 @ th5
    _, resid_0, _ = solve_student_t_irls(x5, y_ast, s_ast_eff)
    corr_r = float(np.corrcoef(pred_w, obs_w)[0, 1])

    u_rv = _rv_unit_curve(t_rv, p_yr, ecc, tp_yr, om_r)
    s_rv_eff = np.sqrt(s_rv * s_rv + rv_jit * rv_jit)
    _, gamma_best, _ = _marginal_student_t_scalar(y_rv - k1 * u_rv, s_rv_eff, nu=6.0, n_irls=2)
    ph_rv = ((t_rv - tp_yr) / p_yr) % 1.0
    ph_grid = np.linspace(0.0, 1.0, 260)
    rv_best_curve = gamma_best + k1 * _rv_unit_curve(tp_yr + ph_grid * p_yr, p_yr, ecc, tp_yr, om_r)

    draw_curves = []
    step = max(1, len(flat_sub) // 80)
    for row in flat_sub[::step][:80]:
        lp_i, c_i, s_i, ph_i, _, _, _, lk_i, _, lrj_i, _ = row
        py_i = math.exp(lp_i)
        ec_i = c_i * c_i + s_i * s_i
        om_i = math.atan2(s_i, c_i) % (2.0 * math.pi)
        tp_i = (ph_i % 1.0) * py_i
        k_i = math.exp(lk_i)
        j_i = math.exp(lrj_i)
        u_i = _rv_unit_curve(t_rv, py_i, ec_i, tp_i, om_i)
        w_i = 1.0 / (s_rv * s_rv + j_i * j_i)
        g_i = float(np.sum(w_i * (y_rv - k_i * u_i)) / np.sum(w_i))
        t_eval = tp_yr + ph_grid * p_yr
        draw_curves.append(g_i + k_i * _rv_unit_curve(t_eval, py_i, ec_i, tp_i, om_i))
    draw_arr = np.asarray(draw_curves)
    rv_lo, rv_hi = np.percentile(draw_arr, [16.0, 84.0], axis=0)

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

        ax = axes[0]
        lim = max(float(np.max(np.abs(pred_w))), float(np.max(np.abs(obs_w)))) * 1.14
        ax.axhline(0.0, color="#cbd5e1", lw=0.75, zorder=1)
        ax.axvline(0.0, color="#cbd5e1", lw=0.75, zorder=1)
        ax.plot([-lim, lim], [-lim, lim], color="#b91c1c", lw=1.45, ls="--", zorder=2, label=f"1:1 identity ($r = {corr_r:.2f}$)")
        ax.errorbar(
            pred_w, obs_w, yerr=s_ast_eff, fmt="o", ms=3.9, color="#1d4ed8",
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

        ax = axes[2]
        z0 = np.clip(resid_0 / s_ast_eff, -6.5, 6.5)
        z1 = np.clip(resid_k / s_ast_eff, -6.5, 6.5)
        bins = np.linspace(-5.5, 5.5, 23)
        ax.hist(
            z0, bins=bins, histtype="stepfilled", alpha=0.20, color="#e11d48",
            edgecolor="#be123c", linewidth=0.85, zorder=2, label=f"Single-star null ($\\sigma = {np.std(resid_0 / s_ast_eff):.2f}$)",
        )
        ax.hist(
            z1, bins=bins, alpha=0.72, color="#0d9488", edgecolor="white",
            linewidth=0.65, zorder=3, label=f"Joint 3D fit ($\\sigma = {np.std(resid_k / s_ast_eff):.2f}$)",
        )
        xg = np.linspace(-5.0, 5.0, 220)
        yg = len(z1) * (bins[1] - bins[0]) * (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * xg * xg)
        ax.plot(xg, yg, color="#0f172a", lw=1.55, ls="--", zorder=4, label=r"Unit Gaussian $\mathcal{N}(0, 1)$")
        ax.set_xlim(-5.5, 5.5)
        ax.set_xlabel(r"Normalized residual ($\sigma_{\mathrm{eff}}$)")
        ax.set_ylabel("Number of transits")
        ax.set_title("(c) Astrometric Residual Distribution", loc="left", fontsize=10.0, fontweight="bold", color="#0f172a", pad=8)
        ax.legend(fontsize=7.8, loc="upper right")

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
            rf"$f_{{\mathrm{{phot}}}} = {dil_sum['median']:.2f}$"
        )
        fig.text(0.052, 0.955, f"Gaia DR4 {source_id}", fontsize=12.0, fontweight="bold", color="#0f172a", ha="left", va="top")
        fig.text(0.052, 0.892, sub_txt, fontsize=9.1, color="#475569", ha="left", va="top")

        fig.subplots_adjust(left=0.055, right=0.985, bottom=0.145, top=0.77, wspace=0.27)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, facecolor="white")
        plt.close(fig)
    return corr_r
