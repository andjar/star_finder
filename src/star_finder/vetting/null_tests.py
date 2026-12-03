"""Gate 2: Permutation False-Alarm Probability (FAP), 70/30 temporal holdout, and Gaia alias guard."""

from __future__ import annotations

import numpy as np

from star_finder.models.fitter import PeriodogramResult, circular_thiele_innes_periodogram
from star_finder.models.likelihood import (
    DEFAULT_STUDENT_NU,
    log_likelihood_student_t,
    solve_student_t_irls,
    solve_wls,
)
from star_finder.physics.astrometry import design_matrix_5param, design_matrix_keplerian
from star_finder.physics.kepler import JULIAN_YEAR_DAYS
from star_finder.schemas import EpochData, GateResult, ModelComparison

# Known Gaia scanning-law and Earth-orbit alias periods (days)
GAIA_ALIAS_PERIODS_DAYS: tuple[float, ...] = (63.0, 182.625, 365.25)


def evaluate_null_and_holdout_gate(
    epochs: EpochData,
    comparison: ModelComparison,
    pgram: PeriodogramResult,
    best_orbit1: tuple[float, float, float],
    n_permutations: int = 150,
    max_fap: float = 0.015,
    holdout_frac: float = 0.30,
    min_holdout_delta_ll: float = 1.0,
    alias_tol_frac: float = 0.03,
    rng_seed: int = 42,
    nu: float = DEFAULT_STUDENT_NU,
) -> GateResult:
    """Defeat the look-elsewhere effect via scanning-law permutation nulls & temporal holdout."""
    t_yr = np.asarray(epochs.obs_time_tcb_yr, dtype=np.float64)
    y = np.asarray(epochs.centroid_pos_al_mas, dtype=np.float64)
    sigma = np.asarray(epochs.centroid_pos_error_al_mas, dtype=np.float64)
    psi = np.asarray(epochs.scan_pos_angle_rad, dtype=np.float64)
    pi_al = np.asarray(epochs.parallax_factor_al, dtype=np.float64)

    reasons: list[str] = []
    baseline_days = float(np.ptp(t_yr) * JULIAN_YEAR_DAYS)
    best_period_days = best_orbit1[0] * JULIAN_YEAR_DAYS

    # 1. Scanning-law empirical permutation FAP (preserving exact timestamps, scan angles, and error bars)
    x5 = design_matrix_5param(t_yr, psi, pi_al)
    theta5, resid0, _ = solve_wls(x5, y, sigma)
    z0 = resid0 / sigma
    # Cap extreme residuals at 5-sigma for null shuffling so the null isn't artificially inflated
    z0_clipped = np.clip(z0, -5.0, 5.0)
    # Rescale shuffled standardized residuals to unit-ish dispersion (max of MAD or 1.0)
    # Wait: under H0 (no companion), true noise has dispersion ~1.0 in sigma units!
    # Using shuffled unit-scaled noise directly tests against the star's exact Gaia scanning law.
    rng = np.random.default_rng(rng_seed)
    n_grid_null = min(140, len(pgram.periods_days))
    null_peaks = np.empty(n_permutations, dtype=np.float64)
    # Vectorized QR precomputation for blazing-fast permutation nulls!
    inv_s = 1.0 / sigma
    xb_w = x5 * inv_s[:, None]
    Q_b, _ = np.linalg.qr(xb_w, mode="reduced")

    max_p_null = min(baseline_days * 2.2, 4500.0)
    freqs = np.linspace(1.0 / max_p_null, 1.0 / 40.0, n_grid_null)
    sin_p = np.sin(psi)
    cos_p = np.cos(psi)
    two_pi_t = 2.0 * np.pi * t_yr * JULIAN_YEAR_DAYS

    # Precompute projected orthonormal 4-column basis at every trial frequency once!
    proj_bases: list[np.ndarray] = []
    for freq in freqs:
        ph = two_pi_t * freq
        c, s = np.cos(ph), np.sin(ph)
        K_w = np.column_stack([c * cos_p, c * sin_p, s * cos_p, s * sin_p]) * inv_s[:, None]
        K_perp = K_w - Q_b @ (Q_b.T @ K_w)
        # Orthonormalize the 4 columns via SVD/QR for instantaneous projection norm^2
        q_k, _ = np.linalg.qr(K_perp, mode="reduced")
        proj_bases.append(q_k)

    # Generate all null realizations in one matrix (N_obs x N_perm)
    # Normalize shuffled residuals to have std = 1.0 (pure H0 noise under empirical residual distribution)
    z_unit = z0_clipped / max(float(np.std(z0_clipped)), 1.0)
    # Blend with Gaussian draws if z0_clipped is strongly non-null (real planet has huge residuals,
    # whose shape is sinusoidal; shuffling destroys phase coherence while keeping empirical kurtosis!)
    Y_null = np.column_stack([rng.permutation(z_unit) for _ in range(n_permutations)])
    # Project out single-star subspace from all null vectors simultaneously
    R_null = Y_null - Q_b @ (Q_b.T @ Y_null)

    max_dchi2_null = np.zeros(n_permutations, dtype=np.float64)
    for q_k in proj_bases:
        proj = q_k.T @ R_null  # (4 x N_perm)
        dchi2_f = np.sum(proj * proj, axis=0)
        np.maximum(max_dchi2_null, dchi2_f, out=max_dchi2_null)
    null_peaks = max_dchi2_null

    obs_peak = float(pgram.best_delta_chi2)
    n_exceed = int(np.sum(null_peaks >= obs_peak))
    emp_fap = float((n_exceed + 1) / (n_permutations + 1))
    null_median = float(np.median(null_peaks))
    null_p99 = float(np.percentile(null_peaks, 99.0))

    if emp_fap > max_fap:
        reasons.append(
            f"Permutation FAP = {emp_fap:.4f} > {max_fap:.4f} (obs delta_chi2={obs_peak:.1f}, null p99={null_p99:.1f})"
        )

    # 2. Out-of-Sample Temporal Holdout (chronological 70% train -> 30% blind holdout)
    order = np.argsort(t_yr)
    split_idx = int(len(t_yr) * (1.0 - holdout_frac))
    holdout_applicable = (len(t_yr) >= 25) and (best_period_days <= 1.35 * baseline_days)
    holdout_delta_ll = 0.0
    if holdout_applicable:
        tr = order[:split_idx]
        ho = order[split_idx:]
        x5_tr, x5_ho = x5[tr], x5[ho]
        xk_full = design_matrix_keplerian(t_yr, psi, pi_al, [best_orbit1])
        xk_tr, xk_ho = xk_full[tr], xk_full[ho]

        th0_tr, _, _ = solve_student_t_irls(x5_tr, y[tr], sigma[tr], nu=nu)
        th1_tr, _, _ = solve_student_t_irls(xk_tr, y[tr], sigma[tr], nu=nu)

        resid0_ho = y[ho] - x5_ho @ th0_tr
        resid1_ho = y[ho] - xk_ho @ th1_tr
        ll0_ho = log_likelihood_student_t(resid0_ho, sigma[ho], nu=nu)
        ll1_ho = log_likelihood_student_t(resid1_ho, sigma[ho], nu=nu)
        holdout_delta_ll = float(ll1_ho - ll0_ho)

        if holdout_delta_ll < min_holdout_delta_ll:
            reasons.append(
                f"Out-of-sample 30% temporal holdout failed: delta_lnL_t = {holdout_delta_ll:.2f} < {min_holdout_delta_ll:.2f}"
            )

    # 3. Gaia Scanning-Law Alias Guard
    near_alias: float | None = None
    for alias_p in GAIA_ALIAS_PERIODS_DAYS:
        if abs(best_period_days - alias_p) / alias_p <= alias_tol_frac:
            near_alias = alias_p
            break
    if near_alias is not None:
        # Require extra-stringent evidence to survive a known Gaia alias period
        if comparison.delta_bic_h1_vs_h0 < 45.0 or (holdout_applicable and holdout_delta_ll < 5.0):
            reasons.append(
                f"Period {best_period_days:.1f} d lies within {100*alias_tol_frac:.0f}% of Gaia alias {near_alias:.1f} d "
                f"without extra-stringent confirmation"
            )

    return GateResult(
        gate_name="Gate2_PermutationNull_Holdout",
        passed=(len(reasons) == 0),
        severity="HARD",
        metrics={
            "obs_periodogram_delta_chi2": round(obs_peak, 2),
            "null_median_delta_chi2": round(null_median, 2),
            "null_p99_delta_chi2": round(null_p99, 2),
            "empirical_fap": round(emp_fap, 5),
            "holdout_applicable": holdout_applicable,
            "holdout_delta_ll_student": round(holdout_delta_ll, 2),
            "near_gaia_alias_days": near_alias,
        },
        reasons=reasons,
    )
