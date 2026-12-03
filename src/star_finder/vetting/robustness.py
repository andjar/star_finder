"""Gate 1: Heavy-tailed Student-t likelihood & leave-worst-transits-out jackknife veto."""

from __future__ import annotations

import numpy as np

from star_finder.models.likelihood import DEFAULT_STUDENT_NU, solve_student_t_irls
from star_finder.physics.astrometry import design_matrix_5param, design_matrix_keplerian
from star_finder.physics.kepler import thiele_innes_to_campbell
from star_finder.schemas import EpochData, GateResult, ModelComparison


def evaluate_robustness_gate(
    epochs: EpochData,
    comparison: ModelComparison,
    best_orbit1: tuple[float, float, float],
    min_delta_bic_student: float = 20.0,
    min_jackknife_delta_ll: float = 10.0,
    n_drop_worst: int = 3,
    max_amp_drop_frac: float = 0.55,
    nu: float = DEFAULT_STUDENT_NU,
) -> GateResult:
    """Verify signal survives Student-t likelihood and dropping the worst-leverage epochs."""
    t_yr = np.asarray(epochs.obs_time_tcb_yr, dtype=np.float64)
    y = np.asarray(epochs.centroid_pos_al_mas, dtype=np.float64)
    sigma = np.asarray(epochs.centroid_pos_error_al_mas, dtype=np.float64)
    psi = np.asarray(epochs.scan_pos_angle_rad, dtype=np.float64)
    pi_al = np.asarray(epochs.parallax_factor_al, dtype=np.float64)

    reasons: list[str] = []
    delta_bic_t = comparison.delta_bic_h1_vs_h0
    if delta_bic_t < min_delta_bic_student:
        reasons.append(
            f"Student-t delta_BIC(H0 - H1) = {delta_bic_t:.1f} < threshold {min_delta_bic_student:.1f}"
        )

    # Identify top-k epochs with largest normalized residuals under H0
    x5 = design_matrix_5param(t_yr, psi, pi_al)
    _, resid_h0, _ = solve_student_t_irls(x5, y, sigma, nu=nu)
    norm_resid = np.abs(resid_h0 / sigma)
    k_drop = min(n_drop_worst, max(1, len(y) // 15))
    worst_idx = np.argsort(norm_resid)[-k_drop:]
    keep_mask = np.ones(len(y), dtype=bool)
    keep_mask[worst_idx] = False

    # Refit H0 and H1 (at candidate orbital period/ecc/tp) on the trimmed epoch set
    x5_jk = x5[keep_mask]
    xk_jk = design_matrix_keplerian(
        t_yr[keep_mask], psi[keep_mask], pi_al[keep_mask], [best_orbit1]
    )
    _, _, ll0_jk = solve_student_t_irls(x5_jk, y[keep_mask], sigma[keep_mask], nu=nu)
    theta_jk, _, ll1_jk = solve_student_t_irls(xk_jk, y[keep_mask], sigma[keep_mask], nu=nu)
    delta_ll_jk = float(ll1_jk - ll0_jk)

    a0_full = comparison.h1_kepler.components[0].a0_mas if comparison.h1_kepler.components else 0.0
    a0_jk, _, _, _ = thiele_innes_to_campbell(*[float(v) for v in theta_jk[5:9]])
    amp_drop_frac = 0.0 if a0_full <= 1e-12 else max(0.0, (a0_full - a0_jk) / a0_full)

    if delta_ll_jk < min_jackknife_delta_ll:
        reasons.append(
            f"Jackknife (drop top-{k_drop} epochs) delta_lnL_t = {delta_ll_jk:.1f} < {min_jackknife_delta_ll:.1f}"
        )
    if amp_drop_frac > max_amp_drop_frac:
        reasons.append(
            f"Jackknife amplitude collapsed by {100.0 * amp_drop_frac:.1f}% (a0: {a0_full:.3f} -> {a0_jk:.3f} mas)"
        )

    return GateResult(
        gate_name="Gate1_Robustness_Jackknife",
        passed=(len(reasons) == 0),
        severity="HARD",
        metrics={
            "delta_bic_student_h1_vs_h0": round(delta_bic_t, 2),
            "jackknife_dropped_epochs": int(k_drop),
            "jackknife_delta_ll_student": round(delta_ll_jk, 2),
            "a0_full_mas": round(a0_full, 4),
            "a0_jackknife_mas": round(a0_jk, 4),
            "amp_drop_frac": round(amp_drop_frac, 3),
        },
        reasons=reasons,
    )
