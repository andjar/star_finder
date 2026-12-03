"""Wedge 2: 2nd-Companion (Multi-Planet & Tertiary) Residual Hunt in Gaia DR4 NssTwoBodyOrbit.

DPAC's NssTwoBodyOrbit fits 1 Keplerian orbit and stops. Nearby systems with a real
second companion (resonant outer giant planet or hierarchical tertiary) are left with
elevated post-fit excess (tuwe >= 1.40 or astrometric_jitter >= 0.12 mas) while being
absent from NssMultipleOrbits.

This module streams those exact high-residual NssTwoBodyOrbit stars, locks/jointly fits
DPAC's 1st companion via fixed_orbits in circular_thiele_innes_periodogram, and runs our
simultaneous 2-companion (H2, 19-parameter) Keplerian refit + permutation null FAP!
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from star_finder.models.fitter import (
    circular_thiele_innes_periodogram,
    fit_two_keplerian,
)
from star_finder.models.likelihood import compute_bic, solve_student_t_irls
from star_finder.physics.astrometry import design_matrix_keplerian
from star_finder.physics.kepler import (
    JULIAN_YEAR_DAYS,
    M_SUN_PER_M_JUP,
    astrometric_mass_function,
    solve_dark_companion_mass,
    thiele_innes_to_campbell,
)
from star_finder.schemas import EpochData, SourceMetadata

# Gaia DR4 NssTwoBodyOrbit t_periastron is in days relative to J2017.5
def search_second_companion_residual(
    epochs: EpochData,
    metadata: SourceMetadata,
    orbit1_dpac: dict[str, float],
    min_delta_bic_h2: float = 25.0,
    n_permutations: int = 100,
    max_fap: float = 0.01,
    seed: int = 42,
) -> dict[str, Any]:
    """Search for a statistically significant 2nd astrometric companion around a known DR4 orbit."""
    t_yr = np.asarray(epochs.obs_time_tcb_yr, dtype=np.float64)
    y = np.asarray(epochs.centroid_pos_al_mas, dtype=np.float64)
    sigma = np.asarray(epochs.centroid_pos_error_al_mas, dtype=np.float64)
    psi = np.asarray(epochs.scan_pos_angle_rad, dtype=np.float64)
    pi_al = np.asarray(epochs.parallax_factor_al, dtype=np.float64)
    n_obs = len(t_yr)

    p1_d = float(orbit1_dpac["period_days"])
    p1_yr = p1_d / JULIAN_YEAR_DAYS
    e1 = float(np.clip(orbit1_dpac["eccentricity"], 0.0, 0.92))
    tp1_yr = float(orbit1_dpac.get("t_periastron_days", 0.0)) / JULIAN_YEAR_DAYS
    orb1 = (p1_yr, e1, tp1_yr)

    # 1. Baseline 1-companion Student-t fit (12 params: 5 single-star + 7 orbit1)
    x1 = design_matrix_keplerian(t_yr, psi, pi_al, [orb1])
    th1, resid1, ll1_t = solve_student_t_irls(x1, y, sigma)
    bic1_t = compute_bic(ll1_t, 12, n_obs)

    # 2. Exact residual periodogram orthogonalized against BOTH 5-param AND orbit1!
    pgram2 = circular_thiele_innes_periodogram(
        t_yr, y, sigma, psi, pi_al,
        min_period_days=40.0,
        max_period_days=min(float(np.ptp(t_yr)) * JULIAN_YEAR_DAYS * 1.4, 2400.0),
        n_grid=240,
        fixed_orbits=[orb1],
    )
    # Require candidate 2nd period to be well-separated from orbit1 and its 2x/0.5x harmonics
    p2_seed_d = None
    for cand_p in pgram2.top_periods_days:
        ratio = max(cand_p, p1_d) / max(min(cand_p, p1_d), 1.0)
        if abs(ratio - 1.0) < 0.15 or abs(ratio - 2.0) < 0.10:
            continue
        p2_seed_d = cand_p
        break
    if p2_seed_d is None:
        return {"detected": False, "reason": "No distinct 2nd period separated from orbit1 harmonics"}

    # 3. Simultaneous 2-companion (19-parameter) Keplerian refit
    h2_sum, _, _ = fit_two_keplerian(
        t_yr, y, sigma, psi, pi_al, metadata, orb1, [p2_seed_d]
    )
    delta_bic_h2 = bic1_t - h2_sum.bic_student_t

    # 4. Scan-law permutation FAP on orbit1 residuals
    rng = np.random.default_rng(seed)
    inv_s = 1.0 / sigma
    Q_1, _ = np.linalg.qr(x1 * inv_s[:, None], mode="reduced")
    z1 = np.clip(resid1 / sigma, -4.5, 4.5)
    z1_unit = z1 / max(float(np.std(z1)), 1.0)
    Y_null = np.column_stack([rng.permutation(z1_unit) for _ in range(n_permutations)])
    R_null = Y_null - Q_1 @ (Q_1.T @ Y_null)

    sin_p, cos_p = np.sin(psi), np.cos(psi)
    two_pi_t = 2.0 * np.pi * t_yr * JULIAN_YEAR_DAYS
    freqs = 1.0 / pgram2.periods_days[::2]
    max_null = np.zeros(n_permutations, dtype=np.float64)
    for freq in freqs:
        ph = two_pi_t * freq
        c, s = np.cos(ph), np.sin(ph)
        K_w = np.column_stack([c * cos_p, c * sin_p, s * cos_p, s * sin_p]) * inv_s[:, None]
        K_perp = K_w - Q_1 @ (Q_1.T @ K_w)
        q_k, _ = np.linalg.qr(K_perp, mode="reduced")
        dchi2 = np.sum((q_k.T @ R_null) ** 2, axis=0)
        np.maximum(max_null, dchi2, out=max_null)

    emp_fap = float((int(np.sum(max_null >= pgram2.best_delta_chi2)) + 1) / (n_permutations + 1))

    # Identify whichever fitted component is the NEW 2nd companion (not DPAC's orbit1)
    c2 = None
    if len(h2_sum.components) >= 2:
        d0 = abs(h2_sum.components[0].period_days - p1_d) / max(p1_d, 1.0)
        d1 = abs(h2_sum.components[1].period_days - p1_d) / max(p1_d, 1.0)
        c2 = h2_sum.components[1] if d0 <= d1 else h2_sum.components[0]
    detected = bool(c2 is not None and delta_bic_h2 >= min_delta_bic_h2 and emp_fap <= max_fap)
    return {
        "source_id": metadata.source_id,
        "detected": detected,
        "delta_bic_h2_vs_h1": round(float(delta_bic_h2), 2),
        "empirical_fap": round(emp_fap, 5),
        "orbit1_period_days": round(p1_d, 2),
        "orbit2_period_days": round(float(c2.period_days), 2) if c2 else None,
        "orbit2_ecc": round(float(c2.eccentricity), 3) if c2 else None,
        "orbit2_a0_mas": round(float(c2.a0_mas), 4) if c2 else None,
        "orbit2_inc_deg": round(float(c2.inclination_deg), 1) if c2 else None,
        "orbit2_m2_min_mjup": round(float(c2.m2_min_mjup or 0.0), 2) if c2 else None,
        "orbit2_m2_min_msun": round(float(c2.m2_min_msun or 0.0), 4) if c2 else None,
    }
