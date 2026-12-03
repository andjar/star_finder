"""Unit tests for exact Keplerian solver, Thiele-Innes inversion, and astrometric mass function."""

from __future__ import annotations

import math
import numpy as np

from star_finder.physics.astrometry import design_matrix_5param, project_single_star_residuals
from star_finder.physics.kepler import (
    M_JUP_PER_M_SUN,
    astrometric_mass_function,
    astrometric_signature_mas,
    campbell_to_thiele_innes,
    solve_dark_companion_mass,
    solve_kepler,
    thiele_innes_to_campbell,
)


def test_kepler_solver_machine_precision() -> None:
    M = np.linspace(-3.0 * np.pi, 3.0 * np.pi, 500)
    for ecc in (0.0, 0.1, 0.5, 0.85, 0.96):
        E = solve_kepler(M, ecc)
        m_wrapped = (M + np.pi) % (2.0 * np.pi) - np.pi
        resid = E - ecc * np.sin(E) - m_wrapped
        assert np.max(np.abs(resid)) < 1e-11


def test_thiele_innes_campbell_roundtrip_500_random() -> None:
    rng = np.random.default_rng(12345)
    for _ in range(500):
        a0 = float(rng.uniform(0.05, 50.0))
        inc = float(rng.uniform(0.05, math.pi - 0.05))
        omega = float(rng.uniform(0.0, 2.0 * math.pi))
        big_omega = float(rng.uniform(0.0, 2.0 * math.pi))

        A, B, F, G = campbell_to_thiele_innes(a0, inc, omega, big_omega)
        a0_r, inc_r, om_r, bom_r = thiele_innes_to_campbell(A, B, F, G)
        A2, B2, F2, G2 = campbell_to_thiele_innes(a0_r, inc_r, om_r, bom_r)

        assert math.isclose(a0, a0_r, rel_tol=1e-9, abs_tol=1e-12)
        assert math.isclose(inc, inc_r, rel_tol=1e-9, abs_tol=1e-10)
        assert math.isclose(A, A2, abs_tol=1e-10)
        assert math.isclose(B, B2, abs_tol=1e-10)
        assert math.isclose(F, F2, abs_tol=1e-10)
        assert math.isclose(G, G2, abs_tol=1e-10)


def test_dark_companion_mass_inversion_all_regimes() -> None:
    cases = [
        # (host_msun, true_comp_msun, period_days, parallax_mas)
        (0.5, 1.0 * M_JUP_PER_M_SUN, 800.0, 50.0),   # 1 M_Jup planet
        (0.5, 10.0 * M_JUP_PER_M_SUN, 600.0, 30.0),  # 10 M_Jup super-Jupiter
        (0.9, 1.45, 550.0, 3.0),                      # Dormant neutron star
        (1.0, 12.0, 500.0, 1.5),                      # Dormant black hole
    ]
    for m1, m2_true, p_days, plx in cases:
        a0 = astrometric_signature_mas(m1, m2_true, p_days, plx, flux_ratio_l=0.0)
        f_ast = astrometric_mass_function(a0, plx, p_days)
        m2_rec = solve_dark_companion_mass(f_ast, m1)
        assert math.isclose(m2_rec, m2_true, rel_tol=1e-8)


def test_single_star_5param_exact_recovery() -> None:
    rng = np.random.default_rng(7)
    t = np.linspace(-2.5, 2.5, 60)
    psi = rng.uniform(-np.pi, np.pi, size=len(t))
    pi_al = np.sin(2.0 * np.pi * t) * np.sin(psi)
    x5 = design_matrix_5param(t, psi, pi_al)
    true_theta = np.array([0.4, -0.3, 42.0, -15.2, 23.8])
    y = x5 @ true_theta
    sigma = np.full_like(y, 0.1)
    theta_hat, _, resid = project_single_star_residuals(y, sigma, x5)
    assert np.allclose(theta_hat, true_theta, atol=1e-10)
    assert np.max(np.abs(resid)) < 1e-10
