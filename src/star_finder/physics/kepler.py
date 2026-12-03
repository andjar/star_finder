"""Vectorized Kepler equation solver, Thiele-Innes <-> Campbell transforms, and mass-function inversion."""

from __future__ import annotations

import math
import numpy as np

# Exact IAU astronomical constants
AU_KM: float = 149_597_870.7
JULIAN_YEAR_DAYS: float = 365.25
JULIAN_YEAR_S: float = JULIAN_YEAR_DAYS * 86_400.0
M_SUN_PER_M_JUP: float = 1047.348644
M_JUP_PER_M_SUN: float = 1.0 / M_SUN_PER_M_JUP
V_CIRC_1AU_KMS: float = (2.0 * math.pi * AU_KM) / JULIAN_YEAR_S  # ~29.78525 km/s


def solve_kepler(mean_anomaly: np.ndarray, eccentricity: float, tol: float = 1e-12, max_iter: int = 30) -> np.ndarray:
    """Solve Kepler's equation M = E - e sin(E) via vectorized Halley's method.

    Parameters
    ----------
    mean_anomaly : np.ndarray
        Mean anomaly in radians (arbitrary range).
    eccentricity : float
        Orbital eccentricity in [0, 0.99).
    tol : float
        Convergence tolerance in radians.
    max_iter : int
        Maximum Halley iterations.

    Returns
    -------
    np.ndarray
        Eccentric anomaly E in radians, wrapped consistently with M in [-pi, pi].
    """
    e = float(eccentricity)
    if not (0.0 <= e < 1.0):
        raise ValueError(f"Eccentricity must be in [0, 1), got {e}")

    m_arr = np.asarray(mean_anomaly, dtype=np.float64)
    # Wrap to [-pi, pi] for fast, monotone Halley convergence
    m = (m_arr + np.pi) % (2.0 * np.pi) - np.pi
    if e == 0.0:
        return m

    # Danby / Markley-inspired initial guess
    E = m + 0.85 * e * np.sign(np.sin(m))
    for _ in range(max_iter):
        sin_e = np.sin(E)
        cos_e = np.cos(E)
        f = E - e * sin_e - m
        fp = 1.0 - e * cos_e
        fpp = e * sin_e
        # Halley update
        denom = fp - 0.5 * f * fpp / fp
        delta = f / denom
        E = E - delta
        if np.max(np.abs(delta)) < tol:
            break
    return E


def elliptical_rectangular_coords(
    t_yr: np.ndarray,
    period_yr: float,
    eccentricity: float,
    tp_yr: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Thiele-Innes elliptical rectangular coordinates X(t), Y(t).

    X(t) = cos(E) - e
    Y(t) = sqrt(1 - e^2) * sin(E)
    """
    mean_anomaly = (2.0 * np.pi / period_yr) * (np.asarray(t_yr, dtype=np.float64) - tp_yr)
    E = solve_kepler(mean_anomaly, eccentricity)
    X = np.cos(E) - eccentricity
    Y = math.sqrt(1.0 - eccentricity * eccentricity) * np.sin(E)
    return X, Y


def campbell_to_thiele_innes(
    a0_mas: float,
    inc_rad: float,
    omega_rad: float,
    big_omega_rad: float,
) -> tuple[float, float, float, float]:
    """Convert Campbell elements (a0, i, omega, Omega) to Thiele-Innes constants (A, B, F, G) in mas.

    Convention (standard Gaia/astrometry):
    - North (+delta): d_delta = A * X + F * Y
    - East  (+alpha*): d_alpha_star = B * X + G * Y
    """
    cos_w, sin_w = math.cos(omega_rad), math.sin(omega_rad)
    cos_O, sin_O = math.cos(big_omega_rad), math.sin(big_omega_rad)
    cos_i = math.cos(inc_rad)

    A = a0_mas * (cos_w * cos_O - sin_w * sin_O * cos_i)
    B = a0_mas * (cos_w * sin_O + sin_w * cos_O * cos_i)
    F = a0_mas * (-sin_w * cos_O - cos_w * sin_O * cos_i)
    G = a0_mas * (-sin_w * sin_O + cos_w * cos_O * cos_i)
    return A, B, F, G


def thiele_innes_to_campbell(
    A: float,
    B: float,
    F: float,
    G: float,
) -> tuple[float, float, float, float]:
    """Exact analytical inversion from Thiele-Innes (A, B, F, G) to Campbell (a0_mas, inc_rad, omega_rad, big_omega_rad).

    Resolves the astrometric pi-degeneracy by enforcing Omega in [0, pi) and omega in [0, 2*pi).
    """
    u = 0.5 * (A * A + B * B + F * F + G * G)
    v = A * G - B * F
    disc = max(0.0, u * u - v * v)
    a0_sq = max(0.0, u + math.sqrt(disc))
    a0_mas = math.sqrt(a0_sq)

    if a0_mas < 1e-15:
        return 0.0, 0.0, 0.0, 0.0

    cos_i = max(-1.0, min(1.0, v / a0_sq))
    inc_rad = math.acos(cos_i)

    sum_ang = math.atan2(B - F, A + G)
    diff_ang = math.atan2(-B - F, A - G)

    omega_rad = 0.5 * (sum_ang + diff_ang)
    big_omega_rad = 0.5 * (sum_ang - diff_ang)

    # Canonicalize Omega in [0, pi) using the (omega+pi, Omega+pi) astrometric symmetry
    big_omega_rad = big_omega_rad % (2.0 * math.pi)
    omega_rad = omega_rad % (2.0 * math.pi)
    if big_omega_rad >= math.pi:
        big_omega_rad -= math.pi
        omega_rad = (omega_rad + math.pi) % (2.0 * math.pi)

    return a0_mas, inc_rad, omega_rad, big_omega_rad


def astrometric_mass_function(a0_mas: float, parallax_mas: float, period_days: float) -> float:
    """Compute the astrometric mass function f_ast = (a0 / parallax)^3 / P_yr^2 in M_sun.

    For a dark companion (flux ratio l = 0):
        f_ast = M2^3 / (M1 + M2)^2
    """
    if parallax_mas <= 0.0 or period_days <= 0.0 or a0_mas <= 0.0:
        return 0.0
    a0_au = a0_mas / parallax_mas
    p_yr = period_days / JULIAN_YEAR_DAYS
    return (a0_au**3) / (p_yr**2)


def solve_dark_companion_mass(f_ast_msun: float, host_mass_msun: float) -> float:
    """Solve exact cubic M2^3 - f * (M1 + M2)^2 = 0 for the unique positive companion mass M2 (in M_sun).

    Valid across all mass regimes from sub-Earth exoplanets (M2 << M1) to 50 M_sun black holes (M2 >> M1).
    """
    if f_ast_msun <= 0.0:
        return 0.0
    f = float(f_ast_msun)
    m1 = float(host_mass_msun)

    # Polynomial: m2^3 - f*m2^2 - 2*f*m1*m2 - f*m1^2 = 0
    coeffs = [1.0, -f, -2.0 * f * m1, -f * m1 * m1]
    roots = np.roots(coeffs)
    real_pos = [float(r.real) for r in roots if abs(r.imag) < 1e-9 and r.real > 0.0]
    if not real_pos:
        return 0.0
    return max(real_pos)


def astrometric_signature_mas(
    m_host_msun: float,
    m_comp_msun: float,
    period_days: float,
    parallax_mas: float,
    flux_ratio_l: float = 0.0,
) -> float:
    """Compute photocenter astrometric semi-major axis alpha_0 in mas.

    Includes general luminous-companion dilution factor |q/(1+q) - l/(1+l)| where
    q = M2/M1 and l = F2/F1. For a dark companion (l = 0), this reduces to the exact barycentric wobble.
    """
    p_yr = period_days / JULIAN_YEAR_DAYS
    a_rel_au = ((m_host_msun + m_comp_msun) * (p_yr**2)) ** (1.0 / 3.0)
    q = m_comp_msun / m_host_msun
    dilution = abs(q / (1.0 + q) - flux_ratio_l / (1.0 + flux_ratio_l))
    a0_au = a_rel_au * dilution
    return a0_au * parallax_mas


def predicted_rv_semiamplitude_kms(
    a0_mas: float,
    parallax_mas: float,
    period_days: float,
    eccentricity: float,
    inc_rad: float,
) -> float:
    """Compute predicted primary radial-velocity semi-amplitude K1 (km/s) assuming a dark companion."""
    if parallax_mas <= 0.0 or period_days <= 0.0 or a0_mas <= 0.0:
        return 0.0
    a0_au = a0_mas / parallax_mas
    p_yr = period_days / JULIAN_YEAR_DAYS
    return (V_CIRC_1AU_KMS * a0_au / (p_yr * math.sqrt(max(1e-8, 1.0 - eccentricity**2)))) * abs(math.sin(inc_rad))
