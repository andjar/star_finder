"""Exact 1D Gaia along-scan astrometric design matrices and forward models."""

from __future__ import annotations

import numpy as np

from star_finder.physics.kepler import elliptical_rectangular_coords


def design_matrix_5param(
    t_yr: np.ndarray,
    scan_angle_rad: np.ndarray,
    parallax_factor_al: np.ndarray,
) -> np.ndarray:
    """Build the exact Gaia 5-parameter single-star along-scan design matrix (N x 5).

    Columns correspond to:
        [delta_alpha_star (mas), delta_dec (mas), parallax (mas), pm_ra_star (mas/yr), pm_dec (mas/yr)]

    Using Gaia's official along-scan convention (scan angle psi measured East of North):
        w_AL(t) = d_alpha*(t) * sin(psi) + d_dec(t) * cos(psi) + parallax * Pi_AL
    """
    sin_p = np.sin(scan_angle_rad)
    cos_p = np.cos(scan_angle_rad)
    return np.column_stack(
        [
            sin_p,
            cos_p,
            parallax_factor_al,
            t_yr * sin_p,
            t_yr * cos_p,
        ]
    )


def design_matrix_accel(
    t_yr: np.ndarray,
    scan_angle_rad: np.ndarray,
    parallax_factor_al: np.ndarray,
    order: int = 2,
) -> np.ndarray:
    """Build 7-parameter (order=2, acceleration) or 9-parameter (order=3, jerk) Gaia design matrix."""
    x5 = design_matrix_5param(t_yr, scan_angle_rad, parallax_factor_al)
    sin_p = np.sin(scan_angle_rad)
    cos_p = np.cos(scan_angle_rad)
    cols = [x5, 0.5 * (t_yr**2) * sin_p, 0.5 * (t_yr**2) * cos_p]
    if order >= 3:
        cols.extend([(1.0 / 6.0) * (t_yr**3) * sin_p, (1.0 / 6.0) * (t_yr**3) * cos_p])
    return np.column_stack(cols)


def design_matrix_scan_harmonics(
    t_yr: np.ndarray,
    scan_angle_rad: np.ndarray,
    parallax_factor_al: np.ndarray,
    max_harmonic: int = 2,
) -> np.ndarray:
    """Build 5-parameter + scan-angle harmonic nuisance model (detects spurious scan-correlated artifacts).

    For max_harmonic=2, adds cos(2*psi), sin(2*psi) (k=1 is already spanned by delta_alpha*, delta_dec!)
    plus optional k=3 harmonics to capture blended-double-star and PSF scan-angle systematics.
    Note: k=1 harmonics cos(psi), sin(psi) are collinear with static position offsets (d_dec, d_alpha*),
    so we start harmonics at k=2 (4 extra params for k=2,3) to keep the design matrix strictly full-rank!
    """
    x5 = design_matrix_5param(t_yr, scan_angle_rad, parallax_factor_al)
    extra = []
    # k=2 is the classic Gaia IPD / unresolved binary harmonic (ipd_gof_harmonic_amplitude);
    # k=3 captures asymmetric PSF / crowding artifacts.
    for k in range(2, max_harmonic + 2):
        extra.append(np.cos(k * scan_angle_rad))
        extra.append(np.sin(k * scan_angle_rad))
    return np.column_stack([x5, *extra])


def kepler_thiele_innes_columns(
    t_yr: np.ndarray,
    scan_angle_rad: np.ndarray,
    period_yr: float,
    eccentricity: float,
    tp_yr: float,
) -> np.ndarray:
    """Build the 4 linear Thiele-Innes columns [A, B, F, G] projected onto the along-scan direction.

    Because:
        d_dec = A*X + F*Y
        d_alpha* = B*X + G*Y
        w_orb = d_alpha* * sin(psi) + d_dec * cos(psi)
              = A * (X*cos(psi)) + B * (X*sin(psi)) + F * (Y*cos(psi)) + G * (Y*sin(psi))
    """
    X, Y = elliptical_rectangular_coords(t_yr, period_yr, eccentricity, tp_yr)
    sin_p = np.sin(scan_angle_rad)
    cos_p = np.cos(scan_angle_rad)
    return np.column_stack(
        [
            X * cos_p,  # multiplies A
            X * sin_p,  # multiplies B
            Y * cos_p,  # multiplies F
            Y * sin_p,  # multiplies G
        ]
    )


def design_matrix_keplerian(
    t_yr: np.ndarray,
    scan_angle_rad: np.ndarray,
    parallax_factor_al: np.ndarray,
    orbits: list[tuple[float, float, float]],
) -> np.ndarray:
    """Build joint 5-parameter + N-companion Thiele-Innes design matrix (N_obs x (5 + 4*N_comp)).

    Parameters
    ----------
    orbits : list of (period_yr, eccentricity, tp_yr)
        Nonlinear orbital elements for each companion.
    """
    blocks = [design_matrix_5param(t_yr, scan_angle_rad, parallax_factor_al)]
    for period_yr, ecc, tp_yr in orbits:
        blocks.append(kepler_thiele_innes_columns(t_yr, scan_angle_rad, period_yr, ecc, tp_yr))
    return np.column_stack(blocks)


def project_single_star_residuals(
    y: np.ndarray,
    sigma: np.ndarray,
    x5: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute weighted least-squares 5-parameter fit and (I - H) projected residuals."""
    inv_s = 1.0 / sigma
    xw = x5 * inv_s[:, None]
    yw = y * inv_s
    theta, *_ = np.linalg.lstsq(xw, yw, rcond=None)
    model = x5 @ theta
    resid = y - model
    return theta, model, resid
