"""Empirical Gaia photometric stellar mass estimator (Pecaut & Mamajek / Mann et al. main sequence)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from star_finder.vetting.astrophysics import absolute_g_mag, expected_main_sequence_mg

# Empirical main-sequence (M_G -> Mass [M_sun]) anchored to Pecaut & Mamajek (2013/2024 updates)
# and Mann et al. (2019) Gaia/2MASS M-dwarf calibration.
_MS_MG_GRID = np.array(
    [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5, 13.5, 14.5, 15.5],
    dtype=np.float64,
)
_MS_MASS_GRID = np.array(
    [2.30, 1.85, 1.48, 1.22, 1.02, 0.86, 0.72, 0.61, 0.51, 0.40, 0.30, 0.21, 0.15, 0.11, 0.09, 0.08],
    dtype=np.float64,
)


@dataclass
class HostMassEstimate:
    """Estimated primary star mass with uncertainty and evolutionary-stage flag."""

    mass_msun: float
    mass_err_msun: float
    m_g: float
    evolutionary_stage: str  # MAIN_SEQUENCE | GIANT | WHITE_DWARF | SUBDWARF_OR_OUTLIER


def estimate_host_mass_from_gaia(
    phot_g_mean_mag: float,
    parallax_mas: float,
    bp_rp: float,
    parallax_error_mas: float = 0.05,
) -> HostMassEstimate:
    """Estimate primary star mass (M_sun) and 1-sigma uncertainty from Gaia DR4 photometry & parallax.

    Returns conservative mass uncertainties (~8% on main sequence, ~25% for red giants where
    isochrone degeneracy is wider without spectroscopy).
    """
    mg = absolute_g_mag(phot_g_mean_mag, parallax_mas)
    mg_ms = expected_main_sequence_mg(bp_rp)
    delta_mg = mg_ms - mg  # > 0 means brighter than MS

    # Evolutionary classification on Gaia CMD
    if mg > 10.0 and bp_rp < 1.2:
        # White dwarf cooling sequence
        return HostMassEstimate(mass_msun=0.60, mass_err_msun=0.10, m_g=mg, evolutionary_stage="WHITE_DWARF")

    if mg < 2.5 and bp_rp > 0.95:
        # Red giant branch (typical field giant mass ~1.0-1.5 M_sun; Gaia BH2/BH3-like hosts)
        return HostMassEstimate(mass_msun=1.15, mass_err_msun=0.30, m_g=mg, evolutionary_stage="GIANT")

    # Main-sequence mass via M_G interpolation (robust against small color reddening for nearby stars)
    mass = float(np.interp(mg, _MS_MG_GRID, _MS_MASS_GRID))
    # Propagate parallax error into M_G error + 7% intrinsic M-L scatter
    rel_plx_err = parallax_error_mas / max(parallax_mas, 1e-6)
    dm_g = (5.0 / math.log(10.0)) * rel_plx_err
    m_plus = float(np.interp(mg - dm_g, _MS_MG_GRID, _MS_MASS_GRID))
    m_minus = float(np.interp(mg + dm_g, _MS_MG_GRID, _MS_MASS_GRID))
    plx_mass_err = 0.5 * abs(m_plus - m_minus)

    stage = "MAIN_SEQUENCE" if abs(delta_mg) <= 1.2 else "SUBDWARF_OR_OUTLIER"
    rel_floor = 0.08 if stage == "MAIN_SEQUENCE" else 0.18
    mass_err = float(math.hypot(plx_mass_err, rel_floor * mass))
    return HostMassEstimate(
        mass_msun=round(mass, 4),
        mass_err_msun=round(max(mass_err, 0.015), 4),
        m_g=round(mg, 3),
        evolutionary_stage=stage,
    )
