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
    ag_gspphot: float | None = None,
    ebpminrp_gspphot: float | None = None,
    logg_gspphot: float | None = None,
    mass_flame: float | None = None,
) -> HostMassEstimate:
    """Estimate primary star mass (M_sun) and 1-sigma uncertainty from Gaia photometry,
    optional GSP-Phot extinction/logg, and optional FLAME mass.

    De-reddens M_G and BP-RP when ag_gspphot / ebpminrp_gspphot are supplied, detects
    subgiants (logg < 4.0) and red giants, and propagates conservative systematic floors.
    """
    ag = max(0.0, float(ag_gspphot)) if ag_gspphot is not None else 0.0
    ebr = max(0.0, float(ebpminrp_gspphot)) if ebpminrp_gspphot is not None else 0.0
    mg = absolute_g_mag(phot_g_mean_mag, parallax_mas) - ag
    bprp_0 = bp_rp - ebr
    mg_ms = expected_main_sequence_mg(bprp_0)
    delta_mg = mg_ms - mg  # > 0 means brighter than MS

    # If Gaia FLAME spectroscopic/isochrone mass is explicitly provided and physical, prefer it
    if mass_flame is not None and 0.15 <= float(mass_flame) <= 8.0:
        mf = float(mass_flame)
        stage = "GIANT" if (mg < 2.5 and bprp_0 > 0.95) else ("SUBGIANT" if (logg_gspphot is not None and logg_gspphot < 4.0) else "MAIN_SEQUENCE")
        return HostMassEstimate(
            mass_msun=round(mf, 4),
            mass_err_msun=round(max(0.10 * mf, 0.03), 4),
            m_g=round(mg, 3),
            evolutionary_stage=stage,
        )

    # Evolutionary classification on de-reddened Gaia CMD
    if mg > 10.0 and bprp_0 < 1.2:
        return HostMassEstimate(mass_msun=0.60, mass_err_msun=0.10, m_g=round(mg, 3), evolutionary_stage="WHITE_DWARF")

    if mg < 2.5 and bprp_0 > 0.95:
        return HostMassEstimate(mass_msun=1.15, mass_err_msun=0.30, m_g=round(mg, 3), evolutionary_stage="GIANT")

    # Main-sequence mass via de-reddened M_G,0 interpolation
    mass = float(np.interp(mg, _MS_MG_GRID, _MS_MASS_GRID))
    rel_plx_err = parallax_error_mas / max(parallax_mas, 1e-6)
    dm_g = (5.0 / math.log(10.0)) * rel_plx_err
    m_plus = float(np.interp(mg - dm_g, _MS_MG_GRID, _MS_MASS_GRID))
    m_minus = float(np.interp(mg + dm_g, _MS_MG_GRID, _MS_MASS_GRID))
    plx_mass_err = 0.5 * abs(m_plus - m_minus)

    if logg_gspphot is not None and logg_gspphot < 4.0 and mg < 4.5:
        stage = "SUBGIANT"
        rel_floor = 0.15
    elif abs(delta_mg) <= 1.2:
        stage = "MAIN_SEQUENCE"
        rel_floor = 0.08 if ag_gspphot is not None else 0.11
    else:
        stage = "SUBDWARF_OR_OUTLIER"
        rel_floor = 0.18
    mass_err = float(math.hypot(plx_mass_err, rel_floor * mass))
    return HostMassEstimate(
        mass_msun=round(mass, 4),
        mass_err_msun=round(max(mass_err, 0.015), 4),
        m_g=round(mg, 3),
        evolutionary_stage=stage,
    )
