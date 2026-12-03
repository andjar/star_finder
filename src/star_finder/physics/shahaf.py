"""Shahaf et al. (2019, 2023) photocenter-mass-ratio triage for compact remnants vs hierarchical triples.

Computes exact Gaia G-band photocenter dilution curves:
  - Single main-sequence companion: f_phot,MS(q; M_1, M_G1)
  - Equal-mass hierarchical inner binary of two MS stars (M_2/2 each, minimizing
    total companion luminosity due to convexity of the M-L relation):
        f_phot,triple^max(q; M_1, M_G1) = |q - 2*l_MS(M_2/2)| / (q * (1 + 2*l_MS(M_2/2)))

Assigns each system to Shahaf Class I / II / III strictly from posterior samples:
  - Class III ("Triple-Proof Compact Candidate"): P(f_phot > f_phot,triple^max) >= 0.70
  - Class II  ("Single-MS Excluded; Inner Binary Possible"): P(f_phot > f_phot,MS) >= 0.70
  - Class I   ("Compatible with Single Main-Sequence Companion")
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Empirical Pecaut & Mamajek (2013/2024) + Mann et al. (2019) MS mass -> M_G relation
_MASS_GRID = np.array(
    [0.08, 0.09, 0.11, 0.15, 0.21, 0.30, 0.40, 0.51, 0.61, 0.72, 0.86, 1.02, 1.22, 1.48, 1.85, 2.30, 3.00],
    dtype=np.float64,
)
_MG_GRID = np.array(
    [15.5, 14.5, 13.5, 12.5, 11.5, 10.5, 9.5, 8.5, 7.5, 6.5, 5.5, 4.5, 3.5, 2.5, 1.5, 0.5, -0.5],
    dtype=np.float64,
)


def ms_absolute_g_mag(mass_msun: float | np.ndarray) -> np.ndarray:
    """Interpolate Gaia absolute G magnitude M_G for a main-sequence star of mass m [M_sun]."""
    m = np.asarray(mass_msun, dtype=np.float64)
    # Substellar (<0.075 M_sun) is effectively dark in Gaia G (M_G >= 22)
    mg = np.interp(np.clip(m, _MASS_GRID[0], _MASS_GRID[-1]), _MASS_GRID, _MG_GRID)
    return np.where(m < 0.075, 24.0, mg)


def flux_ratio_ms(mg_primary: float, mass_secondary_msun: float | np.ndarray) -> np.ndarray:
    """Gaia G-band flux ratio l = F_2 / F_1 of a single MS star of mass m2 relative to primary M_G1."""
    mg2 = ms_absolute_g_mag(mass_secondary_msun)
    return np.power(10.0, -0.4 * (mg2 - mg_primary))


def f_phot_single_ms(q: float | np.ndarray, m1_msun: float, mg_primary: float | None = None) -> np.ndarray:
    """Expected photocenter ratio f_phot = a_0 / a_1 for a single MS companion of mass q * M_1."""
    q_arr = np.maximum(np.asarray(q, dtype=np.float64), 1e-5)
    mg1 = float(ms_absolute_g_mag(m1_msun)) if mg_primary is None else float(mg_primary)
    ell = flux_ratio_ms(mg1, q_arr * m1_msun)
    return np.abs(q_arr - ell) / (q_arr * (1.0 + ell))


def f_phot_triple_max(q: float | np.ndarray, m1_msun: float, mg_primary: float | None = None) -> np.ndarray:
    """Maximum achievable f_phot = a_0 / a_1 for a tight inner binary of two MS stars (M_2/2 each).

    Because L(M) is strictly convex on the main sequence, splitting M_2 into two equal-mass
    stars (M_2/2 + M_2/2) minimizes their combined optical flux l_pair = 2 * l_MS(M_2/2),
    producing the highest (most 'dark-looking') f_phot possible for a non-compact triple.
    """
    q_arr = np.maximum(np.asarray(q, dtype=np.float64), 1e-5)
    mg1 = float(ms_absolute_g_mag(m1_msun)) if mg_primary is None else float(mg_primary)
    ell_pair = 2.0 * flux_ratio_ms(mg1, 0.5 * q_arr * m1_msun)
    return np.abs(q_arr - ell_pair) / (q_arr * (1.0 + ell_pair))


def evaluate_shahaf_triage(
    m1_msun: float,
    mg_primary: float,
    m2_msun_samples: np.ndarray,
    f_phot_samples: np.ndarray,
) -> dict[str, Any]:
    """Compute Shahaf Class I / II / III posterior probabilities from MCMC draws."""
    m2 = np.asarray(m2_msun_samples, dtype=np.float64)
    fp = np.asarray(f_phot_samples, dtype=np.float64)
    q = np.maximum(m2 / max(m1_msun, 0.1), 1e-4)

    fp_ms = f_phot_single_ms(q, m1_msun, mg_primary=mg_primary)
    fp_tr = f_phot_triple_max(q, m1_msun, mg_primary=mg_primary)

    # Only meaningful as a compact-vs-MS test when companion is stellar-mass (M2 >= 0.40 M_sun);
    # substellar/low-mass M-dwarfs naturally have f_phot ~ 1 because they are intrinsically dim.
    is_massive = m2 >= 0.40
    p_above_ms = float(np.mean(fp > fp_ms))
    p_above_triple = float(np.mean(fp > fp_tr))
    # Margin above triple ceiling at median q
    q_med = float(np.median(q))
    fp_med = float(np.median(fp))
    fp_ms_med = float(f_phot_single_ms(q_med, m1_msun, mg_primary=mg_primary))
    fp_tr_med = float(f_phot_triple_max(q_med, m1_msun, mg_primary=mg_primary))

    if float(np.mean(is_massive)) < 0.50:
        shahaf_class = "Substellar / Low-Mass Regime"
        shahaf_code = "LOW_MASS"
    elif p_above_triple >= 0.70 and fp_med > fp_tr_med:
        shahaf_class = "Class III (Exceeds MS Inner-Binary Ceiling)"
        shahaf_code = "CLASS_III"
    elif p_above_ms >= 0.70 and fp_med > fp_ms_med:
        shahaf_class = "Class II (Excludes Single MS; Inner Binary Possible)"
        shahaf_code = "CLASS_II"
    else:
        shahaf_class = "Class I (Compatible with Single MS Companion)"
        shahaf_code = "CLASS_I"

    return {
        "shahaf_code": shahaf_code,
        "shahaf_class": shahaf_class,
        "q_median": round(q_med, 4),
        "f_phot_median": round(fp_med, 4),
        "f_phot_single_ms_at_q": round(fp_ms_med, 4),
        "f_phot_triple_max_at_q": round(fp_tr_med, 4),
        "p_above_single_ms": round(p_above_ms, 4),
        "p_above_triple_max": round(p_above_triple, 4),
        "mg_primary_used": round(float(mg_primary), 3),
    }
