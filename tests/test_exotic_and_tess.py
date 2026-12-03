from __future__ import annotations

import math

from star_finder.exotic_hunt import spectroscopic_mass_function_msun
from star_finder.physics.kepler import solve_dark_companion_mass
from star_finder.tess_check import compute_conjunction_btjds


def test_spectroscopic_mass_function_matches_solar_twin_orbit() -> None:
    # A 1 Msun + 1 Msun circular edge-on binary at P=365.25d has a=2^(1/3) AU,
    # K1 = 0.5 * (2*pi*a/P) = 0.5 * 29.785 * 2^(1/3) = 18.763 km/s -> f(M) = 1^3 / (1+1)^2 = 0.25 Msun
    k1 = 0.5 * 29.7847 * (2.0 ** (1.0 / 3.0))
    fm = spectroscopic_mass_function_msun(365.25, k1, 0.0)
    assert math.isclose(fm, 0.25, rel_tol=2e-3)
    m2 = solve_dark_companion_mass(fm, 1.0)
    assert math.isclose(m2, 1.0, rel_tol=2e-3)


def test_compute_conjunction_btjds_returns_periodic_transits() -> None:
    c_inf, c_sup = compute_conjunction_btjds(
        p_days=100.0,
        ecc=0.0,
        tp_yr_rel_2017_5=0.0,
        omega_rad=0.0,
        btjd_min=1000.0,
        btjd_max=1350.0,
    )
    assert len(c_inf) >= 3
    assert len(c_sup) >= 3
    # Consecutive inferior conjunctions separated by exactly P=100.0 days
    assert math.isclose(c_inf[1] - c_inf[0], 100.0, abs_tol=1e-4)
    # Circular orbit: superior conjunction is exactly P/2 = 50 days after inferior conjunction
    diffs = [abs(b - a) for a in c_inf for b in c_sup]
    assert min(diffs) == 50.0 or math.isclose(min(diffs), 50.0, abs_tol=1e-4)
