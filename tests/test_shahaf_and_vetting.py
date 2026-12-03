"""Unit tests for v4.0 anti-impostor vetting: Shahaf triple-triage, 5" neighbor veto,
extinction-aware host masses, and H1-vs-H_acc closed-orbit enforcement."""

from __future__ import annotations

import math
import numpy as np

from star_finder.io.host_mass import estimate_host_mass_from_gaia
from star_finder.physics.astrometry import design_matrix_5param
from star_finder.physics.kepler import JULIAN_YEAR_DAYS, campbell_to_thiele_innes, solve_kepler
from star_finder.physics.shahaf import (
    evaluate_shahaf_triage,
    f_phot_single_ms,
    f_phot_triple_max,
)
from star_finder.schemas import CandidateClass, EpochData, SourceMetadata
from star_finder.vetting.harness import HarnessConfig, VettingHarness
from star_finder.vetting.neighbors import evaluate_neighbor_contamination


def test_shahaf_curves_and_class_iii_vs_inner_binary() -> None:
    # Equal-mass single MS twin (q=1) must have f_phot == 0 (exact photocenter cancellation)
    assert float(f_phot_single_ms(1.0, 1.0)) < 0.02

    # For M1 = 1.0 Msun (M_G ~ 4.6) and M2 = 1.5 Msun (q = 1.5):
    # Inner binary of two 0.75 Msun K-dwarfs has f_phot_triple_max ~ 0.50-0.58
    fp_tr = float(f_phot_triple_max(1.5, 1.0, mg_primary=4.6))
    fp_ms = float(f_phot_single_ms(1.5, 1.0, mg_primary=4.6))
    assert 0.35 < fp_tr < 0.70
    assert fp_tr > fp_ms

    # Dark 1.55 Msun neutron star at f_phot ~ 0.92 -> CLASS_III!
    rng = np.random.default_rng(1)
    m2_ns = rng.normal(1.55, 0.12, size=1000)
    fp_ns = np.clip(rng.normal(0.92, 0.05, size=1000), 0.05, 1.0)
    res_ns = evaluate_shahaf_triage(1.0, 4.6, m2_ns, fp_ns)
    assert res_ns["shahaf_code"] == "CLASS_III"
    assert res_ns["p_above_triple_max"] > 0.90

    # Inner K-dwarf pair at f_phot ~ 0.45 -> NOT CLASS_III
    fp_pair = np.clip(rng.normal(0.45, 0.04, size=1000), 0.05, 1.0)
    res_pair = evaluate_shahaf_triage(1.0, 4.6, m2_ns, fp_pair)
    assert res_pair["shahaf_code"] != "CLASS_III"


def test_neighbor_contamination_veto() -> None:
    # Clean field
    clean = evaluate_neighbor_contamination("100", 120.0, 30.0, 12.0, [
        {"source_id": "100", "ra_deg": 120.0, "dec_deg": 30.0, "g_mag": 12.0},
        {"source_id": "200", "ra_deg": 120.002, "dec_deg": 30.002, "g_mag": 18.0},
    ])
    assert clean["passed"] is True
    assert clean["status"] == "CLEAN"

    # Neighbor 1.5" away with dG = +2.5 mag (inside 2.1" AC window) -> CONTAMINATED
    bad = evaluate_neighbor_contamination("100", 120.0, 30.0, 12.0, [
        {"source_id": "100", "ra_deg": 120.0, "dec_deg": 30.0, "g_mag": 12.0},
        {"source_id": "201", "ra_deg": 120.0, "dec_deg": 30.0 + 1.5 / 3600.0, "g_mag": 14.5},
    ])
    assert bad["passed"] is False
    assert bad["status"] == "CONTAMINATED"


def test_extinction_aware_host_mass() -> None:
    # Unreddened solar twin: G=9.6, plx=10 mas -> M_G = 4.6 -> ~1.0 Msun
    h0 = estimate_host_mass_from_gaia(9.6, 10.0, 0.82, 0.02)
    assert 0.95 <= h0.mass_msun <= 1.08

    # Heavily reddened F-star: G=11.0, plx=5 mas -> M_G=4.5, but A_G=1.0 -> M_G,0=3.5 -> ~1.22 Msun!
    h_red = estimate_host_mass_from_gaia(11.0, 5.0, 1.15, 0.02, ag_gspphot=1.0, ebpminrp_gspphot=0.45)
    assert h_red.mass_msun > 1.15

    # FLAME mass override
    h_fl = estimate_host_mass_from_gaia(11.0, 5.0, 1.15, 0.02, mass_flame=1.34, logg_gspphot=3.8)
    assert abs(h_fl.mass_msun - 1.34) < 1e-3
    assert h_fl.evolutionary_stage == "SUBGIANT"


def test_closed_orbit_gate_demotes_wide_parabolic_arc_to_accelerator() -> None:
    """A 35-year wide binary parabolic arc must NOT be classified as a closed EXOPLANET_CANDIDATE."""
    rng = np.random.default_rng(99)
    t = np.sort(rng.uniform(-2.7, 2.7, size=65))
    psi = rng.uniform(0.0, 2.0 * np.pi, size=65)
    pi_al = np.sin(2.0 * np.pi * t + 0.5)
    sigma = np.full(65, 0.05)

    # Pure quadratic acceleration (35-yr wide stellar binary arc!)
    d_ra = 0.09 * (t ** 2)
    d_dec = -0.06 * (t ** 2)
    y = design_matrix_5param(t, psi, pi_al) @ np.array([0.0, 0.0, 0.0, 0.2, -0.2]) + d_ra * np.sin(psi) + d_dec * np.cos(psi) + rng.normal(0.0, sigma)

    ep = EpochData(
        source_id="SIM_WIDE_ARC",
        obs_time_tcb_yr=t.tolist(),
        centroid_pos_al_mas=y.tolist(),
        centroid_pos_error_al_mas=sigma.tolist(),
        scan_pos_angle_rad=psi.tolist(),
        parallax_factor_al=pi_al.tolist(),
    )
    meta = SourceMetadata(
        source_id="SIM_WIDE_ARC",
        parallax_mas=40.0,
        parallax_error_mas=0.03,
        phot_g_mean_mag=11.0,
        bp_rp=2.2,
        host_mass_msun=0.45,
        host_mass_err_msun=0.04,
    )
    cfg = HarnessConfig(n_periodogram_grid=180, n_permutations=60, try_two_planet=False, min_delta_bic_vs_accel=15.0)
    dossier, _ = VettingHarness(cfg).screen_source(ep, meta)
    assert dossier.classification != CandidateClass.EXOPLANET_CANDIDATE
    assert dossier.classification != CandidateClass.BROWN_DWARF_CANDIDATE
