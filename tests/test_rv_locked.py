"""Unit tests for Wedge 1 (RV-locked exoplanet 3D mass recovery + null FPR)
and Wedge 2 (NssTwoBodyOrbit 2nd-companion residual recovery)."""

from __future__ import annotations

import math
import numpy as np

from star_finder.nss_residual_hunt import search_second_companion_residual
from star_finder.physics.astrometry import design_matrix_5param
from star_finder.physics.kepler import (
    JULIAN_YEAR_DAYS,
    M_SUN_PER_M_JUP,
    campbell_to_thiele_innes,
    predicted_rv_semiamplitude_kms,
    solve_kepler,
)
from star_finder.rv_locked_exoplanets import fit_rv_locked_astrometry, map_source_id_to_dr4_region
from star_finder.schemas import EpochData, SourceMetadata


def test_o1_healpix_source_id_to_dr4_region_mapper() -> None:
    regions = {"0031", "0120", "7001310", "411", "1320"}
    assert map_source_id_to_dr4_region(121928387753553152, regions) == "0031"
    assert map_source_id_to_dr4_region(4051628330348563840, regions) == "7001310"
    assert map_source_id_to_dr4_region(2518407610777517312, regions) == "411"


def test_rv_locked_recovers_2_5_mjup_planet_and_rejects_nulls() -> None:
    rng = np.random.default_rng(2026)
    p_days = 520.0
    p_yr = p_days / JULIAN_YEAR_DAYS
    ecc = 0.22
    tp_yr = 0.30
    inc_true = 42.0
    om_deg = 70.0
    Om_deg = 135.0
    plx = 35.0  # 28.6 pc nearby star
    m1 = 0.90
    m2_true_mjup = 2.5
    m2_true_msun = m2_true_mjup / M_SUN_PER_M_JUP

    a_tot_au = ((p_yr ** 2) * (m1 + m2_true_msun)) ** (1.0 / 3.0)
    a1_mas = a_tot_au * (m2_true_msun / (m1 + m2_true_msun)) * plx
    k1_kms = predicted_rv_semiamplitude_kms(a1_mas, plx, p_days, ecc, math.radians(inc_true))

    t_ast = np.sort(rng.uniform(-2.6, 2.6, size=72))
    psi = rng.uniform(0.0, 2.0 * np.pi, size=72)
    pi_al = np.sin(2.0 * np.pi * t_ast + 0.2)
    s_ast = np.full(72, 0.04)

    A, B, F, G = campbell_to_thiele_innes(a1_mas, math.radians(inc_true), math.radians(om_deg), math.radians(Om_deg))
    M = (2.0 * np.pi / p_yr) * (t_ast - tp_yr)
    E = solve_kepler(M, ecc)
    w_orb = (B * (np.cos(E) - ecc) + G * math.sqrt(1 - ecc**2) * np.sin(E)) * np.sin(psi) + (
        A * (np.cos(E) - ecc) + F * math.sqrt(1 - ecc**2) * np.sin(E)
    ) * np.cos(psi)
    x5 = design_matrix_5param(t_ast, psi, pi_al)
    y_ast = x5 @ np.array([0.1, -0.1, 0.0, 0.3, -0.2]) + w_orb + rng.normal(0.0, s_ast)

    ep = EpochData(
        source_id="SIM_RV_PLANET",
        obs_time_tcb_yr=t_ast.tolist(),
        centroid_pos_al_mas=y_ast.tolist(),
        centroid_pos_error_al_mas=s_ast.tolist(),
        scan_pos_angle_rad=psi.tolist(),
        parallax_factor_al=pi_al.tolist(),
    )
    meta = SourceMetadata(
        source_id="SIM_RV_PLANET",
        parallax_mas=plx,
        parallax_error_mas=0.02,
        host_mass_msun=m1,
        host_mass_err_msun=0.05,
    )
    ephem = {
        "period_days": p_days,
        "ecc": ecc,
        "tp_yr": tp_yr,
        "omega_deg": om_deg,
        "k1_kms": k1_kms,
        "k1_err_kms": 0.04 * k1_kms,
        "host_mass_msun": m1,
        "host_mass_err_msun": 0.05,
    }
    res = fit_rv_locked_astrometry(ep, meta, ephem, n_walkers=24, n_steps=600, n_burn=200, n_permutations=80, seed=12)
    assert res["detected"] is True
    assert res["delta_bic_vs_h0"] >= 15.0
    assert abs(res["inclination_deg"]["median"] - inc_true) < 12.0
    assert abs(res["m2_true_mjup"]["median"] - m2_true_mjup) < 0.8

    # Pure single-star null locked to the same RV ephemeris must NOT trigger detection!
    y_null = x5 @ np.array([0.1, -0.1, 0.0, 0.3, -0.2]) + rng.normal(0.0, s_ast)
    ep_null = EpochData(
        source_id="SIM_RV_NULL",
        obs_time_tcb_yr=t_ast.tolist(),
        centroid_pos_al_mas=y_null.tolist(),
        centroid_pos_error_al_mas=s_ast.tolist(),
        scan_pos_angle_rad=psi.tolist(),
        parallax_factor_al=pi_al.tolist(),
    )
    res_null = fit_rv_locked_astrometry(ep_null, meta, ephem, n_walkers=20, n_steps=400, n_burn=150, n_permutations=80, seed=13)
    assert res_null["detected"] is False


def test_nss_residual_hunt_recovers_second_companion() -> None:
    rng = np.random.default_rng(404)
    t_ast = np.sort(rng.uniform(-2.6, 2.6, size=80))
    psi = rng.uniform(0.0, 2.0 * np.pi, size=80)
    pi_al = np.sin(2.0 * np.pi * t_ast + 0.1)
    s_ast = np.full(80, 0.04)

    def _w(p_d: float, e: float, tp: float, a0: float, inc: float, om: float, Om: float) -> np.ndarray:
        py = p_d / JULIAN_YEAR_DAYS
        A, B, F, G = campbell_to_thiele_innes(a0, math.radians(inc), math.radians(om), math.radians(Om))
        E = solve_kepler((2.0 * np.pi / py) * (t_ast - tp), e)
        return (B * (np.cos(E) - e) + G * math.sqrt(1 - e**2) * np.sin(E)) * np.sin(psi) + (
            A * (np.cos(E) - e) + F * math.sqrt(1 - e**2) * np.sin(E)
        ) * np.cos(psi)

    # Orbit 1 (known DPAC orbit: 180 d, 1.2 mas) + hidden Orbit 2 (760 d, 0.35 mas outer planet!)
    y_ast = (
        design_matrix_5param(t_ast, psi, pi_al) @ np.array([0.0, 0.0, 0.0, 0.2, -0.2])
        + _w(180.0, 0.15, 0.1, 1.2, 65.0, 40.0, 100.0)
        + _w(760.0, 0.10, 0.4, 0.35, 55.0, 120.0, 210.0)
        + rng.normal(0.0, s_ast)
    )
    ep = EpochData(
        source_id="SIM_2COMP",
        obs_time_tcb_yr=t_ast.tolist(),
        centroid_pos_al_mas=y_ast.tolist(),
        centroid_pos_error_al_mas=s_ast.tolist(),
        scan_pos_angle_rad=psi.tolist(),
        parallax_factor_al=pi_al.tolist(),
    )
    meta = SourceMetadata(source_id="SIM_2COMP", parallax_mas=25.0, parallax_error_mas=0.02, host_mass_msun=0.8, host_mass_err_msun=0.05)
    res = search_second_companion_residual(
        ep, meta, {"period_days": 180.0, "eccentricity": 0.15, "t_periastron_days": 0.1 * JULIAN_YEAR_DAYS},
        n_permutations=120, seed=9,
    )
    assert res["detected"] is True
    assert abs(res["orbit2_period_days"] - 760.0) < 40.0
