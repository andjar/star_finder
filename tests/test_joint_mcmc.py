from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from star_finder.models.joint_mcmc import (
    GAIA_RVS_REF_DAYS_J2017_5,
    _rv_unit_curve,
    run_simultaneous_joint_mcmc,
)
from star_finder.physics.astrometry import design_matrix_5param
from star_finder.physics.kepler import (
    JULIAN_YEAR_DAYS,
    campbell_to_thiele_innes,
    predicted_rv_semiamplitude_kms,
    solve_kepler,
)
from star_finder.schemas import EpochData, SourceMetadata


def test_simultaneous_joint_mcmc_recovers_true_3d_orbit_and_breaks_node_flip(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    p_true_days = 260.0
    p_yr = p_true_days / JULIAN_YEAR_DAYS
    e_true = 0.25
    tp_yr = 0.22
    a0_true = 0.85  # mas
    inc_deg = 65.0
    om_deg = 42.0
    Om_deg = 120.0
    plx = 3.0
    m1 = 1.0

    k1_true = predicted_rv_semiamplitude_kms(a0_true, plx, p_true_days, e_true, math.radians(inc_deg))
    A, B, F, G = campbell_to_thiele_innes(a0_true, math.radians(inc_deg), math.radians(om_deg), math.radians(Om_deg))

    t_ast = np.sort(rng.uniform(-2.6, 2.6, size=65))
    psi = rng.uniform(0.0, 2.0 * np.pi, size=65)
    pi_al = np.sin(2.0 * np.pi * t_ast + 0.4)
    s_ast = np.full(65, 0.05)

    M = (2.0 * np.pi / p_yr) * (t_ast - tp_yr)
    E = solve_kepler(M, e_true)
    X = np.cos(E) - e_true
    Y = math.sqrt(1.0 - e_true**2) * np.sin(E)
    w_orb = (B * X + G * Y) * np.sin(psi) + (A * X + F * Y) * np.cos(psi)
    x5 = design_matrix_5param(t_ast, psi, pi_al)
    y_ast = x5 @ np.array([0.2, -0.3, plx, 5.0, -4.0]) + w_orb + rng.normal(0.0, s_ast)

    # Generate independent RVS observations with the TRUE omega_1 = 42 deg
    t_rv = np.sort(rng.uniform(-2.5, 2.5, size=24))
    u_rv = _rv_unit_curve(t_rv, p_yr, e_true, tp_yr, math.radians(om_deg))
    s_rv = np.full(24, 1.2)
    y_rv = -15.0 + k1_true * u_rv + rng.normal(0.0, s_rv)

    rvs_df = pd.DataFrame({
        "obs_time_rv": t_rv * JULIAN_YEAR_DAYS + GAIA_RVS_REF_DAYS_J2017_5,
        "radial_velocity": y_rv,
        "radial_velocity_error": s_rv,
        "outlier_status": np.zeros(24, dtype=int),
        "rv_outlier_probability": np.zeros(24),
        "rv_validity_flag": np.ones(24, dtype=bool),
    })

    epochs = EpochData(
        source_id="SIM_JOINT_001",
        obs_time_tcb_yr=t_ast.tolist(),
        centroid_pos_al_mas=y_ast.tolist(),
        centroid_pos_error_al_mas=s_ast.tolist(),
        scan_pos_angle_rad=psi.tolist(),
        parallax_factor_al=pi_al.tolist(),
    )
    meta = SourceMetadata(
        source_id="SIM_JOINT_001",
        parallax_mas=plx,
        parallax_error_mas=0.02,
        host_mass_msun=m1,
        host_mass_err_msun=0.05,
    )
    # Intentionally seed with the 180-deg FLIPPED astrometric node (om + 180, Om + 180)
    # to prove joint MCMC uniquely breaks the astrometric node degeneracy using RVS!
    init_comp = {
        "period_days": p_true_days * 1.004,
        "eccentricity": e_true,
        "tp_yr": tp_yr,
        "a0_mas": a0_true,
        "inclination_deg": inc_deg,
        "omega_deg": (om_deg + 180.0) % 360.0,
        "big_omega_deg": (Om_deg + 180.0) % 360.0,
    }
    res = run_simultaneous_joint_mcmc(
        epochs=epochs,
        metadata=meta,
        init_comp=init_comp,
        rvs_df=rvs_df,
        k1_rv_init=k1_true,
        n_walkers=24,
        n_steps=450,
        n_burn=150,
        seed=7,
        figure_path=tmp_path / "joint_fig.png",
        corner_path=tmp_path / "joint_corner.png",
    )
    assert (tmp_path / "joint_fig.png").exists()
    assert (tmp_path / "joint_corner.png").exists()
    assert abs(res["period_days"]["median"] - p_true_days) < 3.0
    assert abs(res["inclination_deg"]["median"] - inc_deg) < 6.0
    assert abs(res["k1_rv_kms"]["median"] - k1_true) < 2.0
    # Verify node flip was uniquely broken back to ~42 deg (NOT 222 deg!)
    om_diff = abs(((res["omega_deg"]["median"] - om_deg + 180.0) % 360.0) - 180.0)
    assert om_diff < 20.0, f"Failed to break 180-deg node flip: got omega={res['omega_deg']['median']}"
    # Un-diluted dark companion: f_phot = a0/a1 must satisfy physical bound <= 1.0 and be near 1.0
    assert 0.80 <= res["dilution_a0_over_a1"]["median"] <= 1.0
    assert res["dilution_a0_over_a1"]["p95"] <= 1.0
    assert not res["ast_rv_tension"]
    assert res["posterior_probabilities"]["p_dark_fphot_ge_070"] >= 0.70


def test_joint_mcmc_flags_astrometry_rv_tension_and_enforces_fphot_le_1() -> None:
    """When astrometric wobble artificially overshoots RV (e.g. unresolved triple),
    the physical fit MUST stay <= 1.0 AND explicitly raise ast_rv_tension=True!"""
    rng = np.random.default_rng(77)
    p_true_days = 320.0
    p_yr = p_true_days / JULIAN_YEAR_DAYS
    e_true = 0.20
    tp_yr = 0.15
    inc_deg = 60.0
    om_deg = 80.0
    Om_deg = 150.0
    plx = 3.0
    m1 = 1.0

    # True primary barycentric orbit a1 = 0.80 mas, but inject 1.85x larger astrometric wobble!
    a1_true = 0.80
    a0_injected = 1.85 * a1_true
    k1_true = predicted_rv_semiamplitude_kms(a1_true, plx, p_true_days, e_true, math.radians(inc_deg))
    A, B, F, G = campbell_to_thiele_innes(a0_injected, math.radians(inc_deg), math.radians(om_deg), math.radians(Om_deg))

    t_ast = np.sort(rng.uniform(-2.6, 2.6, size=70))
    psi = rng.uniform(0.0, 2.0 * np.pi, size=70)
    pi_al = np.sin(2.0 * np.pi * t_ast + 0.3)
    s_ast = np.full(70, 0.04)

    M = (2.0 * np.pi / p_yr) * (t_ast - tp_yr)
    E = solve_kepler(M, e_true)
    X = np.cos(E) - e_true
    Y = math.sqrt(1.0 - e_true**2) * np.sin(E)
    w_orb = (B * X + G * Y) * np.sin(psi) + (A * X + F * Y) * np.cos(psi)
    x5 = design_matrix_5param(t_ast, psi, pi_al)
    y_ast = x5 @ np.array([0.1, -0.2, 0.0, 1.0, -1.0]) + w_orb + rng.normal(0.0, s_ast)

    t_rv = np.sort(rng.uniform(-2.5, 2.5, size=26))
    u_rv = _rv_unit_curve(t_rv, p_yr, e_true, tp_yr, math.radians(om_deg))
    s_rv = np.full(26, 0.8)
    y_rv = 12.0 + k1_true * u_rv + rng.normal(0.0, s_rv)

    rvs_df = pd.DataFrame({
        "obs_time_rv": t_rv * JULIAN_YEAR_DAYS + GAIA_RVS_REF_DAYS_J2017_5,
        "radial_velocity": y_rv,
        "radial_velocity_error": s_rv,
        "outlier_status": np.zeros(26, dtype=int),
        "rv_outlier_probability": np.zeros(26),
        "rv_validity_flag": np.ones(26, dtype=bool),
    })
    epochs = EpochData(
        source_id="SIM_TENSION_001",
        obs_time_tcb_yr=t_ast.tolist(),
        centroid_pos_al_mas=y_ast.tolist(),
        centroid_pos_error_al_mas=s_ast.tolist(),
        scan_pos_angle_rad=psi.tolist(),
        parallax_factor_al=pi_al.tolist(),
    )
    meta = SourceMetadata(
        source_id="SIM_TENSION_001",
        parallax_mas=plx,
        parallax_error_mas=0.02,
        host_mass_msun=m1,
        host_mass_err_msun=0.05,
    )
    init_comp = {
        "period_days": p_true_days,
        "eccentricity": e_true,
        "tp_yr": tp_yr,
        "a0_mas": a0_injected,
        "inclination_deg": inc_deg,
        "omega_deg": om_deg,
        "big_omega_deg": Om_deg,
    }
    res = run_simultaneous_joint_mcmc(
        epochs=epochs,
        metadata=meta,
        init_comp=init_comp,
        rvs_df=rvs_df,
        k1_rv_init=k1_true,
        n_walkers=28,
        n_steps=500,
        n_burn=180,
        seed=11,
    )
    assert res["dilution_a0_over_a1"]["p95"] <= 1.0
    assert res["unconstrained_a0_over_a1"] > 1.35
    assert res["ast_rv_tension"] is True
    assert "Tension" in res["posterior_probabilities"]["probabilistic_class"] or "Unconverged" in res["posterior_probabilities"]["probabilistic_class"]


def test_joint_mcmc_recovers_high_eccentricity_orbit() -> None:
    """High-eccentricity (e = 0.72) orbits must be recovered without clipping or under-coverage."""
    rng = np.random.default_rng(314)
    p_true_days = 410.0
    p_yr = p_true_days / JULIAN_YEAR_DAYS
    e_true = 0.72
    tp_yr = 0.35
    a0_true = 0.95
    inc_deg = 58.0
    om_deg = 115.0
    Om_deg = 210.0
    plx = 2.8
    m1 = 1.05

    k1_true = predicted_rv_semiamplitude_kms(a0_true, plx, p_true_days, e_true, math.radians(inc_deg))
    A, B, F, G = campbell_to_thiele_innes(a0_true, math.radians(inc_deg), math.radians(om_deg), math.radians(Om_deg))

    t_ast = np.sort(rng.uniform(-2.6, 2.6, size=75))
    psi = rng.uniform(0.0, 2.0 * np.pi, size=75)
    pi_al = np.sin(2.0 * np.pi * t_ast + 0.1)
    s_ast = np.full(75, 0.05)

    M = (2.0 * np.pi / p_yr) * (t_ast - tp_yr)
    E = solve_kepler(M, e_true)
    X = np.cos(E) - e_true
    Y = math.sqrt(1.0 - e_true**2) * np.sin(E)
    w_orb = (B * X + G * Y) * np.sin(psi) + (A * X + F * Y) * np.cos(psi)
    x5 = design_matrix_5param(t_ast, psi, pi_al)
    y_ast = x5 @ np.array([0.0, 0.0, 0.0, 0.5, -0.5]) + w_orb + rng.normal(0.0, s_ast)

    t_rv = np.sort(rng.uniform(-2.5, 2.5, size=28))
    u_rv = _rv_unit_curve(t_rv, p_yr, e_true, tp_yr, math.radians(om_deg))
    s_rv = np.full(28, 1.0)
    y_rv = -5.0 + k1_true * u_rv + rng.normal(0.0, s_rv)

    rvs_df = pd.DataFrame({
        "obs_time_rv": t_rv * JULIAN_YEAR_DAYS + GAIA_RVS_REF_DAYS_J2017_5,
        "radial_velocity": y_rv,
        "radial_velocity_error": s_rv,
        "outlier_status": np.zeros(28, dtype=int),
        "rv_outlier_probability": np.zeros(28),
        "rv_validity_flag": np.ones(28, dtype=bool),
    })
    epochs = EpochData(
        source_id="SIM_HIGHE_001",
        obs_time_tcb_yr=t_ast.tolist(),
        centroid_pos_al_mas=y_ast.tolist(),
        centroid_pos_error_al_mas=s_ast.tolist(),
        scan_pos_angle_rad=psi.tolist(),
        parallax_factor_al=pi_al.tolist(),
    )
    meta = SourceMetadata(
        source_id="SIM_HIGHE_001",
        parallax_mas=plx,
        parallax_error_mas=0.02,
        host_mass_msun=m1,
        host_mass_err_msun=0.05,
    )
    init_comp = {
        "period_days": p_true_days * 1.005,
        "eccentricity": 0.68,
        "tp_yr": tp_yr,
        "a0_mas": a0_true,
        "inclination_deg": inc_deg,
        "omega_deg": om_deg,
        "big_omega_deg": Om_deg,
    }
    res = run_simultaneous_joint_mcmc(
        epochs=epochs,
        metadata=meta,
        init_comp=init_comp,
        rvs_df=rvs_df,
        k1_rv_init=k1_true,
        n_walkers=28,
        n_steps=650,
        n_burn=250,
        seed=21,
    )
    assert abs(res["eccentricity"]["median"] - e_true) < 0.08
    assert abs(res["period_days"]["median"] - p_true_days) < 5.0
    assert res["dilution_a0_over_a1"]["p95"] <= 1.0
