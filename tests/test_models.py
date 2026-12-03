"""Unit tests for multi-hypothesis model competition (H0, H1, H2, H_scan, outlier resistance)."""

from __future__ import annotations

import numpy as np

from star_finder.models.fitter import run_model_competition
from star_finder.sim.gaia_sim import simulate_target


def test_h0_wins_on_clean_null() -> None:
    rng = np.random.default_rng(101)
    target = simulate_target("null_clean", "TEST_NULL", rng)
    comp, _, _ = run_model_competition(target.epochs, target.metadata)
    assert comp.best_model_name == "H0_single"
    assert comp.delta_bic_h1_vs_h0 < 10.0


def test_h1_recovers_exoplanet_period_and_mass() -> None:
    rng = np.random.default_rng(202)
    target = simulate_target("exoplanet_1p", "TEST_1P", rng)
    comp, _, _ = run_model_competition(target.epochs, target.metadata)
    c0 = comp.h1_kepler.components[0]
    true_p = target.truth_params["period_days"]
    true_m = target.truth_params["m2_mjup"]

    assert comp.delta_bic_h1_vs_h0 > 40.0
    assert abs(c0.period_days - true_p) / true_p < 0.05
    assert abs((c0.m2_min_mjup or 0.0) - true_m) / true_m < 0.20


def test_h_scan_beats_h1_on_scan_angle_impostor() -> None:
    rng = np.random.default_rng(303)
    target = simulate_target("impostor_scan_harmonic", "TEST_SCAN", rng)
    comp, _, _ = run_model_competition(target.epochs, target.metadata)
    assert comp.best_model_name == "H_scan"
    assert comp.delta_bic_h1_vs_h_scan < 0.0


def test_student_t_rejects_isolated_ccd_outliers() -> None:
    rng = np.random.default_rng(404)
    target = simulate_target("null_ccd_outlier", "TEST_OUTLIER", rng)
    comp, _, _ = run_model_competition(target.epochs, target.metadata)
    # Even with two 20-30 sigma CCD glitches, Student-t BIC must NOT crown H1!
    assert comp.delta_bic_h1_vs_h0 < 15.0
