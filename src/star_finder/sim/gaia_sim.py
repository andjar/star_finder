"""Realistic 66-month Gaia DR4 epoch astrometry simulator with planets, compact objects, and impostors."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from star_finder.physics.astrometry import design_matrix_5param, kepler_thiele_innes_columns
from star_finder.physics.kepler import (
    JULIAN_YEAR_DAYS,
    M_JUP_PER_M_SUN,
    astrometric_signature_mas,
    campbell_to_thiele_innes,
    predicted_rv_semiamplitude_kms,
)
from star_finder.schemas import EpochData, SourceMetadata
from star_finder.vetting.astrophysics import expected_main_sequence_mg


@dataclass
class SimulatedTarget:
    """Simulated Gaia DR4 star with hidden ground truth for blind pipeline scoring."""

    metadata: SourceMetadata
    epochs: EpochData
    truth_archetype: str
    truth_is_discovery: bool
    truth_params: dict


def generate_gaia_dr4_cadence(
    rng: np.random.Generator,
    n_visibility_windows: int = 24,
    baseline_yr: float = 5.5,
    sigma_al_mas: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate realistic 66-month Gaia DR4 scanning-law transits (grouped visibility windows).

    Returns (t_yr, sigma_mas, scan_angle_rad, parallax_factor_al, fov).
    """
    t_list: list[float] = []
    psi_list: list[float] = []
    fov_list: list[int] = []

    # Gaia revisits a patch of sky ~4-5 times/yr with paired FoV transits separated by hours/days
    win_centers = np.sort(rng.uniform(-0.5 * baseline_yr, 0.5 * baseline_yr, size=n_visibility_windows))
    base_psi_phase = rng.uniform(0.0, 2.0 * np.pi)
    for w_idx, t_c in enumerate(win_centers):
        n_transits = int(rng.integers(2, 6))
        # Quasi-precessing scan angle across mission
        psi_win = (base_psi_phase + 2.0 * np.pi * (t_c / 0.52) + rng.normal(0.0, 0.45)) % (2.0 * np.pi) - np.pi
        for j in range(n_transits):
            dt = rng.uniform(-0.006, 0.006)
            t_list.append(float(t_c + dt))
            psi_list.append(float((psi_win + rng.normal(0.0, 0.04) + np.pi) % (2.0 * np.pi) - np.pi))
            fov_list.append(1 if (j % 2 == 0) else 2)

    order = np.argsort(t_list)
    t_yr = np.asarray(t_list, dtype=np.float64)[order]
    psi = np.asarray(psi_list, dtype=np.float64)[order]
    fov = np.asarray(fov_list, dtype=np.int64)[order]

    # Realistic along-scan parallax factor bounded in [-1, 1] with 1-year Earth orbital phase
    lam_sun = 2.0 * np.pi * t_yr + rng.uniform(0.0, 2.0 * np.pi)
    pi_al = np.sin(lam_sun) * np.sin(psi) + 0.7 * np.cos(lam_sun) * np.cos(psi)
    pi_al = np.clip(pi_al, -0.99, 0.99)

    sigma = sigma_al_mas * rng.uniform(0.85, 1.25, size=len(t_yr))
    return t_yr, sigma, psi, pi_al, fov


def _g_mag_from_ms(bp_rp: float, parallax_mas: float, overlum_mag: float = 0.0) -> float:
    mg = expected_main_sequence_mg(bp_rp) - overlum_mag
    return float(mg - 5.0 * math.log10(parallax_mas) + 10.0)


def simulate_target(
    archetype: str,
    source_id: str,
    rng: np.random.Generator,
) -> SimulatedTarget:
    """Generate one synthetic Gaia DR4 target of a specified astrophysical or impostor archetype."""
    # Base star properties per archetype
    if archetype in ("dormant_bh", "dormant_ns"):
        parallax = 2.0 if archetype == "dormant_bh" else 3.5
        bp_rp = 0.85 if archetype == "dormant_bh" else 1.10
        host_mass = 1.0 if archetype == "dormant_bh" else 0.85
        sigma_al = 0.12
    else:
        parallax = float(rng.uniform(35.0, 65.0))  # Nearby quiet M/K dwarf (15-28 pc)
        bp_rp = float(rng.uniform(1.55, 2.45))
        host_mass = float(rng.uniform(0.35, 0.65))
        sigma_al = 0.08

    t_yr, sigma, psi, pi_al, fov = generate_gaia_dr4_cadence(rng, n_visibility_windows=24, sigma_al_mas=sigma_al)
    x5 = design_matrix_5param(t_yr, psi, pi_al)
    # True 5-parameter single-star motion (mas, mas, mas, mas/yr, mas/yr)
    theta5 = np.array(
        [
            rng.normal(0.0, 0.3),
            rng.normal(0.0, 0.3),
            parallax,
            rng.normal(0.0, 40.0),
            rng.normal(0.0, 40.0),
        ]
    )
    y = x5 @ theta5 + rng.normal(0.0, sigma)

    overlum = float(rng.normal(0.0, 0.08))
    spurious_score = float(rng.uniform(0.0, 0.12))
    ipd_multi = float(rng.uniform(0.0, 2.0))
    ipd_harm = float(rng.uniform(0.0, 0.03))
    rv_amp: float | None = None
    rvs_nb = 15
    sb2_flag = False
    truth_params: dict = {}
    is_discovery = False

    if archetype == "null_clean":
        rv_amp = float(rng.uniform(0.2, 0.8))

    elif archetype == "null_ccd_outlier":
        # Inject 2 huge isolated CCD glitches (18-30 sigma)
        glitch_idx = rng.choice(len(y), size=2, replace=False)
        y[glitch_idx] += rng.choice([-1.0, 1.0], size=2) * rng.uniform(18.0, 30.0, size=2) * sigma[glitch_idx]
        rv_amp = float(rng.uniform(0.2, 0.8))
        truth_params = {"glitch_indices": glitch_idx.tolist()}

    elif archetype == "impostor_scan_harmonic":
        # Pure scan-angle systematic (k=2 harmonic from blended PSF / crowding)
        amp_c = float(rng.uniform(0.45, 0.85))
        amp_s = float(rng.uniform(0.45, 0.85))
        y += amp_c * np.cos(2.0 * psi) + amp_s * np.sin(2.0 * psi)
        spurious_score = float(rng.uniform(0.60, 0.95))
        ipd_harm = float(rng.uniform(0.18, 0.35))
        rv_amp = float(rng.uniform(0.3, 1.0))
        truth_params = {"scan_amp_cos2": amp_c, "scan_amp_sin2": amp_s}

    elif archetype == "impostor_twin_binary":
        # Blended near-equal-mass stellar binary (q=0.92, l=0.72) -> small photocenter wobble mimicking a planet!
        p_days = float(rng.uniform(420.0, 880.0))
        ecc = float(rng.uniform(0.05, 0.30))
        tp = float(rng.uniform(0.0, p_days / JULIAN_YEAR_DAYS))
        m2_star = 0.92 * host_mass
        a0 = astrometric_signature_mas(host_mass, m2_star, p_days, parallax, flux_ratio_l=0.72)
        inc = math.radians(float(rng.uniform(45.0, 75.0)))
        om, big_om = rng.uniform(0.0, 2.0 * math.pi), rng.uniform(0.0, math.pi)
        ti = np.array(campbell_to_thiele_innes(a0, inc, om, big_om))
        y += kepler_thiele_innes_columns(t_yr, psi, p_days / JULIAN_YEAR_DAYS, ecc, tp) @ ti
        overlum = 0.72  # Classic ~0.75 mag twin-binary photometric excess!
        rv_amp = float(rng.uniform(22.0, 38.0))  # Huge real stellar-binary RV swing!
        sb2_flag = True
        truth_params = {"period_days": p_days, "true_m2_msun": m2_star, "diluted_a0_mas": a0}

    elif archetype == "exoplanet_1p":
        is_discovery = True
        p_days = float(rng.uniform(430.0, 1150.0))
        # Avoid Gaia's 1-year alias window for clean test injection
        if abs(p_days - 365.25) < 40.0 or abs(p_days - 730.5) < 30.0:
            p_days += 85.0
        ecc = float(rng.uniform(0.05, 0.35))
        tp = float(rng.uniform(0.0, p_days / JULIAN_YEAR_DAYS))
        m2_mjup = float(rng.uniform(3.0, 7.5))
        m2_msun = m2_mjup * M_JUP_PER_M_SUN
        a0 = astrometric_signature_mas(host_mass, m2_msun, p_days, parallax, flux_ratio_l=0.0)
        inc = math.radians(float(rng.uniform(35.0, 78.0)))
        om, big_om = rng.uniform(0.0, 2.0 * math.pi), rng.uniform(0.0, math.pi)
        ti = np.array(campbell_to_thiele_innes(a0, inc, om, big_om))
        y += kepler_thiele_innes_columns(t_yr, psi, p_days / JULIAN_YEAR_DAYS, ecc, tp) @ ti
        k1 = predicted_rv_semiamplitude_kms(a0, parallax, p_days, ecc, inc)
        rv_amp = float(2.0 * k1 + rng.uniform(0.15, 0.5))
        truth_params = {"period_days": p_days, "ecc": ecc, "m2_mjup": m2_mjup, "a0_mas": a0}

    elif archetype == "exoplanet_2p_resonant":
        is_discovery = True
        p1, p2 = 310.0, 770.0
        e1, e2 = 0.08, 0.12
        m1_mjup, m2_mjup = 3.8, 6.2
        a0_1 = astrometric_signature_mas(host_mass, m1_mjup * M_JUP_PER_M_SUN, p1, parallax)
        a0_2 = astrometric_signature_mas(host_mass, m2_mjup * M_JUP_PER_M_SUN, p2, parallax)
        ti1 = np.array(campbell_to_thiele_innes(a0_1, math.radians(52.0), 0.7, 1.1))
        ti2 = np.array(campbell_to_thiele_innes(a0_2, math.radians(56.0), 2.1, 1.2))
        y += kepler_thiele_innes_columns(t_yr, psi, p1 / JULIAN_YEAR_DAYS, e1, 0.2) @ ti1
        y += kepler_thiele_innes_columns(t_yr, psi, p2 / JULIAN_YEAR_DAYS, e2, 0.9) @ ti2
        rv_amp = float(rng.uniform(0.3, 0.9))
        truth_params = {
            "p1_days": p1,
            "p2_days": p2,
            "m1_mjup": m1_mjup,
            "m2_mjup": m2_mjup,
            "a0_1_mas": a0_1,
            "a0_2_mas": a0_2,
        }

    elif archetype == "dormant_bh":
        is_discovery = True
        p_days = 520.0
        ecc = 0.25
        tp = 0.35
        m2_msun = 9.0
        a0 = astrometric_signature_mas(host_mass, m2_msun, p_days, parallax, flux_ratio_l=0.0)
        inc = math.radians(58.0)
        ti = np.array(campbell_to_thiele_innes(a0, inc, 1.0, 0.8))
        y += kepler_thiele_innes_columns(t_yr, psi, p_days / JULIAN_YEAR_DAYS, ecc, tp) @ ti
        k1 = predicted_rv_semiamplitude_kms(a0, parallax, p_days, ecc, inc)
        rv_amp = float(2.0 * k1 * rng.uniform(0.85, 1.10))
        truth_params = {"period_days": p_days, "m2_msun": m2_msun, "a0_mas": a0, "k1_kms": k1}

    elif archetype == "dormant_ns":
        is_discovery = True
        p_days = 615.0
        ecc = 0.18
        tp = 0.40
        m2_msun = 1.55
        a0 = astrometric_signature_mas(host_mass, m2_msun, p_days, parallax, flux_ratio_l=0.0)
        inc = math.radians(62.0)
        ti = np.array(campbell_to_thiele_innes(a0, inc, 1.4, 2.0))
        y += kepler_thiele_innes_columns(t_yr, psi, p_days / JULIAN_YEAR_DAYS, ecc, tp) @ ti
        k1 = predicted_rv_semiamplitude_kms(a0, parallax, p_days, ecc, inc)
        rv_amp = float(2.0 * k1 * rng.uniform(0.85, 1.10))
        truth_params = {"period_days": p_days, "m2_msun": m2_msun, "a0_mas": a0, "k1_kms": k1}

    else:
        raise ValueError(f"Unknown archetype: {archetype}")

    meta = SourceMetadata(
        source_id=source_id,
        ra_deg=float(rng.uniform(0.0, 360.0)),
        dec_deg=float(rng.uniform(-70.0, 70.0)),
        parallax_mas=parallax,
        parallax_error_mas=max(0.02, parallax / 60.0),
        phot_g_mean_mag=_g_mag_from_ms(bp_rp, parallax, overlum_mag=overlum),
        bp_rp=bp_rp,
        host_mass_msun=host_mass,
        host_mass_err_msun=0.05 * host_mass,
        ruwe=1.05 if archetype == "null_clean" else 2.4,
        visibility_periods_used=24,
        ipd_frac_multi_peak=ipd_multi,
        ipd_gof_harmonic_amplitude=ipd_harm,
        spurious_signal_score=spurious_score,
        rv_amplitude_robust_kms=rv_amp,
        rvs_nb_transits=rvs_nb,
        rvs_sb2_flag=sb2_flag,
        ground_truth_label=archetype,
    )
    epochs = EpochData(
        source_id=source_id,
        obs_time_tcb_yr=t_yr.tolist(),
        centroid_pos_al_mas=y.tolist(),
        centroid_pos_error_al_mas=sigma.tolist(),
        scan_pos_angle_rad=psi.tolist(),
        parallax_factor_al=pi_al.tolist(),
        fov=fov.tolist(),
    )
    return SimulatedTarget(
        metadata=meta,
        epochs=epochs,
        truth_archetype=archetype,
        truth_is_discovery=is_discovery,
        truth_params=truth_params,
    )


def generate_benchmark_suite(seed: int = 20261202) -> list[SimulatedTarget]:
    """Generate a balanced 16-star blind benchmark covering nulls, impostors, planets, and compact objects."""
    rng = np.random.default_rng(seed)
    plan = [
        ("null_clean", 4),
        ("null_ccd_outlier", 2),
        ("impostor_scan_harmonic", 2),
        ("impostor_twin_binary", 2),
        ("exoplanet_1p", 3),
        ("exoplanet_2p_resonant", 1),
        ("dormant_ns", 1),
        ("dormant_bh", 1),
    ]
    targets: list[SimulatedTarget] = []
    counter = 1
    for archetype, count in plan:
        for _ in range(count):
            sid = f"SIM_DR4_{counter:04d}_{archetype.upper()}"
            targets.append(simulate_target(archetype, sid, rng))
            counter += 1
    return targets
