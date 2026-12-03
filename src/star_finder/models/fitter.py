"""Multi-hypothesis Gaia DR4 astrometric model competition & variable-projection Keplerian fitter."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from star_finder.models.likelihood import (
    DEFAULT_STUDENT_NU,
    compute_aicc,
    compute_bic,
    log_likelihood_gaussian,
    log_likelihood_student_t,
    solve_student_t_irls,
    solve_wls,
)
from star_finder.physics.astrometry import (
    design_matrix_5param,
    design_matrix_accel,
    design_matrix_keplerian,
    design_matrix_scan_harmonics,
)
from star_finder.physics.kepler import (
    JULIAN_YEAR_DAYS,
    M_SUN_PER_M_JUP,
    astrometric_mass_function,
    predicted_rv_semiamplitude_kms,
    solve_dark_companion_mass,
    thiele_innes_to_campbell,
)
from star_finder.schemas import (
    EpochData,
    KeplerianComponent,
    ModelComparison,
    ModelSummary,
    SourceMetadata,
)


@dataclass
class PeriodogramResult:
    """Output of a linear Thiele-Innes circular periodogram."""

    periods_days: np.ndarray
    delta_chi2: np.ndarray
    best_period_days: float
    best_delta_chi2: float
    top_periods_days: list[float]


def _build_component(
    period_yr: float,
    ecc: float,
    tp_yr: float,
    ti_params: np.ndarray,
    metadata: SourceMetadata,
) -> KeplerianComponent:
    A, B, F, G = [float(x) for x in ti_params]
    a0_mas, inc_rad, omega_rad, big_omega_rad = thiele_innes_to_campbell(A, B, F, G)
    period_days = float(period_yr * JULIAN_YEAR_DAYS)
    f_ast = astrometric_mass_function(a0_mas, metadata.parallax_mas, period_days)
    m2_msun = solve_dark_companion_mass(f_ast, metadata.host_mass_msun)
    k1_kms = predicted_rv_semiamplitude_kms(a0_mas, metadata.parallax_mas, period_days, ecc, inc_rad)
    return KeplerianComponent(
        period_days=period_days,
        eccentricity=float(ecc),
        tp_yr=float(tp_yr),
        thiele_innes_a_mas=A,
        thiele_innes_b_mas=B,
        thiele_innes_f_mas=F,
        thiele_innes_g_mas=G,
        a0_mas=float(a0_mas),
        inclination_deg=float(math.degrees(inc_rad)),
        omega_deg=float(math.degrees(omega_rad)),
        big_omega_deg=float(math.degrees(big_omega_rad)),
        mass_function_msun=float(f_ast),
        m2_min_msun=float(m2_msun),
        m2_min_mjup=float(m2_msun * M_SUN_PER_M_JUP),
        predicted_rv_k1_kms=float(k1_kms),
    )


def _summarize_linear_model(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    n_total_params: int,
    components: list[KeplerianComponent] | None = None,
    use_student_refit: bool = True,
    nu: float = DEFAULT_STUDENT_NU,
) -> tuple[ModelSummary, np.ndarray, np.ndarray]:
    """Fit a linear design matrix with WLS + Student-t IRLS and return summary, theta_wls, resid_wls."""
    n_obs = len(y)
    theta_wls, resid_wls, chi2 = solve_wls(X, y, sigma)
    ll_gauss = log_likelihood_gaussian(resid_wls, sigma)

    if use_student_refit:
        _, _, ll_t = solve_student_t_irls(X, y, sigma, nu=nu)
    else:
        ll_t = log_likelihood_student_t(resid_wls, sigma, nu=nu)

    dof = max(n_obs - n_total_params, 1)
    summary = ModelSummary(
        name=name,
        n_params=n_total_params,
        n_obs=n_obs,
        chi2=float(chi2),
        reduced_chi2=float(chi2 / dof),
        log_like_gauss=float(ll_gauss),
        log_like_student_t=float(ll_t),
        bic_gauss=compute_bic(ll_gauss, n_total_params, n_obs),
        aicc_gauss=compute_aicc(ll_gauss, n_total_params, n_obs),
        bic_student_t=compute_bic(ll_t, n_total_params, n_obs),
        astrometric_params_5=[float(x) for x in theta_wls[:5]],
        components=components or [],
    )
    return summary, theta_wls, resid_wls


def circular_thiele_innes_periodogram(
    t_yr: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    scan_angle_rad: np.ndarray,
    parallax_factor_al: np.ndarray,
    min_period_days: float = 40.0,
    max_period_days: float | None = None,
    n_grid: int = 350,
    fixed_orbits: list[tuple[float, float, float]] | None = None,
    robust_weights: np.ndarray | None = None,
) -> PeriodogramResult:
    """Fast joint 5-parameter + circular Thiele-Innes periodogram (exact linear projection per period).

    Unlike naive residual periodograms, this solves jointly for the 5 single-star parameters (plus any
    fixed inner/outer companion orbits) at EVERY trial period, strictly honoring Gaia's (I - H)
    hat-matrix covariance between parallax/proper-motion and orbital motion!
    """
    baseline_days = max(float(np.ptp(t_yr) * JULIAN_YEAR_DAYS), 100.0)
    if max_period_days is None:
        max_period_days = min(baseline_days * 2.2, 4500.0)

    # Frequency-uniform grid (optimal resolution for sinusoids over baseline T)
    f_min = 1.0 / max_period_days
    f_max = 1.0 / min_period_days
    freqs = np.linspace(f_min, f_max, n_grid)
    periods_days = 1.0 / freqs

    eff_sigma = sigma if robust_weights is None else sigma / np.sqrt(np.maximum(robust_weights, 1e-6))

    if fixed_orbits:
        x_base = design_matrix_keplerian(t_yr, scan_angle_rad, parallax_factor_al, fixed_orbits)
    else:
        x_base = design_matrix_5param(t_yr, scan_angle_rad, parallax_factor_al)

    _, _, chi2_base = solve_wls(x_base, y, eff_sigma)

    sin_p = np.sin(scan_angle_rad)
    cos_p = np.cos(scan_angle_rad)
    inv_s = 1.0 / eff_sigma
    xb_w = x_base * inv_s[:, None]
    yw = y * inv_s

    # Precompute orthonormal basis Q_b of weighted baseline matrix via QR so each period
    # only projects 4 new columns against Q_b (fast and numerically rock-solid!)
    Q_b, _ = np.linalg.qr(xb_w, mode="reduced")
    r_perp = yw - Q_b @ (Q_b.T @ yw)
    r_norm2 = float(np.dot(r_perp, r_perp))

    delta_chi2 = np.zeros(n_grid, dtype=np.float64)
    two_pi_t = 2.0 * np.pi * t_yr * JULIAN_YEAR_DAYS

    for idx, freq in enumerate(freqs):
        phase = two_pi_t * freq
        c = np.cos(phase)
        s = np.sin(phase)
        K_w = np.column_stack([c * cos_p, c * sin_p, s * cos_p, s * sin_p]) * inv_s[:, None]
        # Orthogonalize orbital columns against baseline single-star subspace (exact I - H projection!)
        K_perp = K_w - Q_b @ (Q_b.T @ K_w)
        gram = K_perp.T @ K_perp + 1e-11 * np.eye(4)
        rhs = K_perp.T @ r_perp
        try:
            beta = np.linalg.solve(gram, rhs)
            improvement = float(np.dot(rhs, beta))
        except np.linalg.LinAlgError:
            improvement = 0.0
        delta_chi2[idx] = max(0.0, min(improvement, r_norm2))

    # Extract distinct local maxima separated by >= 1/(2*T) in frequency
    top_periods: list[float] = []
    min_df = 0.5 / baseline_days
    order = np.argsort(delta_chi2)[::-1]
    chosen_freqs: list[float] = []
    for idx in order:
        f_cand = float(freqs[idx])
        if all(abs(f_cand - fc) > min_df for fc in chosen_freqs):
            chosen_freqs.append(f_cand)
            top_periods.append(float(periods_days[idx]))
        if len(top_periods) >= 5:
            break

    best_idx = int(np.argmax(delta_chi2))
    return PeriodogramResult(
        periods_days=periods_days,
        delta_chi2=delta_chi2,
        best_period_days=float(periods_days[best_idx]),
        best_delta_chi2=float(delta_chi2[best_idx]),
        top_periods_days=top_periods,
    )


def fit_single_keplerian(
    t_yr: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    scan_angle_rad: np.ndarray,
    parallax_factor_al: np.ndarray,
    metadata: SourceMetadata,
    seed_periods_days: list[float] | None = None,
    use_robust_objective: bool = True,
    nu: float = DEFAULT_STUDENT_NU,
    max_ecc: float = 0.85,
) -> tuple[ModelSummary, tuple[float, float, float], np.ndarray, np.ndarray]:
    """Fit 1-companion Keplerian orbit via variable projection (profiling out 9 linear parameters).

    Tries top periodogram seeds across low and moderate eccentricities, optimizing exact
    Student-t (or Gaussian) negative log-likelihood via Nelder-Mead.
    """
    baseline_yr = max(float(np.ptp(t_yr)), 0.5)
    min_p_yr = 30.0 / JULIAN_YEAR_DAYS
    max_p_yr = max(baseline_yr * 2.5, 10.0)

    if not seed_periods_days:
        pgram = circular_thiele_innes_periodogram(t_yr, y, sigma, scan_angle_rad, parallax_factor_al)
        seed_periods_days = pgram.top_periods_days[:3]

    best_loss = float("inf")
    best_nl: tuple[float, float, float] = (seed_periods_days[0] / JULIAN_YEAR_DAYS, 0.05, 0.0)

    def _objective(params: np.ndarray) -> float:
        log_p, ecc, phase_tp = float(params[0]), float(params[1]), float(params[2])
        p_yr = math.exp(log_p)
        if not (min_p_yr <= p_yr <= max_p_yr) or not (0.0 <= ecc <= max_ecc):
            return 1e12
        tp_yr = (phase_tp % 1.0) * p_yr
        X = design_matrix_keplerian(t_yr, scan_angle_rad, parallax_factor_al, [(p_yr, ecc, tp_yr)])
        if use_robust_objective:
            _, _, ll = solve_student_t_irls(X, y, sigma, nu=nu, max_iter=10)
            return -ll
        _, resid, _ = solve_wls(X, y, sigma)
        return -log_likelihood_gaussian(resid, sigma)

    # Multi-start over top 3 periodogram peaks and two eccentricity basins
    for p_days in seed_periods_days[:3]:
        p_yr0 = max(min_p_yr * 1.05, min(max_p_yr * 0.95, p_days / JULIAN_YEAR_DAYS))
        for e0 in (0.05, 0.35):
            # Quick coarse phase scan over Tp to avoid local minima at high eccentricity
            best_ph = 0.0
            best_ph_loss = float("inf")
            for ph in (0.0, 0.25, 0.5, 0.75):
                val = _objective(np.array([math.log(p_yr0), e0, ph]))
                if val < best_ph_loss:
                    best_ph_loss = val
                    best_ph = ph

            res = minimize(
                _objective,
                x0=np.array([math.log(p_yr0), e0, best_ph]),
                method="Nelder-Mead",
                options={"maxiter": 140, "xatol": 1e-3, "fatol": 1e-3},
            )
            if res.fun < best_loss:
                best_loss = float(res.fun)
                p_opt = math.exp(float(res.x[0]))
                e_opt = float(np.clip(res.x[1], 0.0, max_ecc))
                tp_opt = (float(res.x[2]) % 1.0) * p_opt
                best_nl = (p_opt, e_opt, tp_opt)

    X_best = design_matrix_keplerian(t_yr, scan_angle_rad, parallax_factor_al, [best_nl])
    theta_fit, resid_fit, ll_t = solve_student_t_irls(X_best, y, sigma, nu=nu)
    # Build summary using robust parameters for physical elements if robust objective enabled
    theta_wls, resid_wls, chi2 = solve_wls(X_best, y, sigma)
    ti_source = theta_fit[5:9] if use_robust_objective else theta_wls[5:9]
    comp = _build_component(best_nl[0], best_nl[1], best_nl[2], ti_source, metadata)

    n_obs = len(y)
    n_params = 12  # 5 astrometric + 4 Thiele-Innes + 3 nonlinear (P, e, Tp)
    ll_gauss = log_likelihood_gaussian(resid_wls, sigma)
    summary = ModelSummary(
        name="H1_kepler",
        n_params=n_params,
        n_obs=n_obs,
        chi2=float(chi2),
        reduced_chi2=float(chi2 / max(n_obs - n_params, 1)),
        log_like_gauss=float(ll_gauss),
        log_like_student_t=float(ll_t),
        bic_gauss=compute_bic(ll_gauss, n_params, n_obs),
        aicc_gauss=compute_aicc(ll_gauss, n_params, n_obs),
        bic_student_t=compute_bic(ll_t, n_params, n_obs),
        astrometric_params_5=[float(x) for x in theta_fit[:5]],
        components=[comp],
    )
    return summary, best_nl, theta_fit, resid_fit


def fit_two_keplerian(
    t_yr: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    scan_angle_rad: np.ndarray,
    parallax_factor_al: np.ndarray,
    metadata: SourceMetadata,
    orbit1: tuple[float, float, float],
    seed_periods2_days: list[float],
    nu: float = DEFAULT_STUDENT_NU,
    max_ecc: float = 0.70,
) -> tuple[ModelSummary, list[tuple[float, float, float]], np.ndarray]:
    """Simultaneous joint 2-companion Keplerian fit (5 + 8 linear profiled, 6 nonlinear refined).

    Explicitly breaks the eccentric-single-planet vs. two-circular-planet (2:1 / 3:2 resonance)
    degeneracy by testing both the fitted H1 eccentricity and a low-eccentricity restart of orbit 1
    across multiple candidate second-planet period seeds (including P1/2 and 2*P1).
    """
    baseline_yr = max(float(np.ptp(t_yr)), 0.5)
    min_p_yr = 30.0 / JULIAN_YEAR_DAYS
    max_p_yr = max(baseline_yr * 2.5, 10.0)

    def _objective(params: np.ndarray) -> float:
        lp1, e1, ph1, lp2, e2, ph2 = [float(v) for v in params]
        p1, p2 = math.exp(lp1), math.exp(lp2)
        if not (min_p_yr <= p1 <= max_p_yr and min_p_yr <= p2 <= max_p_yr):
            return 1e12
        if not (0.0 <= e1 <= max_ecc and 0.0 <= e2 <= max_ecc):
            return 1e12
        # Enforce dynamical Hill-like period separation (ratio >= 1.28) to prevent crossing-orbit collapse
        if abs(math.log(p1 / p2)) < 0.25:
            return 1e12
        o1 = (p1, e1, (ph1 % 1.0) * p1)
        o2 = (p2, e2, (ph2 % 1.0) * p2)
        X = design_matrix_keplerian(t_yr, scan_angle_rad, parallax_factor_al, [o1, o2])
        _, _, ll = solve_student_t_irls(X, y, sigma, nu=nu, max_iter=8)
        return -ll

    # Deduplicate candidate second-planet seeds, adding near-resonant P1/2 & 2*P1 probes
    p1_days = orbit1[0] * JULIAN_YEAR_DAYS
    raw_seeds = list(seed_periods2_days[:2]) + [p1_days * 0.45, p1_days * 2.1]
    unique_seeds: list[float] = []
    for p_d in raw_seeds:
        p_yr = p_d / JULIAN_YEAR_DAYS
        if not (min_p_yr * 1.05 <= p_yr <= max_p_yr * 0.95):
            continue
        if abs(math.log(p_yr / orbit1[0])) < 0.28:
            continue
        if all(abs(math.log(p_d / u)) > 0.12 for u in unique_seeds):
            unique_seeds.append(p_d)

    best_loss = float("inf")
    best_x = np.array(
        [
            math.log(orbit1[0]),
            min(orbit1[1], 0.10),
            orbit1[2] / orbit1[0],
            math.log(max(min_p_yr * 1.1, min(max_p_yr * 0.9, unique_seeds[0] / JULIAN_YEAR_DAYS)))
            if unique_seeds
            else math.log(max(min_p_yr * 1.1, orbit1[0] * 0.5)),
            0.08,
            0.25,
        ]
    )

    e1_inits = [0.06] if orbit1[1] < 0.20 else [0.06, min(orbit1[1], max_ecc)]
    for p2_d in unique_seeds[:4]:
        p2_yr0 = p2_d / JULIAN_YEAR_DAYS
        for e1_0 in e1_inits:
            x0 = np.array(
                [
                    math.log(orbit1[0]),
                    e1_0,
                    orbit1[2] / orbit1[0],
                    math.log(p2_yr0),
                    0.08,
                    0.25,
                ]
            )
            res = minimize(
                _objective,
                x0=x0,
                method="Nelder-Mead",
                options={"maxiter": 200, "xatol": 2e-3, "fatol": 2e-3},
            )
            if res.fun < best_loss:
                best_loss = float(res.fun)
                best_x = res.x.copy()

    p1 = math.exp(float(best_x[0]))
    e1 = float(np.clip(best_x[1], 0.0, max_ecc))
    tp1 = (float(best_x[2]) % 1.0) * p1
    p2 = math.exp(float(best_x[3]))
    e2 = float(np.clip(best_x[4], 0.0, max_ecc))
    tp2 = (float(best_x[5]) % 1.0) * p2

    orbits = sorted([(p1, e1, tp1), (p2, e2, tp2)], key=lambda o: o[0])
    X_best = design_matrix_keplerian(t_yr, scan_angle_rad, parallax_factor_al, orbits)
    theta_fit, resid_fit, ll_t = solve_student_t_irls(X_best, y, sigma, nu=nu)
    _, resid_wls, chi2 = solve_wls(X_best, y, sigma)

    c1 = _build_component(orbits[0][0], orbits[0][1], orbits[0][2], theta_fit[5:9], metadata)
    c2 = _build_component(orbits[1][0], orbits[1][1], orbits[1][2], theta_fit[9:13], metadata)

    n_obs = len(y)
    n_params = 19  # 5 + 2 * 7
    ll_gauss = log_likelihood_gaussian(resid_wls, sigma)
    summary = ModelSummary(
        name="H2_kepler",
        n_params=n_params,
        n_obs=n_obs,
        chi2=float(chi2),
        reduced_chi2=float(chi2 / max(n_obs - n_params, 1)),
        log_like_gauss=float(ll_gauss),
        log_like_student_t=float(ll_t),
        bic_gauss=compute_bic(ll_gauss, n_params, n_obs),
        aicc_gauss=compute_aicc(ll_gauss, n_params, n_obs),
        bic_student_t=compute_bic(ll_t, n_params, n_obs),
        astrometric_params_5=[float(x) for x in theta_fit[:5]],
        components=[c1, c2],
    )
    return summary, orbits, resid_fit


def run_model_competition(
    epochs: EpochData,
    metadata: SourceMetadata,
    try_two_planet: bool = True,
    n_periodogram_grid: int = 320,
) -> tuple[ModelComparison, PeriodogramResult, tuple[float, float, float]]:
    """Run full multi-hypothesis competition (H0, H_acc7, H_acc9, H_scan, H1, optional H2)."""
    t_yr = np.asarray(epochs.obs_time_tcb_yr, dtype=np.float64)
    y = np.asarray(epochs.centroid_pos_al_mas, dtype=np.float64)
    sigma = np.asarray(epochs.centroid_pos_error_al_mas, dtype=np.float64)
    psi = np.asarray(epochs.scan_pos_angle_rad, dtype=np.float64)
    pi_al = np.asarray(epochs.parallax_factor_al, dtype=np.float64)

    # H0: 5-parameter single star
    x5 = design_matrix_5param(t_yr, psi, pi_al)
    h0, _, resid_h0 = _summarize_linear_model("H0_single", x5, y, sigma, n_total_params=5)

    # H_acc7 and H_acc9: polynomial acceleration / jerk
    x7 = design_matrix_accel(t_yr, psi, pi_al, order=2)
    h_acc7, _, _ = _summarize_linear_model("H_acc7", x7, y, sigma, n_total_params=7)
    x9 = design_matrix_accel(t_yr, psi, pi_al, order=3)
    h_acc9, _, _ = _summarize_linear_model("H_acc9", x9, y, sigma, n_total_params=9)

    # H_scan: scan-angle harmonic nuisance model (k=2, 3 -> 9 parameters total)
    x_scan = design_matrix_scan_harmonics(t_yr, psi, pi_al, max_harmonic=2)
    h_scan, _, _ = _summarize_linear_model("H_scan", x_scan, y, sigma, n_total_params=x_scan.shape[1])

    # Compute robust IRLS weights under H0 so giant isolated CCD outliers don't hijack the periodogram
    z0 = resid_h0 / sigma
    soft_weights = (DEFAULT_STUDENT_NU + 1.0) / (DEFAULT_STUDENT_NU + np.minimum(z0 * z0, 1e4))
    # Only apply soft down-weighting when extreme >6-sigma outliers exist, preserving max SNR on clean signals
    use_weights = soft_weights if np.max(np.abs(z0)) > 8.0 and np.median(np.abs(z0)) < 2.5 else None

    pgram = circular_thiele_innes_periodogram(
        t_yr,
        y,
        sigma,
        psi,
        pi_al,
        n_grid=n_periodogram_grid,
        robust_weights=use_weights,
    )

    h1, best_orbit1, _, resid_h1 = fit_single_keplerian(
        t_yr,
        y,
        sigma,
        psi,
        pi_al,
        metadata,
        seed_periods_days=pgram.top_periods_days,
        use_robust_objective=True,
    )

    # Optional H2 search if H1 improves strongly over H0 and residuals still show significant excess
    h2: ModelSummary | None = None
    delta_bic_h2_vs_h1: float | None = None
    if try_two_planet and len(y) >= 35 and (h0.bic_student_t - h1.bic_student_t) > 15.0:
        # Check residual variance after H1 (or high fitted eccentricity which can hide a 2:1 resonant inner planet!)
        h1_mad_sigma = float(1.4826 * np.median(np.abs(resid_h1 / sigma)))
        if h1.reduced_chi2 > 1.30 or h1_mad_sigma > 1.25 or best_orbit1[1] > 0.35:
            # Run residual periodogram conditioning on a CIRCULAR orbit at best_orbit1[0] so high eccentricity
            # cannot absorb a 2:1 or 3:2 resonant companion before we even search for it!
            circ_orbit1 = (best_orbit1[0], 0.0, 0.0)
            pgram2 = circular_thiele_innes_periodogram(
                t_yr,
                y,
                sigma,
                psi,
                pi_al,
                n_grid=min(240, n_periodogram_grid),
                fixed_orbits=[circ_orbit1],
            )
            if pgram2.best_delta_chi2 > 22.0:
                h2_cand, _, _ = fit_two_keplerian(
                    t_yr,
                    y,
                    sigma,
                    psi,
                    pi_al,
                    metadata,
                    orbit1=best_orbit1,
                    seed_periods2_days=pgram2.top_periods_days,
                )
                h2 = h2_cand
                delta_bic_h2_vs_h1 = float(h1.bic_student_t - h2.bic_student_t)

    # Compare models using robust Student-t BIC (prevents single-outlier bias)
    candidates = [h0, h_acc7, h_acc9, h_scan, h1]
    if h2 is not None:
        candidates.append(h2)
    best_model = min(candidates, key=lambda m: m.bic_student_t)

    comparison = ModelComparison(
        source_id=metadata.source_id,
        h0_single=h0,
        h_acc7=h_acc7,
        h_acc9=h_acc9,
        h_scan=h_scan,
        h1_kepler=h1,
        h2_kepler=h2,
        best_model_name=best_model.name,
        delta_bic_h1_vs_h0=float(h0.bic_student_t - h1.bic_student_t),
        delta_bic_h1_vs_h_scan=float(h_scan.bic_student_t - h1.bic_student_t),
        delta_bic_h2_vs_h1=delta_bic_h2_vs_h1,
        delta_ll_student_h1_vs_h0=float(h1.log_like_student_t - h0.log_like_student_t),
    )
    return comparison, pgram, best_orbit1
