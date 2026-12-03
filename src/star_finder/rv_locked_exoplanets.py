"""Wedge 1: RV-Locked 3D Astrometric Masses for Published RV-Only Exoplanets & Brown Dwarfs.

Queries the NASA Exoplanet Archive (pscomppars) for published Radial Velocity planets
and brown dwarfs with NO published orbital inclination (pl_orbincl IS NULL), maps each
host's Gaia source_id in O(1) to its exact ESA Gaia DR4 CDN partition via HEALPix
quadtree prefix, verifies absence from DR4 NssTwoBodyOrbit/Supp and GaiaExoplanetCandidates,
streams raw EpochAstrometry, and runs an RV-locked Laplace-REML Student-t MCMC:

  - Fixes/Gaussian-priors (P, e, Tp, omega_1, K1) to the published precision RV orbit,
    eliminating the period-search look-elsewhere penalty!
  - Samples (cos_i, Omega, ln_ast_jit, plx) + small Gaussian RV perturbations under
    exact dark-companion coupling:
        a0_mas = a1_mas = (plx * K1 * P_d * sqrt(1 - e^2)) / (K_CONST * sin i)
  - Evaluates locked delta_BIC over H0 (5-param single star) and H_scan (scan harmonics),
    plus a 100-trial scan-law permutation null FAP under the exact locked RV ephemeris!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import emcee
import numpy as np
import requests

from star_finder.models.joint_mcmc import (
    K_CONST_KMS_D_PER_AU,
    MASS_FUNC_CONST,
    _marginal_student_t_linear,
    _summarize,
)
from star_finder.models.posterior import compute_split_rhat_and_ess
from star_finder.physics.astrometry import design_matrix_5param, design_matrix_scan_harmonics
from star_finder.physics.kepler import (
    JULIAN_YEAR_DAYS,
    M_SUN_PER_M_JUP,
    campbell_to_thiele_innes,
    solve_dark_companion_mass,
    solve_kepler,
)
from star_finder.schemas import EpochData, SourceMetadata

# J2017.5 Gaia DR4 reference epoch in JD (2457936.875)
GAIA_DR4_REF_JD = 2457936.875
NEA_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"


def map_source_id_to_dr4_region(source_id: int, all_region_names: set[str]) -> str | None:
    """O(1) HEALPix quadtree mapping from any 64-bit Gaia source_id to its ESA DR4 region name."""
    face = int(source_id) >> 59
    sub = (int(source_id) >> 35) & ((1 << 24) - 1)
    q_str = np.base_repr(sub, 4).zfill(12)
    face_str = str(face)
    # Match longest prefix present in ESA's adaptive HEALPix partition set
    for k in range(12, 0, -1):
        cand = face_str + q_str[:k]
        if cand in all_region_names:
            return cand
    if face_str in all_region_names:
        return face_str
    return None


def fit_rv_locked_astrometry(
    epochs: EpochData,
    metadata: SourceMetadata,
    rv_ephemeris: dict[str, float],
    n_walkers: int = 32,
    n_steps: int = 1600,
    n_burn: int = 600,
    n_permutations: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit (cos_i, Omega, ln_ast_jit, plx) locked to a published precision ground-based RV orbit.

    rv_ephemeris keys:
      period_days, period_err_days, ecc, ecc_err, tp_yr, tp_err_yr,
      omega_deg, omega_err_deg, k1_kms, k1_err_kms, host_mass_msun, host_mass_err_msun
    """
    t_ast = np.asarray(epochs.obs_time_tcb_yr, dtype=np.float64)
    y_ast = np.asarray(epochs.centroid_pos_al_mas, dtype=np.float64)
    s_ast = np.asarray(epochs.centroid_pos_error_al_mas, dtype=np.float64)
    psi = np.asarray(epochs.scan_pos_angle_rad, dtype=np.float64)
    pi_al = np.asarray(epochs.parallax_factor_al, dtype=np.float64)

    x5 = design_matrix_5param(t_ast, psi, pi_al)
    x_scan = design_matrix_scan_harmonics(t_ast, psi, pi_al)
    cos_psi = np.cos(psi)
    sin_psi = np.sin(psi)
    n_obs = len(t_ast)

    p0_d = float(rv_ephemeris["period_days"])
    p0_yr = p0_d / JULIAN_YEAR_DAYS
    e0 = float(np.clip(rv_ephemeris["ecc"], 0.0, 0.94))
    tp0_yr = float(rv_ephemeris["tp_yr"])
    om0_rad = math.radians(float(rv_ephemeris["omega_deg"]) % 360.0)
    k1_0 = max(1e-4, float(rv_ephemeris["k1_kms"]))
    k1_sig = max(0.03 * k1_0, float(rv_ephemeris.get("k1_err_kms") or 0.05 * k1_0))
    plx_cat = max(0.2, float(metadata.parallax_mas))
    plx_sig = max(0.015, float(metadata.parallax_error_mas))
    m1_med = float(rv_ephemeris.get("host_mass_msun") or metadata.host_mass_msun)
    m1_sig = max(0.08 * m1_med, float(rv_ephemeris.get("host_mass_err_msun") or metadata.host_mass_err_msun))

    # Precompute exact eccentric anomaly coordinates (X, Y) at the published RV ephemeris
    M = (2.0 * np.pi / p0_yr) * (t_ast - tp0_yr)
    E = solve_kepler(M, e0)
    X_orb = np.cos(E) - e0
    Y_orb = math.sqrt(max(1e-12, 1.0 - e0 * e0)) * np.sin(E)

    # Null H0 & scan-harmonic H_scan Laplace-REML log-likelihoods (with optimal ast_jit)
    def _best_null_ll(x_mat: np.ndarray) -> float:
        best_ll = -np.inf
        for jit in (0.005, 0.02, 0.05, 0.12, 0.30):
            s_eff = np.sqrt(s_ast * s_ast + jit * jit)
            ll, _, _ = _marginal_student_t_linear(x_mat, y_ast, s_eff, nu=5.0, n_irls=2)
            if ll > best_ll:
                best_ll = ll
        return best_ll

    ll_h0 = _best_null_ll(x5)
    ll_hscan = _best_null_ll(x_scan)

    def _wobble(cos_i: float, Om_r: float, k1_v: float, plx_v: float) -> np.ndarray:
        inc_r = math.acos(cos_i)
        sin_i = math.sqrt(max(1e-8, 1.0 - cos_i * cos_i))
        a1_mas = (plx_v * k1_v * p0_d * math.sqrt(max(1e-12, 1.0 - e0 * e0))) / (K_CONST_KMS_D_PER_AU * sin_i)
        A, B, F, G = campbell_to_thiele_innes(a1_mas, inc_r, om0_rad, Om_r)
        return (B * X_orb + G * Y_orb) * sin_psi + (A * X_orb + F * Y_orb) * cos_psi

    # Fast 2D grid search over (cos_i, Omega) to find the global mode without getting trapped!
    cos_i_grid = np.linspace(-0.96, 0.96, 25)
    om_grid = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    best_grid_ll = -np.inf
    best_ci, best_Om = 0.0, 0.0
    s_init = np.sqrt(s_ast * s_ast + 0.02 * 0.02)
    for ci_g in cos_i_grid:
        if abs(ci_g) > 0.985:
            continue
        for Om_g in om_grid:
            w_g = _wobble(float(ci_g), float(Om_g), k1_0, plx_cat)
            ll_g, _, _ = _marginal_student_t_linear(x5, y_ast - w_g, s_init, nu=5.0, n_irls=1)
            if ll_g > best_grid_ll:
                best_grid_ll = ll_g
                best_ci, best_Om = float(ci_g), float(Om_g)

    # 5D MCMC: [cos_i, Omega_rad, ln_ast_jit, k1_kms, plx_mas]
    def log_prob(theta: np.ndarray) -> float:
        cos_i, Om_r, ln_aj, k1_v, plx_v = theta
        if not (-0.996 <= cos_i <= 0.996):
            return -np.inf
        if not (-6.5 <= ln_aj <= 1.2):
            return -np.inf
        if k1_v <= 1e-4 or abs(k1_v - k1_0) > 6.0 * k1_sig:
            return -np.inf
        if plx_v <= 0.1 or abs(plx_v - plx_cat) > 6.0 * plx_sig:
            return -np.inf
        ast_jit = math.exp(ln_aj)
        w_orb = _wobble(cos_i, Om_r, k1_v, plx_v)
        s_eff = np.sqrt(s_ast * s_ast + ast_jit * ast_jit)
        ll_ast, _, _ = _marginal_student_t_linear(x5, y_ast - w_orb, s_eff, nu=5.0, n_irls=2)
        if not math.isfinite(ll_ast):
            return -np.inf
        lp = (
            -0.5 * ((k1_v - k1_0) / k1_sig) ** 2
            - 0.5 * ((plx_v - plx_cat) / plx_sig) ** 2
            - 0.5 * (ast_jit / 0.40) ** 2
        )
        return ll_ast + lp

    rng = np.random.default_rng(seed)
    ndim = 5
    center = np.array([best_ci, best_Om, math.log(0.025), k1_0, plx_cat], dtype=np.float64)
    scales = np.array([0.08, 0.25, 0.45, 0.5 * k1_sig, 0.5 * plx_sig], dtype=np.float64)
    p0 = np.empty((n_walkers, ndim), dtype=np.float64)
    for w_i in range(n_walkers):
        for _ in range(80):
            cand = center + rng.normal(0.0, scales)
            cand[0] = float(np.clip(cand[0], -0.99, 0.99))
            cand[3] = max(1e-4, cand[3])
            cand[4] = max(0.2, cand[4])
            if math.isfinite(log_prob(cand)):
                p0[w_i] = cand
                break
        else:
            p0[w_i] = center

    sampler = emcee.EnsembleSampler(
        n_walkers, ndim, log_prob, moves=[(emcee.moves.DEMove(), 0.7), (emcee.moves.DESnookerMove(), 0.3)]
    )
    sampler.run_mcmc(p0, n_steps, progress=False)
    chain = sampler.get_chain(discard=n_burn)
    # Circular wrap Omega before split-Rhat
    chain_r = chain.copy()
    ang = chain_r[:, :, 1]
    mean_ang = math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang))))
    chain_r[:, :, 1] = ((ang - mean_ang + math.pi) % (2.0 * math.pi)) - math.pi
    max_rhat, min_ess = compute_split_rhat_and_ess(chain_r[:, :, [0, 1, 2]])

    flat = chain.reshape(-1, ndim)
    flat_lp = sampler.get_log_prob(discard=n_burn).reshape(-1)
    best_idx = int(np.argmax(flat_lp))
    best_th = flat[best_idx]

    # Exact MAP astrometric log-likelihood (excluding Gaussian priors) for BIC comparison!
    w_best = _wobble(float(best_th[0]), float(best_th[1]), float(best_th[3]), float(best_th[4]))
    s_best = np.sqrt(s_ast * s_ast + math.exp(float(best_th[2])) ** 2)
    ll_locked_map, _, _ = _marginal_student_t_linear(x5, y_ast - w_best, s_best, nu=5.0, n_irls=2)

    # Locked model adds ONLY 2 free astrometric orbital parameters (cos_i, Omega) over H0!
    delta_bic_vs_h0 = 2.0 * (ll_locked_map - ll_h0) - 2.0 * math.log(max(n_obs, 6))
    # H_scan has 9 linear params vs locked 7 params -> +2 params in H_scan
    delta_bic_vs_scan = 2.0 * (ll_locked_map - ll_hscan) + 2.0 * math.log(max(n_obs, 6))

    # Fast 100-trial scan-law permutation null FAP under the EXACT locked RV ephemeris!
    # Under H0, shuffle standardized single-star residuals and test best (cos_i, Omega) improvement.
    _, th5_0, resid0 = _marginal_student_t_linear(x5, y_ast, s_ast, nu=5.0, n_irls=2)
    z0 = np.clip(resid0 / s_ast, -4.5, 4.5)
    z0_unit = z0 / max(float(np.std(z0)), 1.0)
    inv_s = 1.0 / s_ast
    Q_b, _ = np.linalg.qr(x5 * inv_s[:, None], mode="reduced")
    # Build 4-column linear Thiele-Innes basis at the EXACT locked (P, e, Tp)
    K_w = np.column_stack([X_orb * cos_psi, X_orb * sin_psi, Y_orb * cos_psi, Y_orb * sin_psi]) * inv_s[:, None]
    K_perp = K_w - Q_b @ (Q_b.T @ K_w)
    Q_k, _ = np.linalg.qr(K_perp, mode="reduced")
    r_obs_w = (y_ast * inv_s) - Q_b @ (Q_b.T @ (y_ast * inv_s))
    obs_proj2 = float(np.sum((Q_k.T @ r_obs_w) ** 2))

    Y_null = np.column_stack([rng.permutation(z0_unit) for _ in range(n_permutations)])
    R_null = Y_null - Q_b @ (Q_b.T @ Y_null)
    null_proj2 = np.sum((Q_k.T @ R_null) ** 2, axis=0)
    emp_fap = float((int(np.sum(null_proj2 >= obs_proj2)) + 1) / (n_permutations + 1))

    # Posterior draws -> true dynamical mass M2_true!
    if len(flat) > 2500:
        flat_sub = flat[rng.choice(len(flat), size=2500, replace=False)]
    else:
        flat_sub = flat
    n_draws = len(flat_sub)
    inc_rad_arr = np.arccos(np.clip(flat_sub[:, 0], -0.999, 0.999))
    inc_deg_arr = np.degrees(inc_rad_arr)
    Om_deg_arr = np.degrees(flat_sub[:, 1] % (2.0 * math.pi))
    jit_arr = np.exp(flat_sub[:, 2])
    k1_arr = flat_sub[:, 3]
    plx_arr = flat_sub[:, 4]
    sin_i_arr = np.maximum(0.05, np.sin(inc_rad_arr))
    a1_arr = (plx_arr * k1_arr * p0_d * math.sqrt(max(1e-12, 1.0 - e0 * e0))) / (K_CONST_KMS_D_PER_AU * sin_i_arr)

    m1_draws = np.maximum(0.08, rng.normal(m1_med, m1_sig, size=n_draws))
    fm_spec = MASS_FUNC_CONST * p0_d * (k1_arr ** 3) * ((1.0 - e0 * e0) ** 1.5)
    fm_true = fm_spec / (sin_i_arr ** 3)
    m2_msun_arr = np.array([solve_dark_companion_mass(float(fm), float(m1)) for fm, m1 in zip(fm_true, m1_draws)])
    m2_mjup_arr = m2_msun_arr * M_SUN_PER_M_JUP
    m2_min_mjup = solve_dark_companion_mass(float(MASS_FUNC_CONST * p0_d * (k1_0 ** 3) * ((1.0 - e0 * e0) ** 1.5)), m1_med) * M_SUN_PER_M_JUP

    p_planet = float(np.mean(m2_mjup_arr < 13.0))
    p_bd = float(np.mean((m2_mjup_arr >= 13.0) & (m2_mjup_arr < 80.0)))
    p_star = float(np.mean(m2_mjup_arr >= 80.0))

    detected = bool(delta_bic_vs_h0 >= 15.0 and delta_bic_vs_scan >= 8.0 and emp_fap <= 0.015 and max_rhat <= 1.08)
    return {
        "source_id": metadata.source_id,
        "sampler": "rv_locked_reml_emcee_v4",
        "detected": detected,
        "n_ast_transits": n_obs,
        "delta_bic_vs_h0": round(float(delta_bic_vs_h0), 2),
        "delta_bic_vs_scan": round(float(delta_bic_vs_scan), 2),
        "empirical_fap": round(emp_fap, 5),
        "max_rhat": round(float(max_rhat), 4),
        "min_ess": round(float(min_ess), 1),
        "converged": bool(max_rhat <= 1.06 and min_ess >= 40.0),
        "period_days_locked": round(p0_d, 4),
        "ecc_locked": round(e0, 4),
        "k1_kms_locked": round(k1_0, 4),
        "m2_sini_mjup": round(float(m2_min_mjup), 3),
        "inclination_deg": _summarize(inc_deg_arr),
        "big_omega_deg": _summarize(Om_deg_arr),
        "a0_mas": _summarize(a1_arr),
        "ast_jitter_mas": _summarize(jit_arr),
        "m2_true_mjup": _summarize(m2_mjup_arr),
        "m2_true_msun": _summarize(m2_msun_arr),
        "p_planet_lt_13mj": round(p_planet, 4),
        "p_brown_dwarf_13_80mj": round(p_bd, 4),
        "p_stellar_ge_80mj": round(p_star, 4),
    }


def _query_exoplanet_eu_rv_planets(
    min_period_d: float,
    max_period_d: float,
    max_dist_pc: float,
    min_gmag: float,
    max_gmag: float,
    min_alpha_mas: float,
) -> list[dict[str, Any]]:
    """Pull complete exoplanet.eu CSV catalog + resolve Gaia source_ids via Harvard CfA VizieR."""
    import io
    import pandas as pd
    from star_finder.vetting.neighbors import VIZIER_HARVARD_TSV, _parse_asu_tsv, _to_float_or_none

    r = requests.get("https://exoplanet.eu/catalog/csv/", headers={"User-Agent": "Mozilla/5.0"}, timeout=45)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), low_memory=False)
    # Filter to confirmed Radial Velocity planets lacking inclination, non-saturated, nearby
    det_col = df["detection_type"].fillna("").astype(str)
    sub = df[
        det_col.str.contains("Radial Velocity", case=False)
        & df["inclination"].isna()
        & df["orbital_period"].between(min_period_d, max_period_d)
        & (df["star_distance"] <= max_dist_pc)
        & df["mag_v"].between(min_gmag, max_gmag)
        & (df["mass_sini"] >= 0.35)
        & (df["star_mass"] > 0.08)
        & df["ra"].notna()
        & df["dec"].notna()
    ].copy()

    out: list[dict[str, Any]] = []
    for rec in sub.to_dict(orient="records"):
        p_d = float(rec["orbital_period"])
        e_v = float(np.clip(float(rec["eccentricity"]) if pd.notna(rec.get("eccentricity")) else 0.0, 0.0, 0.92))
        m1_v = float(rec["star_mass"])
        msini_mj = float(rec["mass_sini"])
        m2s_msun = msini_mj / M_SUN_PER_M_JUP
        fm_sini = (m2s_msun ** 3) / ((m1_v + m2s_msun) ** 2)
        k1_kms = (fm_sini / (MASS_FUNC_CONST * p_d * ((1.0 - e_v * e_v) ** 1.5))) ** (1.0 / 3.0)
        dist_pc = float(rec["star_distance"])
        plx_mas = 1000.0 / max(dist_pc, 1.0)
        alpha_min = (plx_mas * k1_kms * p_d * math.sqrt(max(1e-6, 1.0 - e_v * e_v))) / K_CONST_KMS_D_PER_AU
        if alpha_min < min_alpha_mas:
            continue
        tp_raw = rec.get("tperi")
        tp_yr = ((float(tp_raw) - GAIA_DR4_REF_JD) / JULIAN_YEAR_DAYS) if pd.notna(tp_raw) else 0.0
        om_raw = rec.get("omega")
        p_err = rec.get("orbital_period_error_max")
        e_err = rec.get("eccentricity_error_max")
        m1_err = rec.get("star_mass_error_max")
        out.append({
            "pl_name": str(rec["name"]),
            "hostname": str(rec.get("star_name") or rec["name"]),
            "ra_deg": float(rec["ra"]),
            "dec_deg": float(rec["dec"]),
            "dist_pc": round(dist_pc, 2),
            "g_mag": round(float(rec["mag_v"]), 2),
            "alpha_min_mas": round(alpha_min, 4),
            "period_days": p_d,
            "period_err_days": float(p_err) if pd.notna(p_err) and float(p_err) > 0 else 0.01 * p_d,
            "ecc": e_v,
            "ecc_err": float(e_err) if pd.notna(e_err) and float(e_err) > 0 else 0.05,
            "tp_yr": tp_yr,
            "omega_deg": float(om_raw) if pd.notna(om_raw) else 0.0,
            "k1_kms": float(k1_kms),
            "k1_err_kms": max(0.05 * float(k1_kms), 0.002),
            "pl_bmassj_nea": msini_mj,
            "host_mass_msun": m1_v,
            "host_mass_err_msun": float(m1_err) if pd.notna(m1_err) and float(m1_err) > 0 else 0.08 * m1_v,
        })
    out.sort(key=lambda x: -x["alpha_min_mas"])

    # Resolve exact Gaia source_id for top 55 highest-alpha_min RV planets via Harvard CfA VizieR!
    sess = requests.Session()
    resolved: list[dict[str, Any]] = []
    for rec in out[:55]:
        try:
            vr = sess.get(
                VIZIER_HARVARD_TSV,
                params={
                    "-source": "I/355/gaiadr3",
                    "-c": f"{rec['ra_deg']:.6f} {rec['dec_deg']:+.6f}",
                    "-c.rs": "15",
                    "-out": "Source,Gmag",
                    "-out.max": "5",
                },
                timeout=15,
            )
            vr.raise_for_status()
            vrows = _parse_asu_tsv(vr.text)
            if not vrows:
                continue
            best_v = min(
                vrows,
                key=lambda x: abs((_to_float_or_none(x.get("Gmag")) or 20.0) - rec["g_mag"]),
            )
            g_v = _to_float_or_none(best_v.get("Gmag"))
            sid_s = best_v.get("Source", "").strip()
            if sid_s and g_v is not None and abs(g_v - rec["g_mag"]) <= 2.5:
                rec["source_id"] = sid_s
                rec["g_mag"] = round(g_v, 2)
                resolved.append(rec)
        except Exception:
            continue
    return resolved


def query_nea_rv_only_exoplanets(
    min_period_d: float = 80.0,
    max_period_d: float = 3500.0,
    max_dist_pc: float = 120.0,
    min_gmag: float = 6.2,
    max_gmag: float = 13.8,
    min_alpha_mas: float = 0.04,
) -> list[dict[str, Any]]:
    """Query NASA Exoplanet Archive pscomppars (with exoplanet.eu VO TAP fallback) for RV-only planets."""
    adql = (
        "SELECT pl_name, hostname, gaia_id, ra, dec, sy_dist, sy_gaiamag, "
        "pl_orbper, pl_orbpererr1, pl_orbeccen, pl_orbeccenerr1, "
        "pl_orbtper, pl_orblper, pl_rvamp, pl_rvamperr1, "
        "pl_bmassj, pl_bmassprov, st_mass, st_masserr1 "
        "FROM pscomppars "
        "WHERE discoverymethod = 'Radial Velocity' "
        "AND pl_orbincl IS NULL "
        "AND gaia_id IS NOT NULL "
        f"AND pl_orbper BETWEEN {min_period_d} AND {max_period_d} "
        f"AND sy_dist <= {max_dist_pc} "
        f"AND sy_gaiamag BETWEEN {min_gmag} AND {max_gmag} "
        "AND pl_rvamp > 0.015 "
        "AND st_mass > 0.08"
    )
    try:
        r = requests.get(
            NEA_TAP_URL,
            params={"query": adql, "format": "json"},
            headers={"User-Agent": "Mozilla/5.0 (compatible; astroquery/0.4.7; star_finder/4.0)"},
            timeout=30,
        )
        r.raise_for_status()
        rows = r.json()
    except Exception:
        return _query_exoplanet_eu_rv_planets(min_period_d, max_period_d, max_dist_pc, min_gmag, max_gmag, min_alpha_mas)
    out: list[dict[str, Any]] = []
    for rec in rows:
        gid_raw = str(rec.get("gaia_id") or "")
        digits = "".join(ch for ch in gid_raw.split()[-1] if ch.isdigit()) if gid_raw else ""
        if len(digits) < 12:
            continue
        p_d = float(rec["pl_orbper"])
        e_v = float(rec["pl_orbeccen"]) if rec.get("pl_orbeccen") is not None else 0.0
        k1_ms = float(rec["pl_rvamp"])  # NEA pl_rvamp is in m/s!
        k1_kms = k1_ms / 1000.0
        dist_pc = float(rec["sy_dist"])
        plx_mas = 1000.0 / max(dist_pc, 1.0)
        # Minimum astrometric signature at sin(i) = 1
        alpha_min = (plx_mas * k1_kms * p_d * math.sqrt(max(1e-6, 1.0 - e_v * e_v))) / K_CONST_KMS_D_PER_AU
        if alpha_min < min_alpha_mas:
            continue
        tp_jd = float(rec["pl_orbtper"]) if rec.get("pl_orbtper") is not None else GAIA_DR4_REF_JD
        tp_yr = (tp_jd - GAIA_DR4_REF_JD) / JULIAN_YEAR_DAYS
        out.append({
            "pl_name": str(rec["pl_name"]),
            "hostname": str(rec["hostname"]),
            "source_id": digits,
            "ra_deg": float(rec["ra"]),
            "dec_deg": float(rec["dec"]),
            "dist_pc": round(dist_pc, 2),
            "g_mag": round(float(rec["sy_gaiamag"]), 2),
            "alpha_min_mas": round(alpha_min, 4),
            "period_days": p_d,
            "period_err_days": float(rec["pl_orbpererr1"]) if rec.get("pl_orbpererr1") else 0.01 * p_d,
            "ecc": float(np.clip(e_v, 0.0, 0.94)),
            "ecc_err": float(rec["pl_orbeccenerr1"]) if rec.get("pl_orbeccenerr1") else 0.05,
            "tp_yr": tp_yr,
            "omega_deg": float(rec["pl_orblper"]) if rec.get("pl_orblper") is not None else 0.0,
            "k1_kms": k1_kms,
            "k1_err_kms": (float(rec["pl_rvamperr1"]) / 1000.0) if rec.get("pl_rvamperr1") else 0.08 * k1_kms,
            "pl_bmassj_nea": float(rec["pl_bmassj"]) if rec.get("pl_bmassj") else None,
            "host_mass_msun": float(rec["st_mass"]),
            "host_mass_err_msun": float(rec["st_masserr1"]) if rec.get("st_masserr1") else 0.08 * float(rec["st_mass"]),
        })
    out.sort(key=lambda x: -x["alpha_min_mas"])
    return out
