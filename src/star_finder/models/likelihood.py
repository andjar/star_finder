"""Gaussian and Student-t robust likelihoods, IRLS solver, and information criteria."""

from __future__ import annotations

import math
import numpy as np
from scipy.special import gammaln

DEFAULT_STUDENT_NU: float = 4.0


def log_likelihood_gaussian(resid: np.ndarray, sigma: np.ndarray) -> float:
    """Exact Gaussian log-likelihood for independent along-scan errors."""
    z = resid / sigma
    return float(-0.5 * np.sum(z * z + 2.0 * np.log(sigma) + math.log(2.0 * math.pi)))


def log_likelihood_student_t(
    resid: np.ndarray,
    sigma: np.ndarray,
    nu: float = DEFAULT_STUDENT_NU,
) -> float:
    """Exact Student-t log-likelihood (ExoPlanetLab-style heavy-tailed noise model).

    Scale parameter equals sigma (matching nominal Gaia CCD noise in the core while
    down-weighting >3-sigma CCD glitches smoothly).
    """
    z = resid / sigma
    const = gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    return float(np.sum(const - np.log(sigma) - 0.5 * (nu + 1.0) * np.log1p((z * z) / nu)))


def solve_wls(
    X: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    ridge: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Weighted least-squares solve with tiny Tikhonov regularization for numerical stability."""
    inv_s = 1.0 / sigma
    Xw = X * inv_s[:, None]
    yw = y * inv_s
    p = X.shape[1]
    gram = Xw.T @ Xw
    if ridge > 0.0:
        gram = gram + ridge * np.eye(p)
    rhs = Xw.T @ yw
    try:
        theta = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        theta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = y - X @ theta
    chi2 = float(np.sum((resid * inv_s) ** 2))
    return theta, resid, chi2


def solve_student_t_irls(
    X: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    nu: float = DEFAULT_STUDENT_NU,
    max_iter: int = 20,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Iteratively Reweighted Least Squares (IRLS) MAP estimate under a Student-t(nu) likelihood.

    Guaranteed monotone ascent on log_likelihood_student_t (EM interpretation of scale-mixture
    of normals). Immune to isolated 5-50 sigma CCD outliers!
    """
    theta, resid, _ = solve_wls(X, y, sigma)
    inv_s2 = 1.0 / (sigma * sigma)
    p = X.shape[1]
    eye_p = 1e-12 * np.eye(p)

    for _ in range(max_iter):
        z2 = (resid * resid) * inv_s2
        # EM precision weights w_i = (nu + 1) / (nu + z_i^2)
        w = (nu + 1.0) / (nu + z2)
        eff_w = w * inv_s2
        Xw = X * eff_w[:, None]
        gram = X.T @ Xw + eye_p
        rhs = X.T @ (eff_w * y)
        try:
            theta_new = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            break
        diff = float(np.max(np.abs(theta_new - theta)))
        theta = theta_new
        resid = y - X @ theta
        if diff < tol:
            break

    ll_t = log_likelihood_student_t(resid, sigma, nu=nu)
    return theta, resid, ll_t


def compute_bic(log_like: float, n_params: int, n_obs: int) -> float:
    """Bayesian Information Criterion: BIC = k * ln(N) - 2 * ln(L)."""
    return float(n_params * math.log(max(n_obs, 1)) - 2.0 * log_like)


def compute_aicc(log_like: float, n_params: int, n_obs: int) -> float:
    """Small-sample corrected Akaike Information Criterion."""
    aic = 2.0 * n_params - 2.0 * log_like
    denom = max(n_obs - n_params - 1, 1)
    return float(aic + (2.0 * n_params * (n_params + 1)) / denom)
