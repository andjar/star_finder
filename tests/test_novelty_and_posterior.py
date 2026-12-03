"""Tests for Gate 5 archival novelty cross-match and emcee Bayesian MCMC posterior confirmation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from star_finder.models.fitter import run_model_competition
from star_finder.models.posterior import run_mcmc_posterior, write_exoplanetlab_runner
from star_finder.schemas import NoveltyStatus
from star_finder.sim.gaia_sim import simulate_target
from star_finder.vetting.novelty import evaluate_novelty_gate


class _StubArchiveBackend:
    def __init__(
        self,
        planets: list[dict[str, Any]] | None = None,
        tois: list[dict[str, Any]] | None = None,
        simbad: dict[str, Any] | None = None,
        vizier_bins: list[str] | None = None,
        vizier_accels: list[str] | None = None,
        arxiv: list[dict[str, Any]] | None = None,
    ) -> None:
        self._planets = planets or []
        self._tois = tois or []
        self._simbad = simbad
        self._vizier_bins = vizier_bins or []
        self._vizier_accels = vizier_accels or []
        self._arxiv = arxiv or []
        self.calls = 0

    def query_exoplanet_archive(self, ra_deg: float, dec_deg: float, radius_arcsec: float) -> list[dict[str, Any]]:
        self.calls += 1
        return self._planets

    def query_tess_tois(self, ra_deg: float, dec_deg: float, radius_arcsec: float) -> list[dict[str, Any]]:
        return self._tois

    def query_simbad(
        self, source_id: str, ra_deg: float, dec_deg: float, radius_arcsec: float
    ) -> dict[str, Any] | None:
        return self._simbad

    def query_vizier_catalogs(
        self, ra_deg: float, dec_deg: float, radius_arcsec: float
    ) -> tuple[list[str], list[str]]:
        return self._vizier_bins, self._vizier_accels

    def query_arxiv_preprints(self, identifiers: list[str]) -> list[dict[str, Any]]:
        return self._arxiv


def test_gate5_novelty_all_five_outcomes_and_cache(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    target = simulate_target("exoplanet_1p", "NOV_TEST_1", rng)
    comp, _, _ = run_model_competition(target.epochs, target.metadata)
    fitted_p = comp.h1_kepler.components[0].period_days

    # 1. Clean novel candidate (with prior HGCA acceleration + TESS TOI context)
    b_novel = _StubArchiveBackend(
        simbad={
            "main_id": "GJ 9999",
            "otype": "PM*",
            "otypes": "PM*|*",
            "aliases": ["GJ 9999", "TIC 123456"],
            "bibcode_count": 3,
        },
        tois=[{"toi": "9999.01", "tic_id": "123456", "disposition": "PC", "period_days": 8.2}],
        vizier_accels=["Kervella2022_PMa"],
    )
    g5, cross = evaluate_novelty_gate(target.metadata, comp, backend=b_novel, cache_dir=tmp_path / "c1")
    assert g5.passed is True
    assert cross.novelty_status == NoveltyStatus.NOVEL_CANDIDATE
    assert "Kervella2022_PMa" in cross.prior_accelerations
    assert len(cross.tess_tois) == 1
    assert "arXiv" in cross.manual_check_links and "SIMBAD" in cross.manual_check_links
    assert b_novel.calls == 1

    # Cache hit avoids re-querying backend
    g5_cached, cross_cached = evaluate_novelty_gate(target.metadata, comp, backend=b_novel, cache_dir=tmp_path / "c1")
    assert g5_cached.passed is True
    assert cross_cached.novelty_status == NoveltyStatus.NOVEL_CANDIDATE
    assert b_novel.calls == 1

    # 2. New outer companion in a known inner-planet system
    b_multi = _StubArchiveBackend(
        planets=[{"pl_name": "TOI-9999 b", "hostname": "TOI-9999", "period_days": 12.4, "discovery_method": "Transit"}]
    )
    g5_m, cross_m = evaluate_novelty_gate(target.metadata, comp, backend=b_multi)
    assert g5_m.passed is True
    assert cross_m.novelty_status == NoveltyStatus.NEW_COMPANION_IN_KNOWN_SYSTEM

    # 3. Already-known planet recovery (matching period within 25%)
    b_known = _StubArchiveBackend(
        planets=[{"pl_name": "HD 9999 b", "hostname": "HD 9999", "period_days": fitted_p * 1.04, "discovery_method": "RV"}]
    )
    g5_k, cross_k = evaluate_novelty_gate(target.metadata, comp, backend=b_known)
    assert g5_k.passed is False
    assert cross_k.novelty_status == NoveltyStatus.KNOWN_PLANET_RECOVERY

    # 4. Known binary veto (SIMBAD SB* or VizieR WDS)
    b_bin = _StubArchiveBackend(
        simbad={"main_id": "HD 8888", "otype": "SB*", "otypes": "SB*|*", "bibcode_count": 15},
        vizier_bins=["WDS"],
    )
    g5_b, cross_b = evaluate_novelty_gate(target.metadata, comp, backend=b_bin)
    assert g5_b.passed is False
    assert cross_b.novelty_status == NoveltyStatus.KNOWN_BINARY_VETO

    # 5. Same-week arXiv preprint conflict veto!
    b_preprint = _StubArchiveBackend(
        simbad={"main_id": "GJ 7777", "otype": "PM*", "otypes": "PM*", "bibcode_count": 1},
        arxiv=[
            {
                "matched_id": "GJ 7777",
                "title": "A Giant Exoplanet Orbiting GJ 7777 in Gaia DR4",
                "published": "2026-12-03",
                "url": "https://arxiv.org/abs/2612.01234",
                "is_companion_paper": True,
            }
        ],
    )
    g5_p, cross_p = evaluate_novelty_gate(target.metadata, comp, backend=b_preprint)
    assert g5_p.passed is False
    assert cross_p.novelty_status == NoveltyStatus.RECENT_PREPRINT_FOUND


def test_mcmc_posterior_recovery_exoplanet_and_bh(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)

    # 1. Exoplanet posterior
    ep_target = simulate_target("exoplanet_1p", "MCMC_PLANET", rng)
    comp_ep, _, _ = run_model_competition(ep_target.epochs, ep_target.metadata)
    corner_ep = tmp_path / "planet_corner.png"
    post_ep = run_mcmc_posterior(
        ep_target.epochs,
        ep_target.metadata,
        comp_ep.h1_kepler.components[0],
        n_walkers=24,
        n_steps=600,
        n_burn=240,
        seed=42,
        corner_plot_path=corner_ep,
    )
    assert post_ep.converged is True
    assert post_ep.max_rhat <= 1.10
    assert corner_ep.exists()
    assert len(post_ep.next_rv_quadrature_utc) == 3
    assert all(mjd > 61376.0 for mjd in post_ep.next_rv_quadrature_mjd)

    true_p = ep_target.truth_params["period_days"]
    assert abs(post_ep.period_days.median - true_p) / true_p < 0.05

    # 2. Dormant Black Hole posterior
    bh_target = simulate_target("dormant_bh", "MCMC_BH", rng)
    comp_bh, _, _ = run_model_competition(bh_target.epochs, bh_target.metadata)
    post_bh = run_mcmc_posterior(
        bh_target.epochs,
        bh_target.metadata,
        comp_bh.h1_kepler.components[0],
        n_walkers=24,
        n_steps=600,
        n_burn=240,
        seed=43,
    )
    assert post_bh.converged is True
    assert abs(post_bh.period_days.median - 520.0) / 520.0 < 0.05
    assert 7.0 <= post_bh.m2_min_msun.median <= 11.5

    script = write_exoplanetlab_runner("MCMC_BH", tmp_path)
    assert script.exists()
    assert "exoplanetlab" in script.read_text(encoding="utf-8")
