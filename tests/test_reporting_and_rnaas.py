"""Tests for Discovery Release Pack: RNAAS LaTeX generator/linter, outreach brief, Zenodo bundle, dashboard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from star_finder.reporting.bundle import verify_bundle_checksums
from star_finder.reporting.dashboard import build_triage_dashboard
from star_finder.reporting.release_pack import confirm_and_package_finalist
from star_finder.reporting.rnaas import (
    GAIA_DR4_ACKNOWLEDGMENT,
    generate_rnaas_manuscript,
    lint_rnaas_manuscript,
)
from star_finder.schemas import AuthorProfile
from star_finder.sim.gaia_sim import simulate_target
from star_finder.vetting.harness import VettingHarness
from star_finder.vetting.novelty import OfflineNullBackend


def test_discovery_release_pack_figure_and_table_modes(tmp_path: Path) -> None:
    rng = np.random.default_rng(909)
    harness = VettingHarness()
    author = AuthorProfile(
        name="Ada Lovelace",
        affiliation="Independent Observatory",
        email="ada@example.org",
        orcid="0000-0002-1825-0097",
    )

    # 1. Exoplanet finalist -> RNAAS figure mode
    ep_target = simulate_target("exoplanet_1p", "REL_EXO_01", rng)
    ep_dossier, ep_pgram = harness.screen_source(ep_target.epochs, ep_target.metadata)
    assert ep_dossier.passed_all_gates

    res_ep = confirm_and_package_finalist(
        epochs=ep_target.epochs,
        dossier=ep_dossier,
        output_root=tmp_path,
        archive_backend=OfflineNullBackend(),
        author=author,
        display_item="figure",
        pgram=ep_pgram,
        mcmc_walkers=24,
        mcmc_steps=600,
        mcmc_burn=240,
    )
    assert res_ep.promoted_for_reporting is True
    assert res_ep.rnaas_lint is not None and res_ep.rnaas_lint.passed is True, res_ep.rnaas_lint.errors
    assert res_ep.rnaas_lint.total_words <= 1500
    assert res_ep.rnaas_lint.abstract_words <= 150
    assert res_ep.rnaas_lint.n_figures == 1 and res_ep.rnaas_lint.n_tables == 0
    assert res_ep.rnaas_lint.has_gaia_acknowledgment is True
    assert res_ep.rnaas_lint.has_linenumbers is False
    assert res_ep.outreach_path is not None and res_ep.outreach_path.exists()
    assert "HARPS" in res_ep.outreach_path.read_text(encoding="utf-8")

    # Verify Zenodo bundle SHA-256 integrity and CITATION.cff
    assert res_ep.bundle_zip_path is not None and res_ep.bundle_zip_path.exists()
    ok, errs = verify_bundle_checksums(res_ep.bundle_zip_path)
    assert ok is True, errs
    assert (res_ep.finding_dir / "CITATION.cff").exists()

    # 2. Dormant BH finalist -> RNAAS table mode
    bh_target = simulate_target("dormant_bh", "REL_BH_01", rng)
    bh_dossier, bh_pgram = harness.screen_source(bh_target.epochs, bh_target.metadata)
    assert bh_dossier.passed_all_gates

    res_bh = confirm_and_package_finalist(
        epochs=bh_target.epochs,
        dossier=bh_dossier,
        output_root=tmp_path,
        archive_backend=OfflineNullBackend(),
        author=author,
        display_item="table",
        pgram=bh_pgram,
        mcmc_walkers=24,
        mcmc_steps=600,
        mcmc_burn=240,
    )
    assert res_bh.promoted_for_reporting is True
    assert res_bh.rnaas_lint is not None and res_bh.rnaas_lint.passed is True, res_bh.rnaas_lint.errors
    assert res_bh.rnaas_lint.n_figures == 0 and res_bh.rnaas_lint.n_tables == 1
    assert "SB2" in res_bh.outreach_path.read_text(encoding="utf-8")

    # 3. Run-level triage dashboard
    dash_path, funnel_path = build_triage_dashboard([res_ep.dossier, res_bh.dossier], tmp_path)
    assert dash_path.exists() and funnel_path.exists()
    dash_txt = dash_path.read_text(encoding="utf-8")
    assert "REL_EXO_01" in dash_txt and "REL_BH_01" in dash_txt


def test_rnaas_refuses_rejected_candidate_and_linter_catches_violations(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    harness = VettingHarness()
    bad_target = simulate_target("impostor_twin_binary", "BAD_TWIN_01", rng)
    bad_dossier, _ = harness.screen_source(bad_target.epochs, bad_target.metadata)
    assert not bad_dossier.passed_all_gates

    with pytest.raises(ValueError, match="Refusing to generate RNAAS manuscript"):
        generate_rnaas_manuscript(bad_dossier, tmp_path)

    # Deliberately create a non-compliant TeX file with 2 display items, linenumbers, missing ack, and overclaim
    bad_tex = tmp_path / "bad.tex"
    bad_tex.write_text(
        r"""\documentclass[linenumbers]{aastex7}
\begin{document}
\begin{abstract}This is a confirmed planet discovery.\end{abstract}
\begin{figure}\end{figure}
\begin{deluxetable}{lc}\end{deluxetable}
\end{document}
""",
        encoding="utf-8",
    )
    lint = lint_rnaas_manuscript(bad_tex)
    assert lint.passed is False
    assert lint.has_linenumbers is True
    assert lint.has_gaia_acknowledgment is False
    assert len(lint.overclaim_hits) >= 1
    assert (lint.n_figures + lint.n_tables) == 2
    assert GAIA_DR4_ACKNOWLEDGMENT not in bad_tex.read_text(encoding="utf-8")
