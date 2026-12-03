"""End-to-end finalist confirmation & Discovery Release Pack orchestrator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from star_finder.io.gaia_dr4 import export_for_exoplanetlab
from star_finder.models.fitter import PeriodogramResult, circular_thiele_innes_periodogram
from star_finder.models.posterior import run_mcmc_posterior, write_exoplanetlab_runner
from star_finder.reporting.bundle import create_reproducibility_bundle
from star_finder.reporting.dossier import write_vetting_dossier
from star_finder.reporting.outreach import generate_outreach_packet
from star_finder.reporting.rnaas import (
    RnaasLintReport,
    generate_rnaas_manuscript,
    load_author_profile,
)
from star_finder.schemas import AuthorProfile, EpochData, NoveltyStatus, VettingDossier
from star_finder.vetting.novelty import ArchiveBackend, evaluate_novelty_gate

import numpy as np


@dataclass
class ReleasePackResult:
    """Outputs produced when confirming and packaging a surviving discovery finalist."""

    source_id: str
    finding_dir: Path
    dossier: VettingDossier
    promoted_for_reporting: bool
    rnaas_tex_path: Path | None = None
    rnaas_lint: RnaasLintReport | None = None
    outreach_path: Path | None = None
    bundle_zip_path: Path | None = None
    block_reason: str | None = None


def confirm_and_package_finalist(
    epochs: EpochData,
    dossier: VettingDossier,
    output_root: str | Path,
    archive_backend: ArchiveBackend | None = None,
    author: AuthorProfile | None = None,
    display_item: Literal["figure", "table"] = "figure",
    pgram: PeriodogramResult | None = None,
    mcmc_walkers: int = 24,
    mcmc_steps: int = 600,
    mcmc_burn: int = 240,
    seed: int = 42,
) -> ReleasePackResult:
    """Run Gate 5 archival novelty + emcee MCMC confirmation + full Discovery Release Pack."""
    finding_dir = Path(output_root) / "findings" / dossier.source_id
    finding_dir.mkdir(parents=True, exist_ok=True)
    auth = author or load_author_profile()

    # Copy/update dossier so input object is not mutated unexpectedly
    updated = dossier.model_copy(deep=True)

    # 1. Gate 5: Archival novelty & binary cross-match
    g5, cross = evaluate_novelty_gate(
        metadata=updated.metadata,
        comparison=updated.model_comparison,
        backend=archive_backend,
        cache_dir=Path(output_root) / "novelty_cache",
    )
    updated.archival_novelty = cross
    updated.gates = [g for g in updated.gates if g.gate_name != g5.gate_name] + [g5]
    if not g5.passed:
        updated.passed_all_gates = False
        updated.rejection_reasons.extend(g5.reasons)
        (finding_dir / f"{updated.source_id}_dossier.json").write_text(
            json.dumps(updated.model_dump(), indent=2), encoding="utf-8"
        )
        return ReleasePackResult(
            source_id=updated.source_id,
            finding_dir=finding_dir,
            dossier=updated,
            promoted_for_reporting=False,
            block_reason=f"Blocked by Gate 5 archival novelty: {cross.novelty_status.value}",
        )

    # 2. Bayesian MCMC Posterior Confirmation
    init_comp = updated.model_comparison.h1_kepler.components[0]
    corner_path = finding_dir / f"{updated.source_id}_corner.png"
    posterior = run_mcmc_posterior(
        epochs=epochs,
        metadata=updated.metadata,
        init_component=init_comp,
        n_walkers=mcmc_walkers,
        n_steps=mcmc_steps,
        n_burn=mcmc_burn,
        seed=seed,
        corner_plot_path=corner_path,
    )
    updated.posterior = posterior
    (finding_dir / "posterior_summary.json").write_text(
        json.dumps(posterior.model_dump(), indent=2), encoding="utf-8"
    )

    # 3. Export standardized epoch table + ExoPlanetLab cross-verification script + diagnostic plot
    export_for_exoplanetlab(epochs, updated.metadata, finding_dir)
    write_exoplanetlab_runner(updated.source_id, finding_dir)

    if pgram is None:
        pgram = circular_thiele_innes_periodogram(
            np.asarray(epochs.obs_time_tcb_yr, dtype=np.float64),
            np.asarray(epochs.centroid_pos_al_mas, dtype=np.float64),
            np.asarray(epochs.centroid_pos_error_al_mas, dtype=np.float64),
            np.asarray(epochs.scan_pos_angle_rad, dtype=np.float64),
            np.asarray(epochs.parallax_factor_al, dtype=np.float64),
            n_grid=220,
        )
    write_vetting_dossier(updated, finding_dir, epochs=epochs, pgram=pgram)

    if not posterior.converged:
        return ReleasePackResult(
            source_id=updated.source_id,
            finding_dir=finding_dir,
            dossier=updated,
            promoted_for_reporting=False,
            block_reason=(
                f"MCMC did not converge (split-Rhat={posterior.max_rhat:.3f}, ESS={posterior.min_ess:.1f}); "
                "re-run with more steps before generating RNAAS draft."
            ),
        )

    # 4. Generate RNAAS LaTeX manuscript + linter, outreach packet, and Zenodo bundle
    tex_path, _, lint = generate_rnaas_manuscript(
        dossier=updated,
        output_dir=finding_dir,
        author=auth,
        display_item=display_item,
        figure_filename=f"{updated.source_id}_diagnostic.png",
    )
    outreach_path = generate_outreach_packet(dossier=updated, output_dir=finding_dir, author=auth)
    bundle_path = create_reproducibility_bundle(finding_dir, updated, author=auth)

    return ReleasePackResult(
        source_id=updated.source_id,
        finding_dir=finding_dir,
        dossier=updated,
        promoted_for_reporting=True,
        rnaas_tex_path=tex_path,
        rnaas_lint=lint,
        outreach_path=outreach_path,
        bundle_zip_path=bundle_path,
    )
