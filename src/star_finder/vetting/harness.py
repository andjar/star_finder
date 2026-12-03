"""Unified deterministic 4-gate VettingHarness orchestrating model competition and empirical vetoes."""

from __future__ import annotations

from dataclasses import dataclass

from star_finder.models.fitter import PeriodogramResult, run_model_competition
from star_finder.schemas import CandidateClass, EpochData, SourceMetadata, VettingDossier
from star_finder.vetting.astrophysics import evaluate_astrophysics_gate
from star_finder.vetting.null_tests import evaluate_null_and_holdout_gate
from star_finder.vetting.robustness import evaluate_robustness_gate
from star_finder.vetting.spurious import evaluate_spurious_signal_gate


@dataclass
class HarnessConfig:
    """Configurable deterministic thresholds for the 4-gate falsification harness."""

    n_periodogram_grid: int = 300
    n_permutations: int = 150
    try_two_planet: bool = True
    min_delta_bic_student: float = 20.0
    min_delta_bic_vs_scan: float = 15.0
    min_delta_bic_vs_accel: float = 15.0
    min_jackknife_delta_ll: float = 10.0
    max_fap: float = 0.015
    min_holdout_delta_ll: float = 1.0
    max_cmd_overluminosity_mag: float = 0.45
    rng_seed: int = 42


class VettingHarness:
    """End-to-end empirical falsification harness for Gaia DR4 astrometric candidates."""

    def __init__(self, config: HarnessConfig | None = None) -> None:
        self.config = config or HarnessConfig()

    def screen_source(
        self,
        epochs: EpochData,
        metadata: SourceMetadata,
    ) -> tuple[VettingDossier, PeriodogramResult]:
        """Run full model competition and all four deterministic rejection gates on one star."""
        cfg = self.config
        comparison, pgram, best_orbit1 = run_model_competition(
            epochs=epochs,
            metadata=metadata,
            try_two_planet=cfg.try_two_planet,
            n_periodogram_grid=cfg.n_periodogram_grid,
        )

        # Short-circuit cleanly for obvious single-star nulls to keep screening fast and clean,
        # while still recording Gate 1 metrics for full auditability.
        g1 = evaluate_robustness_gate(
            epochs=epochs,
            comparison=comparison,
            best_orbit1=best_orbit1,
            min_delta_bic_student=cfg.min_delta_bic_student,
            min_jackknife_delta_ll=cfg.min_jackknife_delta_ll,
        )
        g2 = evaluate_null_and_holdout_gate(
            epochs=epochs,
            comparison=comparison,
            pgram=pgram,
            best_orbit1=best_orbit1,
            n_permutations=cfg.n_permutations,
            max_fap=cfg.max_fap,
            min_holdout_delta_ll=cfg.min_holdout_delta_ll,
            rng_seed=cfg.rng_seed,
        )
        g3 = evaluate_spurious_signal_gate(
            metadata=metadata,
            comparison=comparison,
            min_delta_bic_vs_scan=cfg.min_delta_bic_vs_scan,
        )
        g4, candidate_class = evaluate_astrophysics_gate(
            metadata=metadata,
            comparison=comparison,
            max_cmd_overluminosity_mag=cfg.max_cmd_overluminosity_mag,
        )

        gates = [g1, g2, g3, g4]
        all_passed = all(g.passed for g in gates)
        rejection_reasons = [r for g in gates if not g.passed for r in g.reasons]

        if not all_passed:
            # Distinguish clean single-star nulls from rejected impostors/artifacts
            if comparison.delta_bic_h1_vs_h0 < 8.0 and g3.passed and g4.passed:
                final_class = CandidateClass.SINGLE_STAR_NULL
            else:
                final_class = CandidateClass.REJECTED
            tier = "REJECTED"
        else:
            # Closed-orbit anti-impostor check: if H1 fails to beat polynomial acceleration
            # (H_acc7 / H_acc9) by min_delta_bic_vs_accel, demote to LONG_PERIOD_ACCELERATOR!
            bic_acc_best = min(comparison.h_acc7.bic_student_t, comparison.h_acc9.bic_student_t)
            dbic_vs_acc = bic_acc_best - comparison.h1_kepler.bic_student_t
            if (
                candidate_class in (CandidateClass.EXOPLANET_CANDIDATE, CandidateClass.BROWN_DWARF_CANDIDATE)
                and dbic_vs_acc < cfg.min_delta_bic_vs_accel
            ):
                final_class = CandidateClass.LONG_PERIOD_ACCELERATOR
            else:
                final_class = candidate_class
            if comparison.delta_bic_h1_vs_h0 >= 60.0 and (g2.metrics.get("empirical_fap", 1.0) <= 0.01):
                tier = "GOLD"
            elif comparison.delta_bic_h1_vs_h0 >= 35.0:
                tier = "SILVER"
            else:
                tier = "CANDIDATE"

        c0 = comparison.h1_kepler.components[0]
        note = (
            f"{final_class.value} [{tier}] | best={comparison.best_model_name} | "
            f"P={c0.period_days:.1f} d, e={c0.eccentricity:.2f}, a0={c0.a0_mas:.3f} mas, "
            f"M2_min={c0.m2_min_mjup:.2f} Mjup ({c0.m2_min_msun:.3f} Msun) | "
            f"dBIC_H0={comparison.delta_bic_h1_vs_h0:.1f}, dBIC_scan={comparison.delta_bic_h1_vs_h_scan:.1f}"
        )

        dossier = VettingDossier(
            source_id=metadata.source_id,
            classification=final_class,
            passed_all_gates=all_passed,
            confidence_tier=tier,
            metadata=metadata,
            model_comparison=comparison,
            gates=gates,
            rejection_reasons=rejection_reasons,
            summary_note=note,
        )
        return dossier, pgram
