"""ROC / FPR threshold sweep over epochalypse or expanded synthetic Gaia DR4 calibration suites."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from star_finder.schemas import EpochData, SourceMetadata
from star_finder.sim.gaia_sim import simulate_target
from star_finder.vetting.harness import HarnessConfig, VettingHarness


@dataclass
class CalibrationPoint:
    min_delta_bic_student: float
    max_fap: float
    true_positives: int
    false_positives: int
    total_positives: int
    total_negatives: int
    recall: float
    fpr: float
    precision: float


@dataclass
class CalibrationReport:
    target_max_fpr: float
    recommended_config: dict
    best_point: CalibrationPoint
    grid: list[CalibrationPoint]


def run_roc_calibration(
    samples: list[tuple[EpochData, SourceMetadata, bool]],
    target_max_fpr: float = 0.005,
    bic_grid: tuple[float, ...] = (15.0, 20.0, 25.0, 32.0, 40.0),
    fap_grid: tuple[float, ...] = (0.02, 0.015, 0.01),
    output_dir: str | Path | None = None,
    n_permutations: int = 120,
) -> CalibrationReport:
    """Evaluate raw model + gate metrics once per sample, then sweep thresholds to lock FPR <= target_max_fpr."""
    base_cfg = HarnessConfig(
        min_delta_bic_student=min(bic_grid),
        max_fap=max(fap_grid),
        n_permutations=n_permutations,
    )
    harness = VettingHarness(base_cfg)

    evaluated: list[tuple[bool, float, float, bool]] = []
    for epochs, meta, is_true_disc in samples:
        dossier, _ = harness.screen_source(epochs, meta)
        d_bic = dossier.model_comparison.delta_bic_h1_vs_h0
        g1, g2, g3, g4 = dossier.gates
        emp_fap = float(g2.metrics.get("empirical_fap", 1.0))
        # Structural vetoes independent of BIC/FAP threshold (jackknife, holdout, scan, binary impostor)
        holdout_ok = (not g2.metrics.get("holdout_applicable", False)) or (
            float(g2.metrics.get("holdout_delta_ll_student", 0.0)) >= base_cfg.min_holdout_delta_ll
        )
        jk_ok = float(g1.metrics.get("jackknife_delta_ll_student", 0.0)) >= base_cfg.min_jackknife_delta_ll
        structural_ok = jk_ok and holdout_ok and g3.passed and g4.passed
        evaluated.append((is_true_disc, d_bic, emp_fap, structural_ok))

    total_pos = sum(1 for is_p, *_ in evaluated if is_p)
    total_neg = sum(1 for is_p, *_ in evaluated if not is_p)

    points: list[CalibrationPoint] = []
    for min_bic in bic_grid:
        for max_fap in fap_grid:
            tp = fp = 0
            for is_p, d_bic, emp_fap, structural_ok in evaluated:
                pred = structural_ok and (d_bic >= min_bic) and (emp_fap <= max_fap)
                if pred and is_p:
                    tp += 1
                elif pred and not is_p:
                    fp += 1
            recall = (tp / total_pos) if total_pos else 0.0
            fpr = (fp / total_neg) if total_neg else 0.0
            precision = (tp / (tp + fp)) if (tp + fp) else 1.0
            points.append(
                CalibrationPoint(
                    min_delta_bic_student=min_bic,
                    max_fap=max_fap,
                    true_positives=tp,
                    false_positives=fp,
                    total_positives=total_pos,
                    total_negatives=total_neg,
                    recall=round(recall, 4),
                    fpr=round(fpr, 4),
                    precision=round(precision, 4),
                )
            )

    eligible = [p for p in points if p.fpr <= target_max_fpr]
    if eligible:
        # Highest recall, then lowest FPR, then strictest (highest) BIC threshold for safety margin
        best = max(eligible, key=lambda p: (p.recall, -p.fpr, p.min_delta_bic_student))
    else:
        best = min(points, key=lambda p: (p.fpr, -p.recall))

    rec_cfg = asdict(
        HarnessConfig(
            min_delta_bic_student=best.min_delta_bic_student,
            max_fap=best.max_fap,
        )
    )
    report = CalibrationReport(
        target_max_fpr=target_max_fpr,
        recommended_config=rec_cfg,
        best_point=best,
        grid=points,
    )

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "calibration_report.json").write_text(
            json.dumps(
                {
                    "target_max_fpr": report.target_max_fpr,
                    "best_point": asdict(report.best_point),
                    "recommended_config": report.recommended_config,
                    "grid": [asdict(p) for p in report.grid],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (out / "harness_thresholds.json").write_text(json.dumps(rec_cfg, indent=2), encoding="utf-8")

    return report


def build_synthetic_calibration_set(
    n_nulls: int = 20,
    n_impostors: int = 12,
    n_discoveries: int = 12,
    seed: int = 20261201,
) -> list[tuple[EpochData, SourceMetadata, bool]]:
    """Build an expanded synthetic calibration set when local epochalypse Parquet shards are absent."""
    rng = np.random.default_rng(seed)
    items: list[tuple[EpochData, SourceMetadata, bool]] = []
    idx = 1

    for _ in range(n_nulls):
        arch = "null_clean" if idx % 3 != 0 else "null_ccd_outlier"
        t = simulate_target(arch, f"CAL_{idx:04d}_{arch.upper()}", rng)
        items.append((t.epochs, t.metadata, False))
        idx += 1

    for _ in range(n_impostors):
        arch = "impostor_scan_harmonic" if idx % 2 == 0 else "impostor_twin_binary"
        t = simulate_target(arch, f"CAL_{idx:04d}_{arch.upper()}", rng)
        items.append((t.epochs, t.metadata, False))
        idx += 1

    disc_cycle = ["exoplanet_1p", "exoplanet_1p", "exoplanet_2p_resonant", "dormant_ns", "dormant_bh"]
    for j in range(n_discoveries):
        arch = disc_cycle[j % len(disc_cycle)]
        t = simulate_target(arch, f"CAL_{idx:04d}_{arch.upper()}", rng)
        items.append((t.epochs, t.metadata, True))
        idx += 1

    return items
