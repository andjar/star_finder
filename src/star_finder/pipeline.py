"""Parallel batch screening pipeline and blind synthetic benchmark runner."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from star_finder.io.gaia_dr4 import export_for_exoplanetlab, load_epoch_csv
from star_finder.reporting.dashboard import build_triage_dashboard
from star_finder.reporting.dossier import write_vetting_dossier
from star_finder.schemas import EpochData, SourceMetadata, VettingDossier
from star_finder.sim.gaia_sim import SimulatedTarget, generate_benchmark_suite
from star_finder.vetting.harness import HarnessConfig, VettingHarness


@dataclass
class BenchmarkMetrics:
    """Quantitative blind-recovery and false-positive calibration metrics."""

    n_total: int
    n_true_discoveries: int
    n_true_nulls_and_impostors: int
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    recall: float
    precision: float
    false_positive_rate: float
    per_target_rows: list[dict]


def _worker_screen(args: tuple[dict, dict, HarnessConfig, str | None]) -> dict:
    """Top-level picklable worker function for multiprocessing."""
    ep_dict, meta_dict, cfg, dossier_dir = args
    epochs = EpochData.model_validate(ep_dict)
    meta = SourceMetadata.model_validate(meta_dict)
    harness = VettingHarness(cfg)
    dossier, pgram = harness.screen_source(epochs, meta)
    if dossier_dir is not None and dossier.passed_all_gates:
        out = Path(dossier_dir)
        write_vetting_dossier(dossier, out / "dossiers", epochs=epochs, pgram=pgram)
        export_for_exoplanetlab(epochs, meta, out / "exoplanetlab_exports")
    return dossier.model_dump()


def run_benchmark(
    output_dir: str | Path | None = None,
    seed: int = 20261202,
    config: HarnessConfig | None = None,
    write_dossiers: bool = True,
) -> tuple[BenchmarkMetrics, list[VettingDossier]]:
    """Run the blind 16-star Gaia DR4 falsification benchmark (nulls, impostors, planets, NS/BH)."""
    targets: list[SimulatedTarget] = generate_benchmark_suite(seed=seed)
    harness = VettingHarness(config or HarnessConfig())

    out_path = Path(output_dir) if output_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    dossiers: list[VettingDossier] = []
    rows: list[dict] = []
    tp = fp = fn = tn = 0

    for target in targets:
        dossier, pgram = harness.screen_source(target.epochs, target.metadata)
        dossiers.append(dossier)

        predicted_pos = dossier.passed_all_gates
        if target.truth_is_discovery and predicted_pos:
            tp += 1
        elif (not target.truth_is_discovery) and predicted_pos:
            fp += 1
        elif target.truth_is_discovery and (not predicted_pos):
            fn += 1
        else:
            tn += 1

        if out_path is not None and write_dossiers and predicted_pos:
            write_vetting_dossier(dossier, out_path / "dossiers", epochs=target.epochs, pgram=pgram)
            export_for_exoplanetlab(target.epochs, target.metadata, out_path / "exoplanetlab_exports")

        c0 = dossier.model_comparison.h1_kepler.components[0]
        rows.append(
            {
                "source_id": target.metadata.source_id,
                "truth_archetype": target.truth_archetype,
                "truth_is_discovery": target.truth_is_discovery,
                "passed_all_gates": predicted_pos,
                "classification": dossier.classification.value,
                "tier": dossier.confidence_tier,
                "best_model": dossier.model_comparison.best_model_name,
                "period_days": round(c0.period_days, 1),
                "m2_min_mjup": round(c0.m2_min_mjup or 0.0, 2),
                "m2_min_msun": round(c0.m2_min_msun or 0.0, 4),
                "dBIC_H0": round(dossier.model_comparison.delta_bic_h1_vs_h0, 1),
                "dBIC_scan": round(dossier.model_comparison.delta_bic_h1_vs_h_scan, 1),
                "rejection_reasons": "; ".join(dossier.rejection_reasons),
            }
        )

    n_pos = tp + fn
    n_neg = fp + tn
    metrics = BenchmarkMetrics(
        n_total=len(targets),
        n_true_discoveries=n_pos,
        n_true_nulls_and_impostors=n_neg,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        true_negatives=tn,
        recall=(tp / n_pos) if n_pos else 0.0,
        precision=(tp / (tp + fp)) if (tp + fp) else 1.0,
        false_positive_rate=(fp / n_neg) if n_neg else 0.0,
        per_target_rows=rows,
    )

    if out_path is not None:
        pd.DataFrame(rows).to_csv(out_path / "benchmark_summary.csv", index=False)
        build_triage_dashboard(dossiers, out_path)
        (out_path / "benchmark_metrics.json").write_text(
            json.dumps(
                {
                    "n_total": metrics.n_total,
                    "true_positives": tp,
                    "false_positives": fp,
                    "false_negatives": fn,
                    "true_negatives": tn,
                    "recall": round(metrics.recall, 4),
                    "precision": round(metrics.precision, 4),
                    "false_positive_rate": round(metrics.false_positive_rate, 4),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return metrics, dossiers


def screen_directory(
    data_dir: str | Path,
    metadata_csv: str | Path,
    output_dir: str | Path,
    workers: int = 4,
    config: HarnessConfig | None = None,
) -> list[VettingDossier]:
    """Screen a directory of Gaia DR4 epoch_astrometry CSV files paired with a catalog metadata CSV."""
    d_path = Path(data_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cfg = config or HarnessConfig()

    meta_df = pd.read_csv(metadata_csv)
    jobs: list[tuple[dict, dict, HarnessConfig, str | None]] = []

    for _, row in meta_df.iterrows():
        sid = str(row["source_id"])
        csv_candidates = [
            d_path / f"{sid}.csv",
            d_path / f"{sid}_epoch_astrometry.csv",
        ]
        csv_file = next((p for p in csv_candidates if p.exists()), None)
        if csv_file is None:
            continue
        epochs = load_epoch_csv(csv_file, source_id=sid)
        meta = SourceMetadata(
            source_id=sid,
            ra_deg=float(row.get("ra", row.get("ra_deg", 0.0))),
            dec_deg=float(row.get("dec", row.get("dec_deg", 0.0))),
            parallax_mas=float(row.get("parallax", row.get("parallax_mas", 10.0))),
            parallax_error_mas=float(row.get("parallax_error", row.get("parallax_error_mas", 0.05))),
            phot_g_mean_mag=float(row.get("phot_g_mean_mag", 12.0)),
            bp_rp=float(row.get("bp_rp", 1.5)),
            host_mass_msun=float(row.get("host_mass_msun", 0.6)),
            ruwe=float(row.get("ruwe", 1.0)),
            visibility_periods_used=int(row.get("visibility_periods_used", 20)),
            ipd_frac_multi_peak=float(row.get("ipd_frac_multi_peak", 0.0)),
            ipd_gof_harmonic_amplitude=float(row.get("ipd_gof_harmonic_amplitude", 0.0)),
            spurious_signal_score=float(row.get("spurious_signal_score", 0.0)),
            rv_amplitude_robust_kms=(
                None
                if pd.isna(row.get("rv_amplitude_robust", row.get("rv_amplitude_robust_kms", float("nan"))))
                else float(row.get("rv_amplitude_robust", row.get("rv_amplitude_robust_kms")))
            ),
            rvs_nb_transits=int(row.get("rv_nb_transits", row.get("rvs_nb_transits", 0))),
            rvs_sb2_flag=bool(row.get("rvs_sb2_flag", False)),
        )
        jobs.append((epochs.model_dump(), meta.model_dump(), cfg, str(out_path)))

    if workers <= 1 or len(jobs) <= 1:
        raw_results = [_worker_screen(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            raw_results = list(pool.map(_worker_screen, jobs))

    dossiers = [VettingDossier.model_validate(r) for r in raw_results]
    summary_rows = [
        {
            "source_id": d.source_id,
            "passed_all_gates": d.passed_all_gates,
            "classification": d.classification.value,
            "tier": d.confidence_tier,
            "best_model": d.model_comparison.best_model_name,
            "dBIC_H0": round(d.model_comparison.delta_bic_h1_vs_h0, 1),
            "summary": d.summary_note,
        }
        for d in dossiers
    ]
    pd.DataFrame(summary_rows).to_csv(out_path / "screening_summary.csv", index=False)
    build_triage_dashboard(dossiers, out_path)
    return dossiers
