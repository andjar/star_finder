"""Command-line interface for star_finder (benchmark, calibrate, fetch, screen, confirm, report, adql)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from star_finder.calibration.roc import build_synthetic_calibration_set, run_roc_calibration
from star_finder.hunter import StreamPruneHunter
from star_finder.io.epochalypse import load_epochalypse_parquet
from star_finder.io.gaia_dr4 import (
    ADQL_TEMPLATES,
    HIGHEST_ODDS_NICHES,
    GaiaDR4Client,
    get_adql_query,
    load_epoch_csv,
)
from star_finder.pipeline import run_benchmark, screen_directory
from star_finder.reporting.dashboard import build_triage_dashboard
from star_finder.reporting.release_pack import confirm_and_package_finalist
from star_finder.reporting.rnaas import lint_rnaas_manuscript, load_author_profile
from star_finder.schemas import VettingDossier
from star_finder.vetting.novelty import LiveAstroqueryBackend, OfflineNullBackend
from star_finder.web.server import create_dashboard_server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="star-finder",
        description="Gaia DR4 astrometric exoplanet & dormant compact-object discovery pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # benchmark command
    p_bench = sub.add_parser("benchmark", help="Run blind synthetic calibration & impostor rejection suite.")
    p_bench.add_argument("--output-dir", default="runs/benchmark_demo", help="Directory for dossiers & metrics.")
    p_bench.add_argument("--seed", type=int, default=20261202, help="RNG seed.")

    # calibrate command
    p_cal = sub.add_parser("calibrate", help="Run ROC threshold calibration on epochalypse Parquet or synthetic suite.")
    p_cal.add_argument("--output-dir", default="runs/calibration", help="Directory for calibration_report.json.")
    p_cal.add_argument("--target-fpr", type=float, default=0.005, help="Target upper bound on false-positive rate.")
    p_cal.add_argument("--epochs-0c", help="Optional epochalypse 0-companion epochs Parquet path.")
    p_cal.add_argument("--solutions-0c", help="Optional epochalypse 0-companion solutions Parquet path.")
    p_cal.add_argument("--epochs-1c", help="Optional epochalypse 1-companion epochs Parquet path.")
    p_cal.add_argument("--solutions-1c", help="Optional epochalypse 1-companion solutions Parquet path.")
    p_cal.add_argument("--max-per-class", type=int, default=40, help="Max systems per class to calibrate on.")

    # fetch command
    p_fetch = sub.add_parser("fetch", help="Query ESA Gaia DR4 TAP ADQL & download cached EPOCH_ASTROMETRY.")
    p_fetch.add_argument("--niche", choices=sorted(ADQL_TEMPLATES), default="nearby-mdwarfs")
    p_fetch.add_argument("--limit", type=int, default=500, help="Max catalog rows to pull from TAP.")
    p_fetch.add_argument("--output-dir", default="data/gaia_dr4_batch", help="Output directory for catalog & epochs.")
    p_fetch.add_argument("--chunk-size", type=int, default=50, help="DataLink source_ids per request.")
    p_fetch.add_argument("--catalog-only", action="store_true", help="Only fetch TAP metadata CSV, skip DataLink.")

    # screen command
    p_screen = sub.add_parser("screen", help="Screen a batch of Gaia DR4 epoch_astrometry CSV files.")
    p_screen.add_argument("--data-dir", required=True, help="Directory with <source_id>.csv epoch tables.")
    p_screen.add_argument("--metadata-csv", required=True, help="Catalog metadata CSV from Gaia DR4 ADQL.")
    p_screen.add_argument("--output-dir", default="runs/dr4_screen", help="Directory for output dossiers.")
    p_screen.add_argument("--workers", type=int, default=4, help="Parallel CPU worker processes.")

    # confirm command
    p_conf = sub.add_parser(
        "confirm",
        help="Run Gate 5 archival novelty + emcee MCMC + Discovery Release Pack (RNAAS, outreach, Zenodo zip).",
    )
    p_conf.add_argument("--run-dir", required=True, help="Screening/benchmark output dir containing dossiers/.")
    p_conf.add_argument("--source-id", help="Specific source_id to confirm (default: all surviving dossiers).")
    p_conf.add_argument("--display-item", choices=("figure", "table"), default="figure")
    p_conf.add_argument("--offline-mock", action="store_true", help="Skip live SIMBAD/VizieR/NEA network calls.")
    p_conf.add_argument("--mcmc-steps", type=int, default=600, help="emcee steps per walker.")
    p_conf.add_argument("--author-config", default="author_config.toml", help="Path to author_config.toml.")

    # report command
    p_rep = sub.add_parser("report", help="Rebuild triage dashboard and lint all generated RNAAS manuscripts.")
    p_rep.add_argument("--run-dir", required=True, help="Screening/benchmark output directory.")

    # adql command
    p_adql = sub.add_parser("adql", help="Print ready-to-run Gaia DR4 ESA TAP ADQL queries.")
    p_adql.add_argument("--niche", choices=sorted(ADQL_TEMPLATES), default="mdwarf-multiplanet-sweetspot")
    p_adql.add_argument("--limit", type=int, default=25000)

    # hunt command (--stream-prune low-disk highest-odds runner)
    p_hunt = sub.add_parser(
        "hunt",
        help="Run resumable low-disk (--stream-prune) Gaia DR4 hunt tuned for highest-odds niches.",
    )
    p_hunt.add_argument(
        "--niche",
        choices=sorted(ADQL_TEMPLATES) + ["highest-odds"],
        default="mdwarf-multiplanet-sweetspot",
        help="Target niche, or 'highest-odds' to run all 3 top-odds niches sequentially.",
    )
    p_hunt.add_argument("--run-dir", default="runs/live_dr4_hunt", help="Output/checkpoint directory.")
    p_hunt.add_argument("--limit", type=int, default=1000, help="Target stars per niche.")
    p_hunt.add_argument("--batch-size", type=int, default=25, help="Micro-batch size for fetch+screen+prune.")
    p_hunt.add_argument("--workers", type=int, default=8, help="Parallel CPU workers.")
    p_hunt.add_argument(
        "--stream-prune",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Delete rejected epoch CSVs immediately after screening (default: enabled).",
    )
    p_hunt.add_argument("--demo-sim", action="store_true", help="Run offline live simulation stream instead of ESA TAP.")
    p_hunt.add_argument(
        "--start-at",
        default=None,
        help="ISO-8601 start timestamp with timezone (e.g., 2026-12-02T12:00:00+01:00).",
    )
    p_hunt.add_argument(
        "--retry-minutes",
        type=float,
        default=10.0,
        help="Minutes to wait before retrying on ESA Gaia DR4 launch-day errors (default: 10).",
    )

    # dashboard command (local Mission Control Web UI)
    p_dash = sub.add_parser("dashboard", help="Launch local Mission Control Web Dashboard in your browser.")
    p_dash.add_argument("--host", default="127.0.0.1", help="Bind host (default localhost only).")
    p_dash.add_argument("--port", type=int, default=8765, help="HTTP port (default 8765).")
    p_dash.add_argument("--runs-root", default="runs", help="Directory containing screening runs.")
    p_dash.add_argument("--run", default=None, help="Initial run folder to display.")

    args = parser.parse_args(argv)

    if args.command == "adql":
        print(get_adql_query(args.niche, limit=args.limit))
        return 0

    if args.command == "hunt":
        niches_to_run = list(HIGHEST_ODDS_NICHES) if args.niche == "highest-odds" else [args.niche]
        for idx, niche in enumerate(niches_to_run):
            target_dir = Path(args.run_dir) / niche if len(niches_to_run) > 1 else Path(args.run_dir)
            hunter = StreamPruneHunter(
                run_dir=target_dir,
                niche=niche,
                target_limit=args.limit,
                batch_size=args.batch_size,
                workers=args.workers,
                stream_prune=args.stream_prune,
                demo_sim=args.demo_sim,
                start_at_iso=args.start_at if idx == 0 else None,
                retry_interval_seconds=args.retry_minutes * 60.0,
            )
            state = hunter.run()
            print(
                f"\n=== Hunt Finished [{niche}] ===\n"
                f"Screened: {state.screened_count} | Finalists: {state.survivor_count} | "
                f"Pruned CSVs: {state.pruned_files_count} ({state.bytes_reclaimed / 1024.0:.1f} KB saved) | "
                f"Disk: {state.disk_usage_mb:.2f} MB"
            )
        return 0

    if args.command == "dashboard":
        server, _ = create_dashboard_server(
            host=args.host,
            port=args.port,
            runs_root=args.runs_root,
            default_run=args.run,
        )
        url = f"http://{args.host}:{args.port}/"
        print(f"star_finder Mission Control Web Dashboard running at {url} (Ctrl+C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down dashboard server.")
        finally:
            server.server_close()
        return 0

    if args.command == "benchmark":
        metrics, _ = run_benchmark(output_dir=args.output_dir, seed=args.seed)
        print(
            f"\n=== star_finder Blind Benchmark Complete (N={metrics.n_total}) ===\n"
            f"Recall (True Discoveries Recovered): {metrics.true_positives}/{metrics.n_true_discoveries} "
            f"({100.0 * metrics.recall:.1f}%)\n"
            f"False Positive Rate (Nulls + Impostors): {metrics.false_positives}/{metrics.n_true_nulls_and_impostors} "
            f"({100.0 * metrics.false_positive_rate:.1f}%)\n"
            f"Precision: {100.0 * metrics.precision:.1f}%\n"
        )
        for row in metrics.per_target_rows:
            flag = "PASS" if row["passed_all_gates"] else "VETO"
            print(
                f"  [{flag}] {row['source_id']:34s} | class={row['classification']:27s} | "
                f"P={row['period_days']:6.1f}d | M2={row['m2_min_mjup']:7.2f} Mjup | "
                f"dBIC_H0={row['dBIC_H0']:6.1f}"
            )
        print(f"\nArtifacts, dashboard & diagnostic dossiers saved to: {args.output_dir}")
        return 0

    if args.command == "calibrate":
        samples = []
        if args.epochs_0c and args.solutions_0c:
            for s in load_epochalypse_parquet(args.epochs_0c, args.solutions_0c, 0, max_systems=args.max_per_class):
                samples.append((s.epochs, s.metadata, False))
        if args.epochs_1c and args.solutions_1c:
            for s in load_epochalypse_parquet(
                args.epochs_1c, args.solutions_1c, 1, max_systems=args.max_per_class, min_snr=5.0
            ):
                samples.append((s.epochs, s.metadata, True))
        if not samples:
            samples = build_synthetic_calibration_set(
                n_nulls=max(12, args.max_per_class // 2),
                n_impostors=max(8, args.max_per_class // 3),
                n_discoveries=max(8, args.max_per_class // 3),
            )
        report = run_roc_calibration(samples, target_max_fpr=args.target_fpr, output_dir=args.output_dir)
        bp = report.best_point
        print(
            f"Calibration complete -> Recommended min_delta_bic_student={bp.min_delta_bic_student}, "
            f"max_fap={bp.max_fap} | recall={100*bp.recall:.1f}%, FPR={100*bp.fpr:.2f}%"
        )
        print(f"Saved thresholds to: {args.output_dir}/harness_thresholds.json")
        return 0

    if args.command == "fetch":
        out = Path(args.output_dir)
        client = GaiaDR4Client()
        cat_csv = out / f"gaia_dr4_{args.niche}.csv"
        df = client.fetch_catalog(args.niche, output_csv=cat_csv, limit=args.limit)
        print(f"Fetched {len(df)} catalog targets -> {cat_csv}")
        if not args.catalog_only and "source_id" in df.columns:
            saved = client.fetch_epoch_astrometry(
                source_ids=df["source_id"].tolist(),
                cache_dir=out / "epochs",
                chunk_size=args.chunk_size,
            )
            print(f"Cached {len(saved)} EPOCH_ASTROMETRY tables -> {out / 'epochs'}")
        return 0

    if args.command == "screen":
        dossiers = screen_directory(
            data_dir=args.data_dir,
            metadata_csv=args.metadata_csv,
            output_dir=args.output_dir,
            workers=args.workers,
        )
        passed = [d for d in dossiers if d.passed_all_gates]
        print(f"Screened {len(dossiers)} sources -> {len(passed)} passed all 4 deterministic gates.")
        for d in passed:
            print(f"  [DISCOVERY] {d.summary_note}")
        return 0

    if args.command == "confirm":
        rdir = Path(args.run_dir)
        dossier_files = sorted((rdir / "dossiers").glob("*_dossier.json"))
        if args.source_id:
            dossier_files = [p for p in dossier_files if args.source_id in p.name]
        if not dossier_files:
            print(f"No matching *_dossier.json files found under {rdir / 'dossiers'}")
            return 1

        backend = OfflineNullBackend() if args.offline_mock else LiveAstroqueryBackend()
        author = load_author_profile(args.author_config)
        confirmed_dossiers: list[VettingDossier] = []

        for dfile in dossier_files:
            dossier = VettingDossier.model_validate(json.loads(dfile.read_text(encoding="utf-8")))
            if not dossier.passed_all_gates:
                continue
            ep_candidates = [
                rdir / "exoplanetlab_exports" / f"{dossier.source_id}_epoch_astrometry.csv",
                rdir / "epochs" / f"{dossier.source_id}_epoch_astrometry.csv",
                rdir / f"{dossier.source_id}.csv",
            ]
            ep_file = next((p for p in ep_candidates if p.exists()), None)
            if ep_file is None:
                print(f"Skipping {dossier.source_id}: epoch CSV not found.")
                continue
            epochs = load_epoch_csv(ep_file, source_id=dossier.source_id)
            res = confirm_and_package_finalist(
                epochs=epochs,
                dossier=dossier,
                output_root=rdir,
                archive_backend=backend,
                author=author,
                display_item=args.display_item,
                mcmc_steps=args.mcmc_steps,
                mcmc_burn=max(80, args.mcmc_steps // 3),
            )
            confirmed_dossiers.append(res.dossier)
            if res.promoted_for_reporting:
                lint_ok = res.rnaas_lint.passed if res.rnaas_lint else False
                words = res.rnaas_lint.total_words if res.rnaas_lint else 0
                print(
                    f"  [CONFIRMED] {res.source_id} -> RNAAS lint={'PASS' if lint_ok else 'FAIL'} "
                    f"({words} words) | pack={res.finding_dir}"
                )
            else:
                print(f"  [BLOCKED]   {res.source_id} -> {res.block_reason}")

        if confirmed_dossiers:
            dash_path, _ = build_triage_dashboard(confirmed_dossiers, rdir)
            print(f"Updated triage dashboard: {dash_path}")
        return 0

    if args.command == "report":
        rdir = Path(args.run_dir)
        all_dossiers: list[VettingDossier] = []
        # Prefer confirmed dossiers under findings/, fallback to dossiers/
        seen: set[str] = set()
        for folder in (rdir / "findings", rdir / "dossiers"):
            if not folder.exists():
                continue
            for jf in sorted(folder.rglob("*_dossier.json")):
                d = VettingDossier.model_validate(json.loads(jf.read_text(encoding="utf-8")))
                if d.source_id not in seen:
                    seen.add(d.source_id)
                    all_dossiers.append(d)
        dash_path, _ = build_triage_dashboard(all_dossiers, rdir)
        print(f"Triage dashboard written to: {dash_path} ({len(all_dossiers)} dossiers)")

        tex_files = sorted((rdir / "findings").rglob("rnaas_manuscript.tex")) if (rdir / "findings").exists() else []
        any_fail = False
        for tex in tex_files:
            bib = tex.parent / "references.bib"
            lint = lint_rnaas_manuscript(tex, bib)
            status = "PASS" if lint.passed else "FAIL"
            print(
                f"  [RNAAS LINT {status}] {tex.parent.name}: words={lint.total_words}/1500, "
                f"abstract={lint.abstract_words}/150, display={lint.n_figures}fig+{lint.n_tables}tab"
            )
            if not lint.passed:
                any_fail = True
                for err in lint.errors:
                    print(f"      ERROR: {err}")
        return 1 if any_fail else 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
