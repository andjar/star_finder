"""Zero-disk live Gaia DR4 CDN Discovery Hunter (streams aligned sectors over HTTP Range)."""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from star_finder.hunter import HuntState, directory_size_mb
from star_finder.io.gaia_cdn import (
    discover_golden_sample_sectors,
    load_esa_dr4_known_sets,
    stream_sector_candidates,
)
from star_finder.pipeline import _worker_screen
from star_finder.reporting.dashboard import build_triage_dashboard
from star_finder.schemas import VettingDossier
from star_finder.vetting.harness import HarnessConfig


def _now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_live_cdn_hunt(
    run_dir: Path,
    n_sectors: int = 2,
    max_epoch_files: int = 6,
    workers: int = 12,
    min_parallax_mas: float = 2.0,
    min_ruwe: float = 1.15,
    max_per_sector: int = 120,
) -> HuntState:
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "hunt_state.json"
    state = HuntState(
        run_dir=str(run_dir),
        niche="dr4-cdn-unexplained-wobbles",
        mode="live_gaia_dr4_cdn_zero_disk",
        status="RUNNING",
        stream_prune=True,
        target_limit=n_sectors * max_per_sector,
        batch_size=max_per_sector,
        workers=workers,
        started_at_utc=_now_utc(),
    )

    def _save(msg: str | None = None) -> None:
        if msg:
            ts = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
            state.recent_logs.append(f"[{ts}] {msg}")
            state.recent_logs = state.recent_logs[-40:]
            print(f"[{ts}] {msg}", flush=True)
        state.updated_at_utc = _now_utc()
        state.disk_usage_mb = directory_size_mb(run_dir)
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state.model_dump(), indent=2), encoding="utf-8")
        tmp.replace(state_path)

    _save("Loading ESA Gaia DR4 official exclusion lists (GaiaExoplanetCandidates + BhTwoBodyOrbit)...")
    esa_exo_ids, esa_bh_ids = load_esa_dr4_known_sets()
    _save(f"Loaded {len(esa_exo_ids)} official DR4 exoplanet candidates & {len(esa_bh_ids)} DR4 BH candidates to exclude.")

    sectors = discover_golden_sample_sectors(max_sectors=n_sectors)
    _save(f"Discovered {len(sectors)} aligned Gaia DR4 CDN sectors. Starting zero-disk HTTP Range sweep...")

    cfg = HarnessConfig()
    start_mono = time.monotonic()
    all_dossiers: list[VettingDossier] = []

    for idx, sector in enumerate(sectors, start=1):
        _save(
            f"Sector {idx}/{len(sectors)} [{sector['id']}]: pre-filtering GaiaSource + NSS + SpuriousSignal "
            f"across up to {max_epoch_files} GoldenSample files..."
        )
        batch = stream_sector_candidates(
            sector=sector,
            esa_exo_ids=esa_exo_ids,
            esa_bh_ids=esa_bh_ids,
            min_parallax_mas=min_parallax_mas,
            min_ruwe=min_ruwe,
            max_epoch_files=max_epoch_files,
            max_targets=max_per_sector,
        )
        state.total_queued += len(batch.targets)
        _save(
            f"Sector {sector['id']}: {batch.total_golden_stars} golden stars scanned ({batch.mb_fetched:.1f} MB streamed, 0 MB raw on disk) "
            f"-> {len(batch.targets)} clean unexplained non-NSS wobblers queued!"
        )
        if not batch.targets:
            continue

        jobs = [(ep.model_dump(), meta.model_dump(), cfg, str(run_dir)) for ep, meta in batch.targets]
        if workers > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                raw_results = list(pool.map(_worker_screen, jobs))
        else:
            raw_results = [_worker_screen(j) for j in jobs]

        for r in raw_results:
            d = VettingDossier.model_validate(r)
            all_dossiers.append(d)
            state.screened_count += 1
            if d.passed_all_gates:
                state.survivor_count += 1
                cls = d.classification.value
                state.class_counts[cls] = state.class_counts.get(cls, 0) + 1
                c0 = d.model_comparison.h1_kepler.components[0]
                _save(
                    f"*** LIVE DR4 FINALIST [{d.confidence_tier}] Gaia DR4 {d.source_id} | {cls} | "
                    f"P={c0.period_days:.1f}d, e={c0.eccentricity:.2f}, a0={c0.a0_mas:.3f} mas, "
                    f"M2_min={c0.m2_min_mjup:.1f} Mjup ({c0.m2_min_msun:.3f} Msun) | "
                    f"dBIC_H0={d.model_comparison.delta_bic_h1_vs_h0:.1f} | NSS={d.metadata.nss_solution_type} ***"
                )
            else:
                state.rejected_count += 1
            for g in d.gates:
                if g.passed:
                    state.gate_pass_counts[g.gate_name] = state.gate_pass_counts.get(g.gate_name, 0) + 1
                else:
                    state.gate_fail_counts[g.gate_name] = state.gate_fail_counts.get(g.gate_name, 0) + 1

        elapsed = max(time.monotonic() - start_mono, 0.1)
        state.stars_per_min = round(60.0 * state.screened_count / elapsed, 1)
        _save(
            f"Completed sector {idx}/{len(sectors)}: {state.screened_count} screened, "
            f"{state.survivor_count} finalists, disk={state.disk_usage_mb:.2f} MB"
        )

    state.status = "COMPLETED"
    state.eta_seconds = 0.0
    if all_dossiers:
        build_triage_dashboard(all_dossiers, run_dir)
    _save(
        f"LIVE GAIA DR4 SWEEP COMPLETE! Screened {state.screened_count} unexplained non-NSS wobblers -> "
        f"{state.survivor_count} passed all 4 deterministic falsification gates! Disk used: {state.disk_usage_mb:.2f} MB"
    )
    return state


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="runs/dr4_live_cdn")
    p.add_argument("--sectors", type=int, default=2)
    p.add_argument("--max-epoch-files", type=int, default=5)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--min-parallax", type=float, default=2.0)
    p.add_argument("--min-ruwe", type=float, default=1.15)
    p.add_argument("--max-per-sector", type=int, default=100)
    args = p.parse_args()
    run_live_cdn_hunt(
        run_dir=Path(args.run_dir),
        n_sectors=args.sectors,
        max_epoch_files=args.max_epoch_files,
        workers=args.workers,
        min_parallax_mas=args.min_parallax,
        min_ruwe=args.min_ruwe,
        max_per_sector=args.max_per_sector,
    )
