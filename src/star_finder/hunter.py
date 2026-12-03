"""Low-disk-space (--stream-prune) resumable Gaia DR4 hunter tuned for highest-odds niches."""

from __future__ import annotations

import datetime
import json
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from star_finder.io.gaia_dr4 import (
    GaiaDR4Client,
    export_for_exoplanetlab,
    load_epoch_csv,
)
from star_finder.pipeline import _worker_screen
from star_finder.reporting.dashboard import build_triage_dashboard
from star_finder.reporting.dossier import write_vetting_dossier
from star_finder.schemas import EpochData, SourceMetadata, VettingDossier
from star_finder.sim.gaia_sim import simulate_target
from star_finder.vetting.harness import HarnessConfig, VettingHarness


def directory_size_mb(path: Path) -> float:
    """Compute disk usage of a run directory in megabytes (safe under concurrent pruning/atomic renames)."""
    if not path.exists():
        return 0.0
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            continue
    return round(total / (1024.0 * 1024.0), 3)


class HuntState(BaseModel):
    """Persistent checkpoint & live telemetry state read by the Web Mission Control Dashboard."""

    run_dir: str
    niche: str = "mdwarf-multiplanet-sweetspot"
    mode: str = "live_gaia_dr4"  # live_gaia_dr4 | demo_sim
    status: str = "IDLE"  # IDLE | SCHEDULED | RUNNING | RETRY_WAITING | PAUSED | COMPLETED | ERROR
    stream_prune: bool = True
    target_limit: int = 1000
    batch_size: int = 25
    workers: int = 8
    total_queued: int = 0
    screened_count: int = 0
    survivor_count: int = 0
    rejected_count: int = 0
    pruned_files_count: int = 0
    bytes_reclaimed: int = 0
    disk_usage_mb: float = 0.0
    stars_per_min: float = 0.0
    eta_seconds: float | None = None
    scheduled_start_iso: str | None = None
    next_retry_iso: str | None = None
    retry_attempts: int = 0
    started_at_utc: str | None = None
    updated_at_utc: str | None = None
    last_error: str | None = None
    gate_pass_counts: dict[str, int] = Field(default_factory=dict)
    gate_fail_counts: dict[str, int] = Field(default_factory=dict)
    class_counts: dict[str, int] = Field(default_factory=dict)
    recent_logs: list[str] = Field(default_factory=list)


class StreamPruneHunter:
    """Resumable micro-batch hunter that screens stars and immediately prunes rejected epoch CSVs."""

    def __init__(
        self,
        run_dir: str | Path,
        niche: str = "mdwarf-multiplanet-sweetspot",
        target_limit: int = 1000,
        batch_size: int = 25,
        workers: int = 4,
        stream_prune: bool = True,
        demo_sim: bool = False,
        gaia_client: GaiaDR4Client | None = None,
        harness_config: HarnessConfig | None = None,
        stop_event: threading.Event | None = None,
        seed: int = 20261202,
        start_at_iso: str | None = None,
        retry_interval_seconds: float = 600.0,
        max_retry_attempts: int = 0,  # 0 = retry indefinitely until success or stopped
        heartbeat_seconds: float = 30.0,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.run_dir / "hunt_state.json"
        self.checkpoint_path = self.run_dir / "completed_ids.txt"
        self.staging_dir = self.run_dir / "_staging_epochs"
        self.niche = niche
        self.target_limit = target_limit
        self.batch_size = max(1, batch_size)
        self.workers = max(1, workers)
        self.stream_prune = stream_prune
        self.demo_sim = demo_sim
        self.gaia_client = gaia_client or GaiaDR4Client()
        self.harness_config = harness_config or HarnessConfig()
        self.stop_event = stop_event or threading.Event()
        self.seed = seed
        self.start_at_iso = start_at_iso
        self.retry_interval_seconds = max(0.05, float(retry_interval_seconds))
        self.max_retry_attempts = max(0, int(max_retry_attempts))
        self.heartbeat_seconds = max(0.05, float(heartbeat_seconds))

        self.state = self._load_or_init_state()

    def _now_utc(self) -> str:
        return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _log(self, msg: str) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
        self.state.recent_logs.append(f"[{ts}] {msg}")
        self.state.recent_logs = self.state.recent_logs[-40:]

    def _load_or_init_state(self) -> HuntState:
        if self.state_path.exists():
            try:
                loaded = HuntState.model_validate(json.loads(self.state_path.read_text(encoding="utf-8")))
                loaded.niche = self.niche
                loaded.stream_prune = self.stream_prune
                loaded.target_limit = self.target_limit
                loaded.batch_size = self.batch_size
                loaded.workers = self.workers
                loaded.mode = "demo_sim" if self.demo_sim else "live_gaia_dr4"
                return loaded
            except Exception:
                pass
        return HuntState(
            run_dir=str(self.run_dir),
            niche=self.niche,
            mode="demo_sim" if self.demo_sim else "live_gaia_dr4",
            stream_prune=self.stream_prune,
            target_limit=self.target_limit,
            batch_size=self.batch_size,
            workers=self.workers,
        )

    def _save_state(self) -> None:
        self.state.updated_at_utc = self._now_utc()
        self.state.disk_usage_mb = directory_size_mb(self.run_dir)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state.model_dump(), indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def _load_completed_ids(self) -> set[str]:
        if not self.checkpoint_path.exists():
            return set()
        return {line.strip() for line in self.checkpoint_path.read_text(encoding="utf-8").splitlines() if line.strip()}

    def _append_completed_ids(self, ids: list[str]) -> None:
        with self.checkpoint_path.open("a", encoding="utf-8") as fh:
            for sid in ids:
                fh.write(f"{sid}\n")

    def _record_dossiers(self, dossiers: list[VettingDossier], start_mono: float, session_done: int) -> None:
        for d in dossiers:
            self.state.screened_count += 1
            if d.passed_all_gates:
                self.state.survivor_count += 1
                cls = d.classification.value
                self.state.class_counts[cls] = self.state.class_counts.get(cls, 0) + 1
                self._log(f"FINALIST [{d.confidence_tier}] {d.source_id} -> {cls}")
            else:
                self.state.rejected_count += 1
            for g in d.gates:
                if g.passed:
                    self.state.gate_pass_counts[g.gate_name] = self.state.gate_pass_counts.get(g.gate_name, 0) + 1
                else:
                    self.state.gate_fail_counts[g.gate_name] = self.state.gate_fail_counts.get(g.gate_name, 0) + 1

        elapsed_s = max(time.monotonic() - start_mono, 0.1)
        rate_per_s = session_done / elapsed_s
        self.state.stars_per_min = round(rate_per_s * 60.0, 2)
        remaining = max(0, self.state.total_queued - self.state.screened_count)
        self.state.eta_seconds = round(remaining / rate_per_s, 1) if rate_per_s > 1e-6 else None

    def _prune_rejected_staging(self, rejected_ids: list[str]) -> None:
        if not self.stream_prune:
            return
        for sid in rejected_ids:
            for candidate in (
                self.staging_dir / f"{sid}_epoch_astrometry.csv",
                self.staging_dir / f"{sid}.csv",
            ):
                if candidate.exists():
                    try:
                        sz = candidate.stat().st_size
                        candidate.unlink()
                        self.state.pruned_files_count += 1
                        self.state.bytes_reclaimed += sz
                    except OSError:
                        pass

    def _row_to_metadata(self, row: pd.Series) -> SourceMetadata:
        sid = str(row["source_id"])
        rv_raw = row.get("rv_amplitude_robust", row.get("rv_amplitude_robust_kms", float("nan")))
        return SourceMetadata(
            source_id=sid,
            ra_deg=float(row.get("ra", row.get("ra_deg", 0.0))),
            dec_deg=float(row.get("dec", row.get("dec_deg", 0.0))),
            parallax_mas=max(0.05, float(row.get("parallax", row.get("parallax_mas", 20.0)))),
            parallax_error_mas=max(0.005, float(row.get("parallax_error", row.get("parallax_error_mas", 0.05)))),
            phot_g_mean_mag=float(row.get("phot_g_mean_mag", 12.0)),
            bp_rp=float(row.get("bp_rp", 1.8)) if not pd.isna(row.get("bp_rp", 1.8)) else 1.8,
            host_mass_msun=max(0.08, float(row.get("host_mass_msun", 0.5))),
            host_mass_err_msun=max(0.01, float(row.get("host_mass_err_msun", 0.05))),
            ruwe=float(row.get("ruwe", 1.5)) if not pd.isna(row.get("ruwe", 1.5)) else 1.5,
            visibility_periods_used=int(row.get("visibility_periods_used", 20)),
            ipd_frac_multi_peak=float(row.get("ipd_frac_multi_peak", 0.0)) if not pd.isna(row.get("ipd_frac_multi_peak", 0.0)) else 0.0,
            ipd_gof_harmonic_amplitude=float(row.get("ipd_gof_harmonic_amplitude", 0.0)) if not pd.isna(row.get("ipd_gof_harmonic_amplitude", 0.0)) else 0.0,
            spurious_signal_score=float(row.get("spurious_signal_score", 0.0)) if not pd.isna(row.get("spurious_signal_score", 0.0)) else 0.0,
            rv_amplitude_robust_kms=None if pd.isna(rv_raw) else float(rv_raw),
            rvs_nb_transits=int(row.get("rv_nb_transits", row.get("rvs_nb_transits", 0))) if not pd.isna(row.get("rv_nb_transits", 0)) else 0,
            rvs_sb2_flag=bool(row.get("rvs_sb2_flag", False)),
        )

    def _run_demo_sim(self) -> HuntState:
        """Stream simulated Gaia DR4 micro-batches through the exact same prune & dashboard pipeline."""
        rng = np.random.default_rng(self.seed)
        completed = self._load_completed_ids()
        self.state.total_queued = self.target_limit
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self._log(f"Starting LIVE DEMO stream ({self.target_limit} targets, niche={self.niche}, stream_prune={self.stream_prune})")
        self._save_state()

        # Realistic mix reflecting highest-odds niche: ~80% nulls/impostors, ~20% real worlds for lively demo
        if self.niche == "neutron-star-sweetspot":
            archetypes = (
                ["null_clean"] * 4
                + ["null_ccd_outlier"] * 2
                + ["impostor_scan_harmonic"] * 2
                + ["impostor_twin_binary"] * 2
                + ["dormant_ns", "dormant_bh"]
            )
        else:
            archetypes = (
                ["null_clean"] * 4
                + ["null_ccd_outlier"] * 2
                + ["impostor_scan_harmonic"] * 2
                + ["impostor_twin_binary"] * 2
                + ["exoplanet_1p", "exoplanet_2p_resonant"]
            )

        all_indices = [i for i in range(1, self.target_limit + 1) if f"DEMO_DR4_{i:05d}" not in completed]
        start_mono = time.monotonic()
        session_done = 0
        harness = VettingHarness(self.harness_config)

        for start in range(0, len(all_indices), self.batch_size):
            if self.stop_event.is_set():
                self.state.status = "PAUSED"
                self._log("Hunt paused by user. Checkpoint saved for resume.")
                self._save_state()
                return self.state

            batch_idx = all_indices[start : start + self.batch_size]
            batch_targets = []
            for idx in batch_idx:
                sid = f"DEMO_DR4_{idx:05d}"
                arch = archetypes[idx % len(archetypes)]
                t = simulate_target(arch, sid, rng)
                # Write staged epoch CSV to exercise exact disk-pruning mechanics!
                export_for_exoplanetlab(t.epochs, t.metadata, self.staging_dir)
                batch_targets.append(t)

            batch_dossiers: list[VettingDossier] = []
            rejected_ids: list[str] = []
            done_ids: list[str] = []

            if self.workers > 1 and len(batch_targets) > 1:
                jobs = [
                    (t.epochs.model_dump(), t.metadata.model_dump(), self.harness_config, str(self.run_dir))
                    for t in batch_targets
                ]
                with ProcessPoolExecutor(max_workers=self.workers) as pool:
                    raw = list(pool.map(_worker_screen, jobs))
                batch_dossiers = [VettingDossier.model_validate(r) for r in raw]
            else:
                for t in batch_targets:
                    d, pgram = harness.screen_source(t.epochs, t.metadata)
                    if d.passed_all_gates:
                        write_vetting_dossier(d, self.run_dir / "dossiers", epochs=t.epochs, pgram=pgram)
                        export_for_exoplanetlab(t.epochs, t.metadata, self.run_dir / "exoplanetlab_exports")
                    batch_dossiers.append(d)

            for d in batch_dossiers:
                done_ids.append(d.source_id)
                if not d.passed_all_gates:
                    rejected_ids.append(d.source_id)
                else:
                    # Also remove duplicate staging copy once saved into exoplanetlab_exports/
                    self._prune_rejected_staging([d.source_id])

            # Delete rejected staging CSVs + staging metadata immediately!
            self._prune_rejected_staging(rejected_ids)
            for sid in done_ids:
                meta_st = self.staging_dir / f"{sid}_metadata.json"
                if self.stream_prune and meta_st.exists():
                    try:
                        self.state.bytes_reclaimed += meta_st.stat().st_size
                        meta_st.unlink()
                    except OSError:
                        pass

            self._append_completed_ids(done_ids)
            session_done += len(batch_dossiers)
            self._record_dossiers(batch_dossiers, start_mono, session_done)
            self._log(
                f"Batch {start + 1}-{start + len(batch_idx)}: screened {len(batch_dossiers)}, "
                f"pruned {len(rejected_ids)} rejected CSVs (disk={self.state.disk_usage_mb:.2f} MB)"
            )
            self._save_state()

        self.state.status = "COMPLETED"
        self.state.eta_seconds = 0.0
        self._rebuild_dashboard_from_disk()
        self._log(f"Hunt completed: {self.state.survivor_count} finalists from {self.state.screened_count} stars.")
        self._save_state()
        return self.state

    def _run_live_gaia(self) -> HuntState:
        """Fetch catalog via ESA TAP, then stream micro-batches of EPOCH_ASTROMETRY with immediate pruning."""
        cat_csv = self.run_dir / f"catalog_{self.niche}.csv"
        if cat_csv.exists():
            df = pd.read_csv(cat_csv)
            self._log(f"Resumed cached TAP catalog ({len(df)} rows) from {cat_csv.name}")
        else:
            self._log(f"Querying ESA Gaia DR4 TAP for niche '{self.niche}' (TOP {self.target_limit})...")
            self._save_state()
            df = self.gaia_client.fetch_catalog(self.niche, output_csv=cat_csv, limit=self.target_limit)
            self._log(f"Retrieved {len(df)} catalog targets from Gaia DR4 TAP.")

        completed = self._load_completed_ids()
        self.state.total_queued = len(df)
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        pending_df = df[~df["source_id"].astype(str).isin(completed)]
        self._save_state()

        start_mono = time.monotonic()
        session_done = 0
        harness = VettingHarness(self.harness_config)

        rows_list = [pending_df.iloc[i] for i in range(len(pending_df))]
        for start in range(0, len(rows_list), self.batch_size):
            if self.stop_event.is_set():
                self.state.status = "PAUSED"
                self._log("Live Gaia DR4 hunt paused by user. Checkpoint saved.")
                self._save_state()
                return self.state

            batch_rows = rows_list[start : start + self.batch_size]
            batch_ids = [str(r["source_id"]) for r in batch_rows]
            self._log(f"Downloading EPOCH_ASTROMETRY chunk ({len(batch_ids)} sources)...")
            self._save_state()

            saved_map = self.gaia_client.fetch_epoch_astrometry(
                source_ids=batch_ids,
                cache_dir=self.staging_dir,
                chunk_size=min(50, self.batch_size),
            )

            jobs: list[tuple[EpochData, SourceMetadata]] = []
            for row in batch_rows:
                sid = str(row["source_id"])
                ep_path = saved_map.get(sid)
                if ep_path is None or not ep_path.exists():
                    continue
                try:
                    epochs = load_epoch_csv(ep_path, source_id=sid)
                    if epochs.n_epochs < 15:
                        self._prune_rejected_staging([sid])
                        self._append_completed_ids([sid])
                        continue
                    jobs.append((epochs, self._row_to_metadata(row)))
                except Exception as exc:
                    self._log(f"Parse skip {sid}: {exc}")
                    self._prune_rejected_staging([sid])
                    self._append_completed_ids([sid])

            batch_dossiers: list[VettingDossier] = []
            if self.workers > 1 and len(jobs) > 1:
                packed = [
                    (ep.model_dump(), meta.model_dump(), self.harness_config, str(self.run_dir))
                    for ep, meta in jobs
                ]
                with ProcessPoolExecutor(max_workers=self.workers) as pool:
                    raw = list(pool.map(_worker_screen, packed))
                batch_dossiers = [VettingDossier.model_validate(r) for r in raw]
            else:
                for ep, meta in jobs:
                    d, pgram = harness.screen_source(ep, meta)
                    if d.passed_all_gates:
                        write_vetting_dossier(d, self.run_dir / "dossiers", epochs=ep, pgram=pgram)
                        export_for_exoplanetlab(ep, meta, self.run_dir / "exoplanetlab_exports")
                    batch_dossiers.append(d)

            done_ids = [d.source_id for d in batch_dossiers]
            # Prune ALL staging files in this batch (survivors are already persisted in exoplanetlab_exports/)
            self._prune_rejected_staging(done_ids)
            self._append_completed_ids(done_ids)
            session_done += len(batch_dossiers)
            self._record_dossiers(batch_dossiers, start_mono, session_done)
            self._save_state()

        self.state.status = "COMPLETED"
        self.state.eta_seconds = 0.0
        self._rebuild_dashboard_from_disk()
        self._log(f"Live Gaia DR4 hunt complete: {self.state.survivor_count} finalists.")
        self._save_state()
        return self.state

    def _rebuild_dashboard_from_disk(self) -> None:
        dossiers: list[VettingDossier] = []
        ddir = self.run_dir / "dossiers"
        if ddir.exists():
            for jf in sorted(ddir.glob("*_dossier.json")):
                dossiers.append(VettingDossier.model_validate(json.loads(jf.read_text(encoding="utf-8"))))
        if dossiers:
            build_triage_dashboard(dossiers, self.run_dir)

    def _wait_until(self, target_dt: datetime.datetime, status_label: str) -> bool:
        """Sleep interruptibly until target_dt, writing periodic heartbeat updates for the dashboard.

        Returns True if target time reached, False if stopped early.
        """
        while not self.stop_event.is_set():
            now = datetime.datetime.now(datetime.timezone.utc)
            remaining = (target_dt.astimezone(datetime.timezone.utc) - now).total_seconds()
            if remaining <= 0.0:
                return True
            self.state.status = status_label
            self.state.eta_seconds = round(remaining, 1)
            self._save_state()
            self.stop_event.wait(timeout=min(self.heartbeat_seconds, remaining))
        return False

    def run(self) -> HuntState:
        """Execute scheduled wait (if configured) and resumable stream-prune hunting with automatic retries."""
        if self.start_at_iso:
            target_dt = datetime.datetime.fromisoformat(self.start_at_iso)
            if target_dt.tzinfo is None:
                target_dt = target_dt.replace(tzinfo=datetime.timezone.utc)
            self.state.scheduled_start_iso = target_dt.isoformat()
            self._log(f"Scheduled launch armed for {target_dt.isoformat()} (retry every {self.retry_interval_seconds/60.0:.1f} min).")
            reached = self._wait_until(target_dt, status_label="SCHEDULED")
            if not reached:
                self.state.status = "PAUSED"
                self._log("Scheduled launch cancelled/paused before start time.")
                self._save_state()
                return self.state

        if not self.state.started_at_utc:
            self.state.started_at_utc = self._now_utc()

        attempt = 0
        while not self.stop_event.is_set():
            self.state.status = "RUNNING"
            self.state.next_retry_iso = None
            self.state.last_error = None
            self._save_state()
            try:
                result = self._run_demo_sim() if self.demo_sim else self._run_live_gaia()
                # If live Gaia TAP returned 0 rows (release not yet live), treat as retryable!
                if (not self.demo_sim) and result.total_queued == 0 and result.status == "COMPLETED":
                    raise RuntimeError("Gaia DR4 TAP returned 0 rows (release may not be live yet).")
                return result
            except Exception as exc:
                attempt += 1
                self.state.retry_attempts = attempt
                self.state.last_error = str(exc)
                if self.max_retry_attempts > 0 and attempt >= self.max_retry_attempts:
                    self.state.status = "ERROR"
                    self._log(f"ERROR (max retries {self.max_retry_attempts} reached): {exc}")
                    self._save_state()
                    raise
                next_dt = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(
                    seconds=self.retry_interval_seconds
                )
                self.state.next_retry_iso = next_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                self._log(
                    f"Attempt #{attempt} failed ({exc}). Retrying in {self.retry_interval_seconds/60.0:.1f} min "
                    f"at {self.state.next_retry_iso}..."
                )
                reached = self._wait_until(next_dt, status_label="RETRY_WAITING")
                if not reached:
                    self.state.status = "PAUSED"
                    self._log("Retry loop paused by user.")
                    self._save_state()
                    return self.state

        self.state.status = "PAUSED"
        self._save_state()
        return self.state
