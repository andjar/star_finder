"""Tests for highest-odds ADQL niches, --stream-prune low-disk hunter, and Mission Control Web API."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from star_finder.hunter import StreamPruneHunter
from star_finder.io.gaia_dr4 import HIGHEST_ODDS_NICHES, get_adql_query
from star_finder.web.server import DashboardApp, DashboardController


def test_highest_odds_adql_niches() -> None:
    assert "mdwarf-multiplanet-sweetspot" in HIGHEST_ODDS_NICHES
    assert "unexplained-nss-residuals" in HIGHEST_ODDS_NICHES
    assert "neutron-star-sweetspot" in HIGHEST_ODDS_NICHES

    q1 = get_adql_query("mdwarf-multiplanet-sweetspot", limit=250)
    assert "TOP 250" in q1
    assert "non_single_star = 0" in q1
    assert "BETWEEN 1.18 AND 3.80" in q1

    q3 = get_adql_query("neutron-star-sweetspot", limit=100)
    assert "rv_nb_transits >= 6" in q3


def test_stream_prune_hunter_reclaims_rejected_disk_and_resumes(tmp_path: Path) -> None:
    run_dir = tmp_path / "demo_prune"
    hunter = StreamPruneHunter(
        run_dir=run_dir,
        niche="mdwarf-multiplanet-sweetspot",
        target_limit=12,
        batch_size=6,
        workers=1,
        stream_prune=True,
        demo_sim=True,
        seed=20261202,
    )
    state = hunter.run()

    assert state.status == "COMPLETED"
    assert state.screened_count == 12
    assert state.survivor_count >= 1
    assert state.rejected_count >= 8
    assert state.pruned_files_count >= 10
    assert state.bytes_reclaimed > 0

    # Staging folder must have ZERO leftover CSVs after --stream-prune completes!
    leftover_csvs = list((run_dir / "_staging_epochs").glob("*.csv"))
    assert len(leftover_csvs) == 0

    # Surviving finalists MUST still have their epoch CSV + dossier preserved
    saved_dossiers = list((run_dir / "dossiers").glob("*_dossier.json"))
    saved_exports = list((run_dir / "exoplanetlab_exports").glob("*_epoch_astrometry.csv"))
    assert len(saved_dossiers) == state.survivor_count
    assert len(saved_exports) == state.survivor_count
    assert (run_dir / "triage_dashboard.md").exists()

    # Resume on same run_dir should skip all 12 already-completed IDs cleanly
    hunter_resume = StreamPruneHunter(
        run_dir=run_dir,
        niche="mdwarf-multiplanet-sweetspot",
        target_limit=12,
        batch_size=6,
        workers=1,
        stream_prune=True,
        demo_sim=True,
        seed=20261202,
    )
    state2 = hunter_resume.run()
    assert state2.screened_count == 12


def test_web_dashboard_api_endpoints_and_live_hunt(tmp_path: Path) -> None:
    # Seed a small completed run so finalists + plots are immediately inspectable
    seed_dir = tmp_path / "seeded_run"
    StreamPruneHunter(
        run_dir=seed_dir,
        niche="mdwarf-multiplanet-sweetspot",
        target_limit=12,
        batch_size=6,
        workers=1,
        stream_prune=True,
        demo_sim=True,
        seed=20261202,
    ).run()

    controller = DashboardController(runs_root=tmp_path, default_run="seeded_run")
    app = DashboardApp(controller)

    # 1. HTML dashboard serves cleanly
    status, ctype, raw = app.handle_request("GET", "/")
    assert status == 200
    assert "text/html" in ctype
    assert "star_finder — Gaia DR4 Mission Control" in raw.decode("utf-8")

    # 2. /api/state returns run telemetry and finalists
    status, _, raw = app.handle_request("GET", "/api/state")
    assert status == 200
    st = json.loads(raw.decode("utf-8"))
    assert st["active_run"] == "seeded_run"
    assert st["hunt_state"]["screened_count"] == 12
    assert len(st["finalists"]) >= 1

    # 3. /api/finalist/<id> returns full dossier + valid diagnostic PNG URL
    sid = st["finalists"][0]["source_id"]
    status, _, raw = app.handle_request("GET", f"/api/finalist/{sid}?run=seeded_run")
    assert status == 200
    detail = json.loads(raw.decode("utf-8"))
    assert detail["dossier"]["source_id"] == sid
    assert detail["diagnostic_url"] is not None

    status, ctype, png_bytes = app.handle_request("GET", detail["diagnostic_url"])
    assert status == 200
    assert png_bytes[:4] == b"\x89PNG"

    # 4. Path traversal guard on /files/
    status, _, _ = app.handle_request("GET", "/files/../../pyproject.toml")
    assert status == 404

    # 5. POST /api/hunt/start launches a background stream-prune demo hunt
    start_body = json.dumps(
        {
            "niche": "mdwarf-multiplanet-sweetspot",
            "run_name": "api_demo_run",
            "target_limit": 4,
            "batch_size": 4,
            "workers": 1,
            "stream_prune": True,
            "demo_sim": True,
        }
    ).encode("utf-8")
    status, _, raw = app.handle_request("POST", "/api/hunt/start", start_body)
    assert status == 200
    assert json.loads(raw.decode("utf-8"))["ok"] is True

    # Wait up to 15s for the 4-star background demo hunt to finish
    final_status = "RUNNING"
    cur: dict = {}
    for _ in range(30):
        _, _, raw = app.handle_request("GET", "/api/state?run=api_demo_run")
        cur = json.loads(raw.decode("utf-8"))
        final_status = cur["hunt_state"]["status"]
        if final_status == "COMPLETED":
            break
        time.sleep(0.5)
    assert final_status == "COMPLETED"
    assert cur["hunt_state"]["screened_count"] == 4


def test_scheduled_launch_and_retry_until_success(tmp_path: Path) -> None:
    import datetime
    import numpy as np
    import pandas as pd

    from star_finder.sim.gaia_sim import simulate_target

    # Simulate ESA Gaia DR4 TAP returning 503 twice before coming online on attempt #3!
    class _FlakyGaiaClient:
        def __init__(self) -> None:
            self.attempts = 0
            self._target = simulate_target("exoplanet_1p", "999000111222", np.random.default_rng(7))

        def fetch_catalog(self, niche: str, output_csv: str | Path, limit: int = 10) -> pd.DataFrame:
            self.attempts += 1
            if self.attempts < 3:
                raise ConnectionError(f"HTTP 503 Gaia DR4 maintenance (attempt {self.attempts})")
            m = self._target.metadata
            df = pd.DataFrame(
                [
                    {
                        "source_id": m.source_id,
                        "ra": m.ra_deg,
                        "dec": m.dec_deg,
                        "parallax": m.parallax_mas,
                        "parallax_error": m.parallax_error_mas,
                        "phot_g_mean_mag": m.phot_g_mean_mag,
                        "bp_rp": m.bp_rp,
                        "host_mass_msun": m.host_mass_msun,
                        "host_mass_err_msun": m.host_mass_err_msun,
                        "ruwe": m.ruwe,
                        "visibility_periods_used": m.visibility_periods_used,
                        "ipd_frac_multi_peak": m.ipd_frac_multi_peak,
                        "ipd_gof_harmonic_amplitude": m.ipd_gof_harmonic_amplitude,
                    }
                ]
            )
            df.to_csv(output_csv, index=False)
            return df

        def fetch_epoch_astrometry(self, source_ids: list[str], cache_dir: str | Path, chunk_size: int = 50) -> dict[str, Path]:
            ep = self._target.epochs
            cdir = Path(cache_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            out_csv = cdir / f"{ep.source_id}_epoch_astrometry.csv"
            pd.DataFrame(
                {
                    "obs_time_tcb_yr": ep.obs_time_tcb_yr,
                    "centroid_pos_al_mas": ep.centroid_pos_al_mas,
                    "centroid_pos_error_al_mas": ep.centroid_pos_error_al_mas,
                    "scan_pos_angle_rad": ep.scan_pos_angle_rad,
                    "parallax_factor_al": ep.parallax_factor_al,
                }
            ).to_csv(out_csv, index=False)
            return {ep.source_id: out_csv}

    start_iso = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=0.25)).isoformat()
    flaky = _FlakyGaiaClient()
    hunter = StreamPruneHunter(
        run_dir=tmp_path / "retry_run",
        niche="mdwarf-multiplanet-sweetspot",
        target_limit=1,
        batch_size=1,
        workers=1,
        stream_prune=True,
        demo_sim=False,
        gaia_client=flaky,  # type: ignore[arg-type]
        start_at_iso=start_iso,
        retry_interval_seconds=0.1,
        heartbeat_seconds=0.05,
    )
    state = hunter.run()
    assert state.status == "COMPLETED"
    assert flaky.attempts == 3
    assert state.retry_attempts == 2
    assert state.screened_count == 1
    assert state.survivor_count == 1
