"""Tests for epochalypse Parquet adapter, photometric host-mass estimator, GaiaDR4Client, and ROC calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from star_finder.calibration.roc import run_roc_calibration
from star_finder.io.epochalypse import load_epochalypse_parquet
from star_finder.io.gaia_dr4 import GaiaDR4Client, get_adql_query
from star_finder.io.host_mass import estimate_host_mass_from_gaia
from star_finder.sim.gaia_sim import simulate_target


def test_photometric_host_mass_estimator_regimes() -> None:
    # Solar twin at 10 pc (parallax=100 mas, M_G ~ 4.7, G ~ 4.7)
    sun = estimate_host_mass_from_gaia(phot_g_mean_mag=4.7, parallax_mas=100.0, bp_rp=0.82)
    assert 0.90 <= sun.mass_msun <= 1.12
    assert sun.evolutionary_stage == "MAIN_SEQUENCE"

    # Mid-M dwarf at 20 pc (parallax=50 mas, M_G ~ 10.5 -> G ~ 12.0)
    mdwarf = estimate_host_mass_from_gaia(phot_g_mean_mag=12.0, parallax_mas=50.0, bp_rp=2.4)
    assert 0.22 <= mdwarf.mass_msun <= 0.42
    assert mdwarf.evolutionary_stage == "MAIN_SEQUENCE"

    # Red giant (M_G ~ 0.8, BP-RP ~ 1.3)
    giant = estimate_host_mass_from_gaia(phot_g_mean_mag=10.8, parallax_mas=1.0, bp_rp=1.35)
    assert giant.evolutionary_stage == "GIANT"
    assert giant.mass_err_msun >= 0.25

    # White dwarf (M_G ~ 12.5, BP-RP ~ 0.3)
    wd = estimate_host_mass_from_gaia(phot_g_mean_mag=13.5, parallax_mas=63.0, bp_rp=0.3)
    assert wd.evolutionary_stage == "WHITE_DWARF"


def test_epochalypse_parquet_loader_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    t1 = simulate_target("exoplanet_1p", "EPOC_1001", rng)
    t2 = simulate_target("null_clean", "EPOC_1002", rng)

    sol_df = pd.DataFrame(
        [
            {
                "source_id": t1.metadata.source_id,
                "ra": t1.metadata.ra_deg,
                "dec": t1.metadata.dec_deg,
                "parallax": t1.metadata.parallax_mas,
                "m_star": t1.metadata.host_mass_msun,
                "bp_rp": t1.metadata.bp_rp,
                "phot_g_mean_mag": t1.metadata.phot_g_mean_mag,
                "snr": 18.5,
                "period_1": t1.truth_params["period_days"],
            },
            {
                "source_id": t2.metadata.source_id,
                "ra": t2.metadata.ra_deg,
                "dec": t2.metadata.dec_deg,
                "parallax": t2.metadata.parallax_mas,
                "m_star": t2.metadata.host_mass_msun,
                "bp_rp": t2.metadata.bp_rp,
                "phot_g_mean_mag": t2.metadata.phot_g_mean_mag,
                "snr": 1.2,
                "period_1": 0.0,
            },
        ]
    )

    ep_rows = []
    for target in (t1, t2):
        for i in range(target.epochs.n_epochs):
            ep_rows.append(
                {
                    "source_id": target.metadata.source_id,
                    "obs_time": target.epochs.obs_time_tcb_yr[i],
                    "al_pos": target.epochs.centroid_pos_al_mas[i],
                    "al_err": target.epochs.centroid_pos_error_al_mas[i],
                    "scan_angle": target.epochs.scan_pos_angle_rad[i],
                    "parallax_factor": target.epochs.parallax_factor_al[i],
                    "fov": target.epochs.fov[i] if target.epochs.fov else 1,
                }
            )
    ep_df = pd.DataFrame(ep_rows)

    sol_pq = tmp_path / "solutions_1c.parquet"
    ep_pq = tmp_path / "epochs_1c.parquet"
    sol_df.to_parquet(sol_pq, index=False)
    ep_df.to_parquet(ep_pq, index=False)

    loaded = load_epochalypse_parquet(ep_pq, sol_pq, n_true_companions=1, min_snr=5.0)
    assert len(loaded) == 1
    assert loaded[0].metadata.source_id == "EPOC_1001"
    assert loaded[0].epochs.n_epochs == t1.epochs.n_epochs
    assert loaded[0].n_true_companions == 1


class _MockTable:
    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df

    def to_pandas(self) -> pd.DataFrame:
        return self._df


class _MockJob:
    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df

    def get_results(self) -> _MockTable:
        return _MockTable(self._df)


class _MockGaiaBackend:
    def __init__(self) -> None:
        self.tap_calls = 0
        self.datalink_calls = 0

    def launch_job_async(self, query: str) -> _MockJob:
        self.tap_calls += 1
        df = pd.DataFrame(
            [
                {
                    "source_id": 1234567890,
                    "ra": 180.0,
                    "dec": 15.0,
                    "parallax": 40.0,
                    "parallax_error": 0.04,
                    "phot_g_mean_mag": 11.2,
                    "bp_rp": 2.0,
                    "ruwe": 2.5,
                    "visibility_periods_used": 22,
                    "ipd_frac_multi_peak": 0.0,
                    "ipd_gof_harmonic_amplitude": 0.01,
                }
            ]
        )
        return _MockJob(df)

    def load_data(self, ids: list[str], **kwargs) -> dict:
        self.datalink_calls += 1
        # Simulate transient failure on first DataLink attempt to test retry backoff
        if self.datalink_calls == 1:
            raise ConnectionError("Simulated transient ESA launch-day 503")
        out = {}
        for sid in ids:
            df = pd.DataFrame(
                {
                    "obs_time_tcb": np.linspace(0.0, 2000.0, 40),
                    "centroid_pos_al": np.zeros(40),
                    "centroid_pos_error_al": np.full(40, 0.1),
                    "scan_pos_angle": np.linspace(-3.0, 3.0, 40),
                    "parallax_factor_al": np.sin(np.linspace(0.0, 12.0, 40)),
                }
            )
            out[f"EPOCH_ASTROMETRY-Gaia DR4 {sid}.xml"] = [_MockTable(df)]
        return out


def test_gaia_dr4_client_caching_and_retry(tmp_path: Path) -> None:
    backend = _MockGaiaBackend()
    client = GaiaDR4Client(gaia_backend=backend, max_retries=3, backoff_s=0.01)

    cat_csv = tmp_path / "catalog.csv"
    df = client.fetch_catalog("unexplained-nss-residuals", output_csv=cat_csv, limit=100)
    assert cat_csv.exists()
    assert "host_mass_msun" in df.columns
    assert 0.25 <= float(df["host_mass_msun"].iloc[0]) <= 0.70

    # First DataLink fetch retries once and caches file
    cache_dir = tmp_path / "epochs"
    saved = client.fetch_epoch_astrometry(["1234567890"], cache_dir=cache_dir, sleep_s=0.0)
    assert "1234567890" in saved and saved["1234567890"].exists()
    assert backend.datalink_calls == 2

    # Second call hits disk cache with zero new DataLink calls!
    saved2 = client.fetch_epoch_astrometry(["1234567890"], cache_dir=cache_dir, sleep_s=0.0)
    assert "1234567890" in saved2
    assert backend.datalink_calls == 2

    assert "non_single_star = 0" in get_adql_query("unexplained-nss-residuals", limit=50)


def test_roc_calibration_locks_low_fpr(tmp_path: Path) -> None:
    rng = np.random.default_rng(55)
    samples = []
    for i, arch in enumerate(["null_clean", "null_ccd_outlier", "impostor_scan_harmonic", "exoplanet_1p", "dormant_bh"]):
        t = simulate_target(arch, f"ROC_{i}", rng)
        samples.append((t.epochs, t.metadata, t.truth_is_discovery))

    report = run_roc_calibration(samples, target_max_fpr=0.01, output_dir=tmp_path, n_permutations=60)
    assert report.best_point.fpr == 0.0
    assert report.best_point.recall == 1.0
    assert (tmp_path / "calibration_report.json").exists()
    assert (tmp_path / "harness_thresholds.json").exists()
