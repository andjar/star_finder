"""Gaia DR4 ADQL queries, live ESA TAP/DataLink client with resumable caching, and ExoPlanetLab export."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from star_finder.io.host_mass import estimate_host_mass_from_gaia
from star_finder.physics.kepler import JULIAN_YEAR_DAYS
from star_finder.schemas import EpochData, SourceMetadata

# Gaia DR4 reference epoch J2017.5 in TCB days (JD - 2455197.5 offset used by Gaia)
GAIA_DR4_REF_EPOCH_YR: float = 2017.5
GAIA_DR4_REF_TCB_DAYS: float = 2740.375  # J2017.5 relative to J2010.0 Gaia TCB origin

ADQL_TEMPLATES: dict[str, str] = {
    "mdwarf-multiplanet-sweetspot": """-- HIGHEST-ODDS NICHE #1: Quiet M & K dwarfs (20-50 pc) in the moderate-RUWE multi-planet sweet spot
-- Deliberately avoids the blindingly bright RUWE > 8 targets scooped in Hour 1 by big teams;
-- maximizes H2 2-planet near-resonant & sub-threshold outer giant planet discovery odds.
SELECT TOP {limit}
    s.source_id,
    s.ra,
    s.dec,
    s.parallax,
    s.parallax_error,
    s.phot_g_mean_mag,
    s.bp_rp,
    s.ruwe,
    s.visibility_periods_used,
    s.ipd_frac_multi_peak,
    s.ipd_gof_harmonic_amplitude,
    r.rv_amplitude_robust,
    r.rv_nb_transits
FROM gaiadr4.gaia_source AS s
LEFT OUTER JOIN gaiadr4.all_source_rvs AS r
    ON s.source_id = r.source_id
WHERE s.parallax BETWEEN 20.0 AND 55.0
  AND s.parallax_over_error >= 20.0
  AND s.bp_rp BETWEEN 1.4 AND 3.5
  AND s.visibility_periods_used >= 14
  AND s.ipd_frac_multi_peak < 8
  AND s.ipd_gof_harmonic_amplitude < 0.10
  AND s.non_single_star = 0
  AND s.ruwe BETWEEN 1.18 AND 3.80
ORDER BY s.ruwe DESC
""",
    "unexplained-nss-residuals": """-- HIGHEST-ODDS NICHE #2: Nearby stars with clean IPD & real wobble lacking an official ESA NSS orbit
-- Targets multi-planet pairs, long-period (>5.5 yr) planets, and moderate-eccentricity orbits skipped by DPAC.
SELECT TOP {limit}
    s.source_id,
    s.ra,
    s.dec,
    s.parallax,
    s.parallax_error,
    s.phot_g_mean_mag,
    s.bp_rp,
    s.ruwe,
    s.visibility_periods_used,
    s.ipd_frac_multi_peak,
    s.ipd_gof_harmonic_amplitude,
    r.rv_amplitude_robust,
    r.rv_nb_transits
FROM gaiadr4.gaia_source AS s
LEFT OUTER JOIN gaiadr4.all_source_rvs AS r
    ON s.source_id = r.source_id
WHERE s.parallax >= 12.0
  AND s.parallax_over_error >= 15.0
  AND s.bp_rp BETWEEN 0.8 AND 3.5
  AND s.visibility_periods_used >= 14
  AND s.ipd_frac_multi_peak < 8
  AND s.ipd_gof_harmonic_amplitude < 0.10
  AND s.non_single_star = 0
  AND s.ruwe BETWEEN 1.25 AND 5.00
ORDER BY s.parallax DESC
""",
    "neutron-star-sweetspot": """-- HIGHEST-ODDS NICHE #3: Dormant Neutron Star sweet spot (300-650 predicted in DR4, less crowded than BHs)
-- Targets solar/K-type stars at 100-800 pc with moderate-high RUWE, clean IPD, and RVS coverage for SB2 veto.
SELECT TOP {limit}
    s.source_id,
    s.ra,
    s.dec,
    s.parallax,
    s.parallax_error,
    s.phot_g_mean_mag,
    s.bp_rp,
    s.ruwe,
    s.visibility_periods_used,
    s.ipd_frac_multi_peak,
    s.ipd_gof_harmonic_amplitude,
    r.rv_amplitude_robust,
    r.rv_nb_transits
FROM gaiadr4.gaia_source AS s
JOIN gaiadr4.all_source_rvs AS r
    ON s.source_id = r.source_id
WHERE s.parallax BETWEEN 1.25 AND 10.0
  AND s.parallax_over_error >= 12.0
  AND s.phot_g_mean_mag BETWEEN 10.0 AND 14.2
  AND s.visibility_periods_used >= 14
  AND s.ipd_frac_multi_peak < 8
  AND s.ipd_gof_harmonic_amplitude < 0.10
  AND s.ruwe BETWEEN 1.60 AND 8.00
  AND r.rv_nb_transits >= 6
ORDER BY s.ruwe DESC
""",
    "nearby-mdwarfs": """-- Broad Niche A1: Nearby quiet M & K dwarfs (d < 50 pc)
SELECT TOP {limit}
    s.source_id,
    s.ra,
    s.dec,
    s.parallax,
    s.parallax_error,
    s.phot_g_mean_mag,
    s.bp_rp,
    s.ruwe,
    s.visibility_periods_used,
    s.ipd_frac_multi_peak,
    s.ipd_gof_harmonic_amplitude,
    r.rv_amplitude_robust,
    r.rv_nb_transits
FROM gaiadr4.gaia_source AS s
LEFT OUTER JOIN gaiadr4.all_source_rvs AS r
    ON s.source_id = r.source_id
WHERE s.parallax >= 20.0
  AND s.parallax_over_error >= 20.0
  AND s.bp_rp BETWEEN 1.2 AND 3.5
  AND s.visibility_periods_used >= 14
  AND s.ipd_frac_multi_peak < 10
  AND s.ipd_gof_harmonic_amplitude < 0.12
  AND s.ruwe BETWEEN 1.15 AND 12.0
ORDER BY s.parallax DESC
""",
    "compact-objects": """-- Broad Niche A2: Dormant Black Hole & Neutron Star Candidates (El-Badry vetted pre-filter)
SELECT TOP {limit}
    s.source_id,
    s.ra,
    s.dec,
    s.parallax,
    s.parallax_error,
    s.phot_g_mean_mag,
    s.bp_rp,
    s.ruwe,
    s.visibility_periods_used,
    s.ipd_frac_multi_peak,
    s.ipd_gof_harmonic_amplitude,
    r.rv_amplitude_robust,
    r.rv_nb_transits
FROM gaiadr4.gaia_source AS s
JOIN gaiadr4.all_source_rvs AS r
    ON s.source_id = r.source_id
WHERE s.parallax >= 0.5
  AND s.parallax_over_error >= 10.0
  AND s.phot_g_mean_mag < 14.5
  AND s.visibility_periods_used >= 14
  AND s.ipd_frac_multi_peak < 10
  AND s.ipd_gof_harmonic_amplitude < 0.12
  AND s.ruwe > 1.8
  AND r.rv_nb_transits >= 6
ORDER BY s.ruwe DESC
""",
}

HIGHEST_ODDS_NICHES: tuple[str, ...] = (
    "mdwarf-multiplanet-sweetspot",
    "unexplained-nss-residuals",
    "neutron-star-sweetspot",
)


def get_adql_query(niche: str, limit: int = 25000) -> str:
    """Return a ready-to-run Gaia DR4 ESA TAP ADQL query for the chosen discovery niche."""
    if niche not in ADQL_TEMPLATES:
        raise ValueError(f"Unknown niche '{niche}'. Available: {sorted(ADQL_TEMPLATES)}")
    return ADQL_TEMPLATES[niche].format(limit=int(limit))


def load_epoch_csv(csv_path: str | Path, source_id: str | None = None) -> EpochData:
    """Load Gaia DR4 `epoch_astrometry` or `epochalypse` CSV into standardized EpochData."""
    path = Path(csv_path)
    df = pd.read_csv(path)
    return epoch_dataframe_to_model(df, source_id=source_id or path.stem)


def epoch_dataframe_to_model(df: pd.DataFrame, source_id: str) -> EpochData:
    """Normalize any Gaia DR4 / DataLink / epochalypse DataFrame into an EpochData contract."""
    cols = {c.lower(): c for c in df.columns}

    def _pick(candidates: list[str], required: bool = True) -> str | None:
        for cand in candidates:
            if cand in cols:
                return cols[cand]
        if required:
            raise KeyError(f"Missing required column (tried {candidates}). Found: {list(df.columns)}")
        return None

    t_col = _pick(["obs_time_tcb_yr", "t_yr", "obs_time_tcb", "bjd", "time"])
    y_col = _pick(["centroid_pos_al_mas", "centroid_pos_al", "w_al", "al_pos_mas"])
    e_col = _pick(["centroid_pos_error_al_mas", "centroid_pos_error_al", "sigma_al", "al_err_mas"])
    p_col = _pick(["scan_pos_angle_rad", "scan_pos_angle", "psi"])
    pf_col = _pick(["parallax_factor_al", "pi_al"])
    fov_col = _pick(["fov"], required=False)

    t_raw = df[t_col].to_numpy(dtype=np.float64)
    if np.ptp(t_raw) > 50.0:
        t_yr = (t_raw - float(np.median(t_raw))) / JULIAN_YEAR_DAYS
    elif abs(float(np.median(t_raw))) > 1900.0:
        t_yr = t_raw - GAIA_DR4_REF_EPOCH_YR
    else:
        t_yr = t_raw

    psi_raw = df[p_col].to_numpy(dtype=np.float64)
    psi_rad = np.deg2rad(psi_raw) if np.max(np.abs(psi_raw)) > 2.0 * np.pi + 0.1 else psi_raw

    return EpochData(
        source_id=str(source_id),
        obs_time_tcb_yr=t_yr.tolist(),
        centroid_pos_al_mas=df[y_col].to_numpy(dtype=np.float64).tolist(),
        centroid_pos_error_al_mas=df[e_col].to_numpy(dtype=np.float64).tolist(),
        scan_pos_angle_rad=psi_rad.tolist(),
        parallax_factor_al=df[pf_col].to_numpy(dtype=np.float64).tolist(),
        fov=df[fov_col].to_numpy(dtype=int).tolist() if fov_col else None,
    )


def enrich_catalog_with_host_mass(df: pd.DataFrame) -> pd.DataFrame:
    """Attach empirical Gaia photometric host mass & uncertainty columns to a TAP result DataFrame."""
    out = df.copy()
    masses: list[float] = []
    errs: list[float] = []
    stages: list[str] = []
    for _, row in out.iterrows():
        plx = float(row.get("parallax", row.get("parallax_mas", 10.0)))
        plx_err = float(row.get("parallax_error", row.get("parallax_error_mas", 0.05)))
        g_mag = float(row.get("phot_g_mean_mag", 12.0))
        bp_rp = float(row.get("bp_rp", 1.5)) if not pd.isna(row.get("bp_rp", 1.5)) else 1.5
        est = estimate_host_mass_from_gaia(g_mag, max(plx, 0.05), bp_rp, max(plx_err, 0.005))
        masses.append(est.mass_msun)
        errs.append(est.mass_err_msun)
        stages.append(est.evolutionary_stage)
    out["host_mass_msun"] = masses
    out["host_mass_err_msun"] = errs
    out["evolutionary_stage"] = stages
    return out


class GaiaDR4Client:
    """Resumable ESA Gaia DR4 TAP + DataLink client with local disk caching and retry backoff."""

    def __init__(
        self,
        gaia_backend: Any | None = None,
        data_release: str = "Gaia DR4",
        max_retries: int = 3,
        backoff_s: float = 2.0,
    ) -> None:
        self._backend = gaia_backend
        self.data_release = data_release
        self.max_retries = max_retries
        self.backoff_s = backoff_s

    def _get_gaia(self) -> Any:
        if self._backend is not None:
            return self._backend
        try:
            from astroquery.gaia import Gaia  # type: ignore

            return Gaia
        except ImportError as exc:
            raise RuntimeError(
                "astroquery is required for live Gaia DR4 queries. Install with: pip install astropy astroquery"
            ) from exc

    def fetch_catalog(
        self,
        niche: str,
        output_csv: str | Path,
        limit: int = 5000,
    ) -> pd.DataFrame:
        """Execute an async ADQL query against ESA Gaia TAP, enrich host masses, and save CSV."""
        gaia = self._get_gaia()
        query = get_adql_query(niche, limit=limit)
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                job = gaia.launch_job_async(query)
                table = job.get_results()
                df = table.to_pandas()
                df = enrich_catalog_with_host_mass(df)
                out = Path(output_csv)
                out.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(out, index=False)
                return df
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(self.backoff_s * (2**attempt))
        raise RuntimeError(f"Gaia TAP query failed after {self.max_retries} retries: {last_err}")

    def fetch_epoch_astrometry(
        self,
        source_ids: list[str | int],
        cache_dir: str | Path,
        chunk_size: int = 50,
        sleep_s: float = 0.5,
    ) -> dict[str, Path]:
        """Download EPOCH_ASTROMETRY DataLink products in resumable cached chunks."""
        gaia = self._get_gaia()
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)

        saved: dict[str, Path] = {}
        missing: list[str] = []
        for raw_id in source_ids:
            sid = str(raw_id)
            target_csv = cdir / f"{sid}_epoch_astrometry.csv"
            if target_csv.exists():
                saved[sid] = target_csv
            else:
                missing.append(sid)

        for start in range(0, len(missing), chunk_size):
            batch = missing[start : start + chunk_size]
            last_err: Exception | None = None
            datalink: dict[str, Any] | None = None
            for attempt in range(self.max_retries):
                try:
                    datalink = gaia.load_data(
                        ids=batch,
                        data_release=self.data_release,
                        retrieval_type="EPOCH_ASTROMETRY",
                        data_structure="INDIVIDUAL",
                        verbose=False,
                    )
                    break
                except Exception as exc:
                    last_err = exc
                    if attempt + 1 < self.max_retries:
                        time.sleep(self.backoff_s * (2**attempt))
            if datalink is None:
                raise RuntimeError(f"Gaia DataLink batch failed after {self.max_retries} retries: {last_err}")

            # Parse returned DataLink dictionary (keys contain source_id, values are lists of astropy Tables/DataFrames)
            for key, products in datalink.items():
                matched_sid = next((sid for sid in batch if sid in str(key)), None)
                if matched_sid is None or not products:
                    continue
                prod = products[0]
                df = prod.to_pandas() if hasattr(prod, "to_pandas") else pd.DataFrame(prod)
                out_csv = cdir / f"{matched_sid}_epoch_astrometry.csv"
                df.to_csv(out_csv, index=False)
                saved[matched_sid] = out_csv

            if start + chunk_size < len(missing) and sleep_s > 0.0:
                time.sleep(sleep_s)

        return saved


def export_for_exoplanetlab(epochs: EpochData, metadata: SourceMetadata, output_dir: str | Path) -> Path:
    """Export a surviving finalist into a clean Gaia DR4 CSV + metadata bundle ready for ExoPlanetLab MCMC."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(
        {
            "obs_time_tcb": np.asarray(epochs.obs_time_tcb_yr) * JULIAN_YEAR_DAYS + GAIA_DR4_REF_TCB_DAYS,
            "centroid_pos_al": epochs.centroid_pos_al_mas,
            "centroid_pos_error_al": epochs.centroid_pos_error_al_mas,
            "scan_pos_angle": epochs.scan_pos_angle_rad,
            "parallax_factor_al": epochs.parallax_factor_al,
        }
    )
    csv_file = out / f"{metadata.source_id}_epoch_astrometry.csv"
    df.to_csv(csv_file, index=False)

    meta_file = out / f"{metadata.source_id}_metadata.json"
    meta_file.write_text(json.dumps(metadata.model_dump(), indent=2), encoding="utf-8")
    return csv_file
