"""Native Parquet loader for dyahalomi/epochalypse Gaia DR4 simulated benchmark catalogs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from star_finder.physics.kepler import JULIAN_YEAR_DAYS
from star_finder.schemas import EpochData, SourceMetadata


@dataclass
class EpochalypseSample:
    """One system loaded from epochalypse Parquet shards with isolated ground truth."""

    metadata: SourceMetadata
    epochs: EpochData
    n_true_companions: int
    truth_params: dict[str, Any]


def _pick_col(df: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise KeyError(f"Missing expected column (tried {candidates}). Available: {list(df.columns)}")
    return None


def load_epochalypse_parquet(
    epochs_parquet: str | Path,
    solutions_parquet: str | Path,
    n_true_companions: int,
    max_systems: int | None = None,
    min_snr: float | None = None,
) -> list[EpochalypseSample]:
    """Load paired epochalypse Parquet tables (epochs + injected solutions) into star_finder objects.

    Supports column naming conventions documented in Yahalomi et al. (2026) / Zenodo 10.5281/zenodo.23789041.
    """
    ep_df = pd.read_parquet(epochs_parquet)
    sol_df = pd.read_parquet(solutions_parquet)

    sid_sol = _pick_col(sol_df, ["source_id", "system_id", "gaia_source_id", "id"])
    sid_ep = _pick_col(ep_df, ["source_id", "system_id", "gaia_source_id", "id"])

    # Optional SNR filter for detectable sub-populations
    snr_col = _pick_col(sol_df, ["snr", "snr_1", "total_snr", "min_snr"], required=False)
    if min_snr is not None and snr_col is not None and n_true_companions > 0:
        sol_df = sol_df[sol_df[snr_col] >= min_snr]

    if max_systems is not None:
        sol_df = sol_df.head(max_systems)

    t_col = _pick_col(ep_df, ["obs_time_tcb_yr", "t_yr", "obs_time_tcb", "obs_time", "t", "time_days"])
    y_col = _pick_col(ep_df, ["centroid_pos_al_mas", "centroid_pos_al", "al_pos_mas", "al_pos", "w_al"])
    e_col = _pick_col(ep_df, ["centroid_pos_error_al_mas", "centroid_pos_error_al", "al_err_mas", "al_err", "sigma_al"])
    p_col = _pick_col(ep_df, ["scan_pos_angle_rad", "scan_pos_angle", "scan_angle", "psi"])
    pf_col = _pick_col(ep_df, ["parallax_factor_al", "parallax_factor", "pi_al"])
    fov_col = _pick_col(ep_df, ["fov", "field_of_view"], required=False)

    grouped = ep_df.groupby(sid_ep)
    samples: list[EpochalypseSample] = []

    for _, row in sol_df.iterrows():
        raw_sid = row[sid_sol]
        if raw_sid not in grouped.groups:
            continue
        sub = grouped.get_group(raw_sid)
        if len(sub) < 15:
            continue

        t_raw = sub[t_col].to_numpy(dtype=np.float64)
        if np.ptp(t_raw) > 50.0:
            t_yr = (t_raw - float(np.median(t_raw))) / JULIAN_YEAR_DAYS
        elif abs(float(np.median(t_raw))) > 1900.0:
            t_yr = t_raw - 2017.5
        else:
            t_yr = t_raw

        psi_raw = sub[p_col].to_numpy(dtype=np.float64)
        psi_rad = np.deg2rad(psi_raw) if np.max(np.abs(psi_raw)) > 2.0 * np.pi + 0.1 else psi_raw

        sid = str(raw_sid)
        plx = float(row.get("parallax", row.get("parallax_mas", 20.0)))
        plx_err = float(row.get("parallax_error", row.get("parallax_error_mas", max(0.02, plx / 50.0))))
        host_mass = float(row.get("host_mass_msun", row.get("m_star", row.get("mass_star", 0.6))))
        bp_rp = float(row.get("bp_rp", 1.5))
        g_mag = float(row.get("phot_g_mean_mag", row.get("g_mag", 11.5)))

        meta = SourceMetadata(
            source_id=sid,
            ra_deg=float(row.get("ra", row.get("ra_deg", 0.0))),
            dec_deg=float(row.get("dec", row.get("dec_deg", 0.0))),
            parallax_mas=max(plx, 0.1),
            parallax_error_mas=max(plx_err, 0.005),
            phot_g_mean_mag=g_mag,
            bp_rp=bp_rp,
            host_mass_msun=max(0.08, min(host_mass, 15.0)),
            visibility_periods_used=int(row.get("visibility_periods_used", 22)),
            ground_truth_label=f"epochalypse_{n_true_companions}c",
        )
        epochs = EpochData(
            source_id=sid,
            obs_time_tcb_yr=t_yr.tolist(),
            centroid_pos_al_mas=sub[y_col].to_numpy(dtype=np.float64).tolist(),
            centroid_pos_error_al_mas=sub[e_col].to_numpy(dtype=np.float64).tolist(),
            scan_pos_angle_rad=psi_rad.tolist(),
            parallax_factor_al=sub[pf_col].to_numpy(dtype=np.float64).tolist(),
            fov=sub[fov_col].to_numpy(dtype=int).tolist() if fov_col else None,
        )

        truth_params = {
            k: (v.item() if hasattr(v, "item") else v)
            for k, v in row.items()
            if any(tok in str(k).lower() for tok in ("period", "mass", "ecc", "snr", "a0", "inc"))
        }
        samples.append(
            EpochalypseSample(
                metadata=meta,
                epochs=epochs,
                n_true_companions=n_true_companions,
                truth_params=truth_params,
            )
        )

    return samples
