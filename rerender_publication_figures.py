"""Re-render publication-grade ApJ/Nature figures for all Top 15 submission-pack targets
(updating both the Mission Control web dashboard and the Zenodo reproducibility bundle).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from star_finder.exotic_hunt import _stream_matching_ids_from_parquet_keys
from star_finder.io.gaia_cdn import list_s3_prefix
from star_finder.io.gaia_dr4 import GAIA_DR4_REF_TCB_DAYS
from star_finder.joint_hunt import render_plain_english_proof_plot
from star_finder.physics.kepler import JULIAN_YEAR_DAYS
from star_finder.schemas import EpochData


def _load_epoch_from_export(csv_path: Path, sid: str) -> EpochData:
    df = pd.read_csv(csv_path)
    t_yr = (df["obs_time_tcb"].to_numpy(dtype=float) - GAIA_DR4_REF_TCB_DAYS) / JULIAN_YEAR_DAYS
    return EpochData(
        source_id=sid,
        obs_time_tcb_yr=t_yr.tolist(),
        centroid_pos_al_mas=df["centroid_pos_al"].to_numpy(dtype=float).tolist(),
        centroid_pos_error_al_mas=df["centroid_pos_error_al"].to_numpy(dtype=float).tolist(),
        scan_pos_angle_rad=df["scan_pos_angle"].to_numpy(dtype=float).tolist(),
        parallax_factor_al=df["parallax_factor_al"].to_numpy(dtype=float).tolist(),
    )


def main() -> None:
    only_ids = set(sys.argv[1:])
    top15 = json.loads(
        Path("runs/submission_pack/rnaas_mini_catalog/submission_catalog_top15.json").read_text(encoding="utf-8")
    )
    if only_ids:
        top15 = [r for r in top15 if str(r["source_id"]) in only_ids]
    run_candidates = [
        Path("runs/dr4_exotic_hunt_wave2_120s"),
        Path("runs/dr4_exotic_hunt_40s"),
        Path("runs/dr4_joint_3d_hunt"),
    ]

    rvs_cols = [
        "source_id", "obs_time_rv", "radial_velocity", "radial_velocity_error",
        "rv_validity_flag", "outlier_status", "rv_outlier_probability",
    ]

    # Group by sector so we only list S3 once per sector
    sector_cache: dict[str, list[str]] = {}
    for idx, rec in enumerate(top15, 1):
        sid = str(rec["source_id"])
        src_run = None
        for rdir in run_candidates:
            if (rdir / "findings" / sid / f"{sid}_dossier.json").exists():
                src_run = rdir
                break
        if src_run is None:
            print(f"[{idx}/15] SKIP {sid}: source run not found")
            continue

        csv_path = src_run / "exoplanetlab_exports" / f"{sid}_epoch_astrometry.csv"
        dos_path = src_run / "findings" / sid / f"{sid}_dossier.json"
        if not csv_path.exists():
            print(f"[{idx}/15] SKIP {sid}: epoch CSV missing")
            continue

        ep = _load_epoch_from_export(csv_path, sid)
        dos = json.loads(dos_path.read_text(encoding="utf-8"))
        comp = dos["model_comparison"]["h1_kepler"]["components"][0]

        # Stream ONLY this source's raw RVS rows from its exact sector on CDN
        sec = str(rec.get("sector") or "")
        rvs_df = None
        if sec:
            rel_dir = sec.replace("_sector_", "/sector_") + "/"
            if rel_dir not in sector_cache:
                try:
                    _, files = list_s3_prefix(f"Gaia/gdr4/Spectroscopy/RvsEpochParametersSingle/data/{rel_dir}", max_keys=60)
                    sector_cache[rel_dir] = sorted(k for k, _ in files if k.endswith(".parquet"))
                except Exception:
                    sector_cache[rel_dir] = []
            keys = sector_cache[rel_dir]
            if keys:
                rvs_df = _stream_matching_ids_from_parquet_keys(keys, {int(sid)}, rvs_cols)

        tag = str(rec.get("science_tag") or "3D_ORBIT")
        m2 = float(rec["m2_min_msun"])
        m2_str = f"{rec['m2_min_mjup']:.1f} M_Jup" if m2 < 0.085 else f"{m2:.2f} M☉"
        title_tag = (
            f"{tag} | P={rec['p_ast_days']:.2f} d (RVS {rec['p_rv_days']:.2f} d) | "
            f"i={rec['inc_deg']:.1f}° | M2={m2_str}"
        )
        out_diag = src_run / "findings" / sid / f"{sid}_diagnostic.png"
        out_pe = src_run / "findings" / sid / f"{sid}_plain_english_verification.png"
        corr_r, rv_dchi2 = render_plain_english_proof_plot(ep, comp, rvs_df, sid, title_tag, out_diag)
        if out_pe.exists():
            out_pe.write_bytes(out_diag.read_bytes())
        print(f"[{idx:2d}/15] Re-rendered {sid} ({tag}) -> r={corr_r:.2f}, RV_dchi2={rv_dchi2} -> {out_diag}", flush=True)


if __name__ == "__main__":
    main()
