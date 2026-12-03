"""Wedge 2 Runner: 2nd-Companion Residual Hunt in High-TUWE Gaia DR4 NssTwoBodyOrbit Stars.

Streams nearby (d <= 90 pc, G = 6.5-13.5) Gaia DR4 NssTwoBodyOrbit (Orbital / AstroSpectroSB1)
systems that are ABSENT from NssMultipleOrbits yet still have elevated post-fit excess
(tuwe >= 1.40 or astrometric_jitter >= 0.12 mas), runs simultaneous 2-companion (H2)
orthogonalized residual periodograms + 120-trial scan-law permutation FAP, and outputs
any statistically significant 2nd-companion candidates!

Outputs:
  - runs/audit_v4/wedge2_nss_residual_2nd_companions.json
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from star_finder.io.gaia_cdn import (
    CDN_BASE,
    HttpRangeFile,
    aggregate_dr4_transits,
    list_s3_prefix_all,
    read_remote_parquet,
)
from star_finder.io.host_mass import estimate_host_mass_from_gaia
from star_finder.nss_residual_hunt import search_second_companion_residual
from star_finder.schemas import EpochData, SourceMetadata


def _worker_one(job: dict[str, Any]) -> dict[str, Any]:
    ep = EpochData(**job["epochs"])
    meta = SourceMetadata(**job["meta"])
    res = search_second_companion_residual(
        ep, meta, job["orbit1"], min_delta_bic_h2=25.0, n_permutations=120, max_fap=0.01, seed=job["seed"]
    )
    return {**job["info"], **res}


def _stream_ids(keys: list[str], want_ids: set[int], cols: list[str]) -> pd.DataFrame:
    chunks = []
    for k in keys:
        rf = HttpRangeFile(CDN_BASE + k.lstrip("/"))
        pf = pq.ParquetFile(rf)
        leaf = pf.schema.names
        if "source_id" not in leaf:
            continue
        sid_idx = leaf.index("source_id")
        rgs = []
        for rg_i in range(pf.num_row_groups):
            st = pf.metadata.row_group(rg_i).column(sid_idx).statistics
            if st is not None and st.has_min_max:
                smin, smax = int(st.min), int(st.max)
                if not any(smin <= tid <= smax for tid in want_ids):
                    continue
            rgs.append(rg_i)
        if not rgs:
            continue
        use_cols = [c for c in cols if c in pf.schema_arrow.names]
        tbl = pf.read_row_groups(rgs, columns=use_cols, use_threads=False)
        df = tbl.to_pandas()
        sub = df[df["source_id"].astype("int64").isin(want_ids)]
        if len(sub) > 0:
            chunks.append(sub)
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def main() -> None:
    t0 = time.time()
    out_dir = Path("runs/audit_v4")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Scan 12 rich nearby-star DR4 regions for high-TUWE NssTwoBodyOrbit residual 2nd companions
    regions = [
        "region=0031", "region=0100", "region=0120", "region=020",
        "region=1320", "region=2030", "region=2113", "region=2120",
        "region=3002", "region=3112", "region=411", "region=5003",
    ]
    print(f"=== WEDGE 2: Scanning {len(regions)} DR4 regions for High-TUWE NssTwoBodyOrbit 2nd Companions ===", flush=True)

    ep_cols = [
        "source_id", "obs_time_tcb", "obs_time_bary_corr", "centroid_pos_al",
        "centroid_pos_error_al", "scan_pos_angle", "parallax_factor_al",
        "used_by_agis_al", "multipeak", "blended",
    ]
    jobs: list[dict[str, Any]] = []
    for reg in regions:
        if len(jobs) >= 48:
            break
        rel = f"{reg}/sector_001/"
        _, tbo_files = list_s3_prefix_all(f"Gaia/gdr4/Non-single_stars/NssTwoBodyOrbit/data/{rel}")
        tbo_keys = sorted(k for k, _ in tbo_files if k.endswith(".parquet"))
        if not tbo_keys:
            continue
        tbo_df, _ = read_remote_parquet(
            tbo_keys[0],
            columns=["source_id", "solution_type", "period", "eccentricity", "t_periastron", "tuwe", "astrometric_jitter"],
        )
        # Exclude any star already in NssMultipleOrbits!
        mult_ids: set[int] = set()
        _, m_files = list_s3_prefix_all(f"Gaia/gdr4/Non-single_stars/NssMultipleOrbits/data/{rel}")
        for mk, _ in m_files:
            if mk.endswith(".parquet"):
                mdf, _ = read_remote_parquet(mk, columns=["source_id"])
                mult_ids.update(int(x) for x in mdf["source_id"].dropna().to_numpy())

        hi = tbo_df[
            tbo_df["solution_type"].isin(["Orbital", "AstroSpectroSB1"])
            & (~tbo_df["source_id"].astype("int64").isin(mult_ids))
            & (tbo_df["period"] >= 45.0) & (tbo_df["period"] <= 1400.0)
            & ((tbo_df["tuwe"].fillna(0.0) >= 1.40) | (tbo_df["astrometric_jitter"].fillna(0.0) >= 0.12))
        ].copy()
        if len(hi) == 0:
            continue

        _, gs_files = list_s3_prefix_all(f"Gaia/gdr4/GaiaSource/data/{rel}")
        gs_keys = sorted(k for k, _ in gs_files if k.endswith(".parquet"))
        gs_df, _ = read_remote_parquet(
            gs_keys[0],
            columns=["source_id", "ra", "dec", "parallax", "parallax_error", "phot_g_mean_mag", "bp_rp", "ipd_frac_multi_peak"],
        )
        gs_near = gs_df[
            (gs_df["parallax"] >= 11.0)  # d <= 91 pc!
            & (gs_df["phot_g_mean_mag"] >= 6.5) & (gs_df["phot_g_mean_mag"] <= 13.5)
            & (gs_df["ipd_frac_multi_peak"].fillna(0.0) < 5.0)
        ]
        merged = hi.merge(gs_near, on="source_id", how="inner")
        if len(merged) == 0:
            continue
        cand_ids = set(int(x) for x in merged["source_id"].astype("int64").tolist()[:10])
        _, ep_files = list_s3_prefix_all(f"Gaia/gdr4/Golden_sample/EpochAstrometryGoldenSample/data/{rel}")
        ep_keys = sorted(k for k, _ in ep_files if k.endswith(".parquet"))
        ep_all = _stream_ids(ep_keys, cand_ids, ep_cols)
        if len(ep_all) == 0:
            continue

        for rec in merged.to_dict(orient="records"):
            if len(jobs) >= 48:
                break
            sid_i = int(rec["source_id"])
            sub_e = ep_all[ep_all["source_id"].astype("int64") == sid_i]
            if len(sub_e) < 30:
                continue
            ep_obj = aggregate_dr4_transits(sid_i, sub_e)
            if ep_obj is None or ep_obj.n_epochs < 35:
                continue
            hm = estimate_host_mass_from_gaia(
                float(rec["phot_g_mean_mag"]), float(rec["parallax"]),
                float(rec["bp_rp"]) if pd.notna(rec["bp_rp"]) else 1.1,
                max(0.015, float(rec["parallax_error"])),
            )
            meta = SourceMetadata(
                source_id=str(sid_i),
                ra_deg=float(rec["ra"]), dec_deg=float(rec["dec"]),
                parallax_mas=float(rec["parallax"]), parallax_error_mas=max(0.015, float(rec["parallax_error"])),
                phot_g_mean_mag=float(rec["phot_g_mean_mag"]),
                bp_rp=float(rec["bp_rp"]) if pd.notna(rec["bp_rp"]) else 1.1,
                host_mass_msun=hm.mass_msun, host_mass_err_msun=hm.mass_err_msun,
            )
            jobs.append({
                "seed": 9000 + len(jobs),
                "epochs": ep_obj.model_dump(),
                "meta": meta.model_dump(),
                "orbit1": {
                    "period_days": float(rec["period"]),
                    "eccentricity": float(rec["eccentricity"]),
                    "t_periastron_days": float(rec["t_periastron"]) if pd.notna(rec["t_periastron"]) else 0.0,
                },
                "info": {
                    "region": reg,
                    "solution_type": str(rec["solution_type"]),
                    "g_mag": round(float(rec["phot_g_mean_mag"]), 2),
                    "dist_pc": round(1000.0 / float(rec["parallax"]), 1),
                    "tuwe": round(float(rec["tuwe"]), 2) if pd.notna(rec["tuwe"]) else None,
                    "dpac_jitter_mas": round(float(rec["astrometric_jitter"]), 3) if pd.notna(rec["astrometric_jitter"]) else None,
                },
            })
        print(f"  [Wedge 2 harvest] {reg}: queued {len(jobs)} high-TUWE nearby NssTwoBodyOrbit stars", flush=True)

    screened = []
    detections = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, res in enumerate(ex.map(_worker_one, jobs), 1):
            screened.append(res)
            if res.get("detected"):
                detections.append(res)
                print(
                    f"  [Wedge 2 HIT {len(detections)}] {res['source_id']} (G={res['g_mag']}, d={res['dist_pc']} pc) | "
                    f"P1={res['orbit1_period_days']:.1f}d -> NEW P2={res['orbit2_period_days']:.1f}d | "
                    f"M2_min={res['orbit2_m2_min_mjup']:.1f} MJ ({res['orbit2_m2_min_msun']:.3f} Msun) | "
                    f"dBIC_H2={res['delta_bic_h2_vs_h1']:.1f} | FAP={res['empirical_fap']:.4f}",
                    flush=True,
                )

    out_path = out_dir / "wedge2_nss_residual_2nd_companions.json"
    out_path.write_text(json.dumps({"screened_count": len(screened), "detections_count": len(detections), "detections": detections, "all_screened": screened}, indent=2), encoding="utf-8")
    print(f"\nDONE WEDGE 2 in {time.time() - t0:.1f}s: {len(detections)}/{len(screened)} 2nd-companion candidates -> {out_path}")


if __name__ == "__main__":
    main()
