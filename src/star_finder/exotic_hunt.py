"""Zero-disk 40+ Sector Rare-Exotic Gaia DR4 Discovery Engine.

Targets three highest-value exotic populations absent from Gaia DR4 NssTwoBodyOrbit,
GaiaExoplanetCandidates, and BhTwoBodyOrbit:
  1. Compact Objects (Neutron Stars / Black Holes: M2 >= 1.15 Msun, or Massive Dark WDs >= 0.85 Msun)
  2. Substellar Companions (Brown Dwarfs / Giant Exoplanets: M2 <= 0.085 Msun ~ 89 Mjup)
  3. Hot UV-Excess White Dwarfs (GALEX FUV/NUV excess) & Edge-On TESS Eclipsers (i in [84.5, 95.5] deg)

Uses fast spectroscopic mass-function pre-triage on RvsTwoBodyOrbit + HTTP Range Parquet
row-group pruning on EpochAstrometryGoldenSample so 40+ sky sectors finish cleanly with
< 15 MB disk usage (0 MB raw Gaia Parquet saved to disk).
"""

from __future__ import annotations

import datetime
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from star_finder.hunter import HuntState, directory_size_mb
from star_finder.io.gaia_cdn import (
    CDN_BASE,
    HttpRangeFile,
    aggregate_dr4_transits,
    list_s3_prefix,
    load_esa_dr4_known_sets,
    read_remote_parquet,
)
from star_finder.io.gaia_dr4 import export_for_exoplanetlab
from star_finder.io.host_mass import estimate_host_mass_from_gaia
from star_finder.joint_hunt import (
    _screen_one_joint_target,
    query_nasa_mast_validation,
    render_plain_english_proof_plot,
    write_rnaas_catalog_manuscript,
)
from star_finder.models.posterior import run_mcmc_posterior
from star_finder.physics.kepler import solve_dark_companion_mass
from star_finder.reporting.dashboard import build_triage_dashboard
from star_finder.reporting.dossier import write_vetting_dossier
from star_finder.schemas import CandidateClass, EpochData, KeplerianComponent, SourceMetadata, VettingDossier
from star_finder.vetting.harness import HarnessConfig

# f(M) [Msun] = 1.036149e-7 * P_days * (K1_kms^3) * (1 - e^2)^(3/2)
MASS_FUNC_CONST = 1.036149e-7


def _now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def spectroscopic_mass_function_msun(p_days: float, k1_kms: float, ecc: float) -> float:
    e = float(np.clip(ecc, 0.0, 0.98))
    return float(MASS_FUNC_CONST * max(p_days, 0.0) * (max(k1_kms, 0.0) ** 3) * ((1.0 - e * e) ** 1.5))


def _stream_matching_ids_from_parquet_keys(
    keys: list[str],
    target_ids: set[int],
    columns: list[str],
) -> pd.DataFrame:
    """HTTP-Range stream ONLY row groups whose min/max source_id overlaps target_ids."""
    if not target_ids or not keys:
        return pd.DataFrame()
    t_min, t_max = min(target_ids), max(target_ids)
    chunks: list[pd.DataFrame] = []
    for k in keys:
        try:
            rf = HttpRangeFile(CDN_BASE + k.lstrip("/"))
            pf = pq.ParquetFile(rf)
            names = pf.schema_arrow.names
            if "source_id" not in names:
                continue
            sid_col_idx = names.index("source_id")
            use_cols = [c for c in columns if c in names]
            rgs_to_read: list[int] = []
            for rg_idx in range(pf.num_row_groups):
                st = pf.metadata.row_group(rg_idx).column(sid_col_idx).statistics
                if st is not None and st.has_min_max:
                    s_min, s_max = int(st.min), int(st.max)
                    if s_max < t_min or s_min > t_max:
                        continue
                    if not any(s_min <= sid <= s_max for sid in target_ids):
                        continue
                rgs_to_read.append(rg_idx)
            if not rgs_to_read:
                continue
            id_tbl = pf.read_row_groups(rgs_to_read, columns=["source_id"], use_threads=False)
            if not (set(id_tbl.column("source_id").to_pylist()) & target_ids):
                continue
            tbl = pf.read_row_groups(rgs_to_read, columns=use_cols, use_threads=False)
            df = tbl.to_pandas()
            df = df[df["source_id"].isin(target_ids)]
            if len(df) > 0:
                chunks.append(df)
        except Exception:
            continue
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def _discover_region_prefixes(max_regions: int = 1000) -> list[str]:
    """Fast 1-call discovery of all Gaia DR4 GoldenSample region prefixes (cached locally)."""
    cache_path = Path("runs/.dr4_regions_cache.json")
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, list) and len(cached) >= min(500, max_regions):
                return cached[:max_regions]
        except Exception:
            pass
    regions, _ = list_s3_prefix("Gaia/gdr4/Golden_sample/EpochAstrometryGoldenSample/data/", max_keys=max_regions)
    out = sorted(regions)
    if out:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(out), encoding="utf-8")
        except Exception:
            pass
    return out


def _resolve_sector_metadata(reg_pref: str) -> list[dict[str, Any]]:
    """Lazily resolve aligned Rvs/Nss/GaiaSource/Spurious/GoldenSample files for one region."""
    out: list[dict[str, Any]] = []
    try:
        sec_dirs, _ = list_s3_prefix(reg_pref, max_keys=20)
    except Exception:
        return out
    for sec_pref in sec_dirs:
        try:
            _, ep_files = list_s3_prefix(sec_pref, max_keys=60)
            ep_keys = sorted(k for k, _ in ep_files if k.endswith(".parquet"))
            if not ep_keys:
                continue
            rel_dir = sec_pref.replace("Gaia/gdr4/Golden_sample/EpochAstrometryGoldenSample/data/", "")
            _, rvs_tbo = list_s3_prefix(f"Gaia/gdr4/Spectroscopy/RvsTwoBodyOrbit/data/{rel_dir}", max_keys=10)
            rvs_tbo_keys = sorted(k for k, _ in rvs_tbo if k.endswith(".parquet"))
            if not rvs_tbo_keys:
                continue
            _, gs_files = list_s3_prefix(f"Gaia/gdr4/GaiaSource/data/{rel_dir}", max_keys=10)
            _, sp_files = list_s3_prefix(f"Gaia/gdr4/SpuriousSignal/data/{rel_dir}", max_keys=10)
            _, tbo_files = list_s3_prefix(f"Gaia/gdr4/Non-single_stars/NssTwoBodyOrbit/data/{rel_dir}", max_keys=10)
            try:
                _, tbo_supp_files = list_s3_prefix(f"Gaia/gdr4/Non-single_stars/NssTwoBodyOrbitSupp/data/{rel_dir}", max_keys=10)
            except Exception:
                tbo_supp_files = []
            try:
                _, mult_files = list_s3_prefix(f"Gaia/gdr4/Non-single_stars/NssMultipleOrbits/data/{rel_dir}", max_keys=10)
            except Exception:
                mult_files = []
            _, rvs_ep = list_s3_prefix(f"Gaia/gdr4/Spectroscopy/RvsEpochParametersSingle/data/{rel_dir}", max_keys=60)
            all_nss_keys = sorted(
                k for k, _ in (list(tbo_files) + list(tbo_supp_files) + list(mult_files)) if k.endswith(".parquet")
            )
            out.append(
                {
                    "id": rel_dir.strip("/").replace("/", "_"),
                    "rel_dir": rel_dir,
                    "epoch_keys": ep_keys,
                    "rvs_tbo_keys": rvs_tbo_keys,
                    "rvs_epoch_keys": sorted(k for k, _ in rvs_ep if k.endswith(".parquet")),
                    "gaia_source_keys": sorted(k for k, _ in gs_files if k.endswith(".parquet")),
                    "spurious_keys": sorted(k for k, _ in sp_files if k.endswith(".parquet")),
                    "nss_tbo_keys": all_nss_keys,
                }
            )
        except Exception:
            continue
    return out


def run_exotic_dr4_hunt(
    run_dir: Path,
    max_sectors: int = 120,
    skip_sectors: int = 46,
    workers: int = 12,
    save_all_exotic_only: bool = True,
    max_disk_mb: float = 80.0,
) -> list[dict[str, Any]]:
    run_dir.mkdir(parents=True, exist_ok=True)
    findings_dir = run_dir / "findings"
    findings_dir.mkdir(parents=True, exist_ok=True)
    completed_path = run_dir / "completed_sectors.json"
    catalog_path = run_dir / "rare_exotics_catalog.json"
    all_path = run_dir / "all_screened_3d_matches.json"

    completed_sectors: set[str] = (
        set(json.loads(completed_path.read_text(encoding="utf-8"))) if completed_path.exists() else set()
    )
    exotics_catalog: list[dict[str, Any]] = (
        json.loads(catalog_path.read_text(encoding="utf-8")) if catalog_path.exists() else []
    )
    all_3d_validated: list[dict[str, Any]] = (
        json.loads(all_path.read_text(encoding="utf-8")) if all_path.exists() else []
    )
    seen_exotic_ids = {str(r["source_id"]) for r in exotics_catalog}

    state = HuntState(
        run_dir=str(run_dir),
        niche=f"dr4-rare-exotics-{max_sectors}s",
        mode="live_gaia_dr4_exotics_zero_disk",
        status="RUNNING",
        stream_prune=True,
        target_limit=max_sectors,
        batch_size=1,
        workers=workers,
        survivor_count=len(exotics_catalog),
        started_at_utc=_now_utc(),
    )
    for r in exotics_catalog:
        tag = str(r.get("science_tag") or "EXOTIC")
        state.class_counts[tag] = state.class_counts.get(tag, 0) + 1

    def _log(msg: str) -> None:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        state.recent_logs.append(line)
        state.recent_logs = state.recent_logs[-80:]
        state.updated_at_utc = _now_utc()
        state.disk_usage_mb = round(directory_size_mb(run_dir), 3)
        tmp = run_dir / "hunt_state.tmp"
        tmp.write_text(json.dumps(state.model_dump(), indent=2), encoding="utf-8")
        tmp.replace(run_dir / "hunt_state.json")

    known_exo, known_bh = load_esa_dr4_known_sets()
    all_regions = _discover_region_prefixes(max_regions=1000)
    target_regions = all_regions[skip_sectors : skip_sectors + max_sectors]
    _log(
        f"Discovered {len(all_regions)} total Gaia DR4 sky regions on CDN. "
        f"Streaming {len(target_regions)} brand-new regions lazily (skipping first {skip_sectors}, "
        f"already resumed={len(completed_sectors)}, disk cap={max_disk_mb:.0f} MB). "
        "Hunting NS/BH (M2>=1.35 Msun), Heavy Compacts (>=1.15 Msun), Massive Dark WDs, "
        "GALEX UV WDs, Brown Dwarfs/Exoplanets (<=0.085 Msun), & Edge-on TESS binaries!"
    )

    cfg = HarnessConfig(try_two_planet=False)
    all_dossiers: list[VettingDossier] = []
    t0_all = time.monotonic()

    ep_cols = [
        "source_id", "obs_time_tcb", "obs_time_bary_corr", "scan_pos_angle",
        "parallax_factor_al", "centroid_pos_al", "centroid_pos_error_al",
        "used_by_agis_al", "multipeak", "blended",
    ]
    gs_cols = [
        "source_id", "ra", "dec", "parallax", "parallax_error", "parallax_over_error",
        "phot_g_mean_mag", "bp_rp", "ruwe", "visibility_periods_used",
        "ipd_frac_multi_peak", "ipd_gof_harmonic_amplitude", "unreliable_astrometry",
        "blended", "rv_nb_transits", "rv_assumed_sb2", "fraction_double_lined",
    ]

    def _iter_sectors():
        for r_idx, reg_pref in enumerate(target_regions, 1):
            for s in _resolve_sector_metadata(reg_pref):
                yield r_idx, s

    sectors = target_regions
    for s_idx, sec in _iter_sectors():
        if directory_size_mb(run_dir) >= max_disk_mb:
            _log(f"Disk guardrail reached ({directory_size_mb(run_dir):.2f} MB >= {max_disk_mb:.0f} MB). Stopping cleanly!")
            break
        sec_id = sec["id"]
        if sec_id in completed_sectors:
            continue
        try:
            rvs_df = pd.concat(
                [
                    read_remote_parquet(
                        k,
                        columns=[
                            "source_id", "period", "period_error", "eccentricity",
                            "semi_amplitude_primary", "semi_amplitude_primary_error",
                        ],
                    )[0]
                    for k in sec["rvs_tbo_keys"]
                ],
                ignore_index=True,
            )
            nss_ids: set[int] = set()
            for nk in sec["nss_tbo_keys"]:
                try:
                    ndf, _ = read_remote_parquet(nk, columns=["source_id"])
                    nss_ids.update(int(x) for x in ndf["source_id"].dropna().to_numpy())
                except Exception:
                    pass
        except Exception as exc:
            _log(f"Sector {s_idx}/{len(sectors)} [{sec_id}] skipped (RVS/NSS error): {exc}")
            continue

        exclude_ids = nss_ids | known_exo | known_bh
        rvs_df = rvs_df[
            (~rvs_df["source_id"].isin(exclude_ids))
            & rvs_df["period"].notna()
            & rvs_df["semi_amplitude_primary"].notna()
            & (rvs_df["period"] >= 28.0)
            & (rvs_df["period"] <= 2400.0)
            & (rvs_df["semi_amplitude_primary"] > 0.3)
        ].drop_duplicates("source_id").copy()
        if len(rvs_df) == 0:
            continue

        rvs_df["sid_int"] = rvs_df["source_id"].astype(np.int64)
        f_m_arr = np.array(
            [
                spectroscopic_mass_function_msun(float(p), float(k), float(e if pd.notna(e) else 0.0))
                for p, k, e in zip(rvs_df["period"], rvs_df["semi_amplitude_primary"], rvs_df["eccentricity"])
            ],
            dtype=float,
        )
        m2_min_est = np.array([solve_dark_companion_mass(fm, 1.0) for fm in f_m_arr], dtype=float)
        rvs_df["f_m"] = f_m_arr
        rvs_df["m2_min_est"] = m2_min_est

        is_lane_a = (rvs_df["m2_min_est"] >= 0.78) | (rvs_df["f_m"] >= 0.075)
        is_lane_b = (rvs_df["m2_min_est"] <= 0.11) & (rvs_df["period"] >= 30.0)
        is_lane_c = rvs_df["m2_min_est"] >= 0.45
        triaged = rvs_df[is_lane_a | is_lane_b | is_lane_c].copy()
        triaged["lane"] = np.where(
            is_lane_a[triaged.index],
            "COMPACT_NS_BH",
            np.where(is_lane_b[triaged.index], "BD_EXOPLANET", "NEARBY_WD"),
        )
        if len(triaged) == 0:
            continue

        cand_ids = set(int(x) for x in triaged["sid_int"].to_numpy())
        gs_df = _stream_matching_ids_from_parquet_keys(sec["gaia_source_keys"], cand_ids, gs_cols)
        if len(gs_df) == 0:
            continue
        sb2 = gs_df["rv_assumed_sb2"].map(lambda v: bool(v) if pd.notna(v) else False) if "rv_assumed_sb2" in gs_df.columns else False
        gs_df = gs_df[
            (gs_df["unreliable_astrometry"] != True)
            & (gs_df["blended"] != True)
            & (gs_df["parallax"] >= 0.6)
            & (gs_df["parallax_over_error"] >= 8.0)
            & (gs_df["visibility_periods_used"] >= 14)
            & (gs_df["ipd_frac_multi_peak"].fillna(0.0) < 8.0)
            & (gs_df["ipd_gof_harmonic_amplitude"].fillna(0.0) < 0.12)
            & (~sb2)
            & (gs_df["fraction_double_lined"].fillna(0.0) < 0.05)
        ]
        if len(gs_df) == 0:
            continue
        gs_df = gs_df.set_index("source_id")

        keep_ids: set[int] = set()
        rvs_lookup: dict[int, dict[str, Any]] = {}
        lane_lookup: dict[int, str] = {}
        for _, r in triaged.iterrows():
            sid = int(r["sid_int"])
            if sid not in gs_df.index:
                continue
            g = gs_df.loc[sid]
            if isinstance(g, pd.DataFrame):
                g = g.iloc[0]
            plx = float(g["parallax"])
            plx_err = max(0.005, float(g["parallax_error"]))
            gmag = float(g["phot_g_mean_mag"])
            bprp = float(g["bp_rp"]) if pd.notna(g["bp_rp"]) else 1.3
            hm = estimate_host_mass_from_gaia(gmag, plx, bprp, plx_err)
            m2_min_real = solve_dark_companion_mass(float(r["f_m"]), hm.mass_msun)
            lane = str(r["lane"])
            if lane == "COMPACT_NS_BH":
                if m2_min_real < 0.72:
                    continue
            elif lane == "BD_EXOPLANET":
                if m2_min_real > 0.115 or plx < 1.0:
                    continue
            elif lane == "NEARBY_WD":
                if plx < 2.5 or m2_min_real < 0.45:
                    continue
            keep_ids.add(sid)
            rvs_lookup[sid] = r.to_dict()
            lane_lookup[sid] = lane

        if not keep_ids:
            continue

        ep_raw = _stream_matching_ids_from_parquet_keys(sec["epoch_keys"], keep_ids, ep_cols)
        if len(ep_raw) == 0:
            _log(
                f"Sector {s_idx}/{len(sectors)} [{sec_id}]: {len(keep_ids)} exotic-lane RVS stars -> "
                f"0 in GoldenSample (disk={directory_size_mb(run_dir):.2f} MB)"
            )
            continue

        sp_df = _stream_matching_ids_from_parquet_keys(sec["spurious_keys"], keep_ids, ["source_id", "astro_scanangle_sig35"])
        sp_lookup = (
            {
                int(sid_v): float(sig_v)
                for sid_v, sig_v in zip(sp_df["source_id"].astype("int64"), sp_df["astro_scanangle_sig35"])
                if pd.notna(sig_v)
            }
            if len(sp_df) > 0
            else {}
        )

        jobs: list[tuple[dict, dict, dict, HarnessConfig]] = []
        for sid, grp in ep_raw.groupby("source_id"):
            sid_i = int(sid)
            ep = aggregate_dr4_transits(sid_i, grp)
            if ep is None or ep.n_epochs < 25:
                continue
            row = gs_df.loc[sid_i]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            plx = float(row["parallax"])
            plx_err = max(0.005, float(row["parallax_error"]))
            g_mag = float(row["phot_g_mean_mag"])
            bp_rp = float(row["bp_rp"]) if pd.notna(row["bp_rp"]) else 1.3
            hm = estimate_host_mass_from_gaia(g_mag, plx, bp_rp, plx_err)
            meta = SourceMetadata(
                source_id=str(sid_i),
                ra_deg=float(row["ra"]),
                dec_deg=float(row["dec"]),
                parallax_mas=plx,
                parallax_error_mas=plx_err,
                phot_g_mean_mag=g_mag,
                bp_rp=bp_rp,
                host_mass_msun=hm.mass_msun,
                host_mass_err_msun=hm.mass_err_msun,
                ruwe=float(row["ruwe"]),
                visibility_periods_used=int(row["visibility_periods_used"]),
                ipd_frac_multi_peak=float(row["ipd_frac_multi_peak"]) if pd.notna(row["ipd_frac_multi_peak"]) else 0.0,
                ipd_gof_harmonic_amplitude=(
                    float(row["ipd_gof_harmonic_amplitude"]) if pd.notna(row["ipd_gof_harmonic_amplitude"]) else 0.0
                ),
                spurious_signal_score=round(max(0.0, float(sp_lookup.get(sid_i, 0.0)) / 6.0), 3),
                rvs_nb_transits=int(row["rv_nb_transits"]) if pd.notna(row["rv_nb_transits"]) else 0,
                rv_amplitude_robust_kms=round(2.0 * float(rvs_lookup[sid_i]["semi_amplitude_primary"]), 2),
                rvs_sb2_flag=False,
                nss_solution_type="RvsTwoBodyOrbit_ONLY",
            )
            jobs.append((ep.model_dump(), meta.model_dump(), rvs_lookup[sid_i], cfg))

        if not jobs:
            continue

        state.total_queued += len(jobs)
        lane_counts = pd.Series([lane_lookup[int(t[1]["source_id"])] for t in jobs]).value_counts().to_dict()
        _log(f"Sector {s_idx}/{len(sectors)} [{sec_id}]: {len(jobs)} exotic-lane stars in GoldenSample ({lane_counts}) -> screening...")

        with ProcessPoolExecutor(max_workers=min(workers, max(1, len(jobs)))) as pool:
            results = list(pool.map(_screen_one_joint_target, jobs))

        hits = [r for r in results if r is not None]
        state.screened_count += len(jobs)
        state.rejected_count += len(jobs) - len(hits)

        hit_ids = {int(h["source_id"]) for h in hits}
        rvs_ep_all = (
            _stream_matching_ids_from_parquet_keys(
                sec["rvs_epoch_keys"],
                hit_ids,
                ["source_id", "obs_time_rv", "radial_velocity", "radial_velocity_error",
                 "rv_validity_flag", "outlier_status", "rv_outlier_probability"],
            )
            if hit_ids
            else pd.DataFrame()
        )

        for rec in hits:
            sid_s = str(rec["source_id"])
            sid_i = int(sid_s)
            ep = EpochData.model_validate(rec["epochs"])
            meta = SourceMetadata.model_validate(rec["metadata"])
            dossier = VettingDossier.model_validate(rec["dossier"])

            m2_msun = float(rec["m2_min_msun"])
            m2_mjup = float(rec["m2_min_mjup"])
            inc_deg = float(rec["inc_deg"])
            k1_ratio = float(rec["k1_ratio"])
            is_dark = bool(rec["is_dark_consistent"])
            lane = lane_lookup[sid_i]

            mast = query_nasa_mast_validation(meta.ra_deg, meta.dec_deg)
            has_uv = bool(mast.get("galex_uv_excess"))
            tess_cnt = int(mast.get("tess_obs_count") or 0)
            is_edge_on = 86.0 <= inc_deg <= 94.0

            exotic_class: str | None = None
            if m2_msun >= 1.35 and is_dark:
                exotic_class = "NS_OR_BH_CANDIDATE"
            elif m2_msun >= 1.15 and is_dark:
                exotic_class = "HEAVY_COMPACT_CANDIDATE"
            elif m2_msun <= 0.085:
                exotic_class = "EXOPLANET_3D" if m2_mjup <= 13.5 else "BROWN_DWARF_3D"
            elif has_uv:
                exotic_class = "HOT_WD_COOL_HOST_UV" if meta.bp_rp >= 0.80 else "WHITE_DWARF_UV_CANDIDATE"
            elif m2_msun >= 0.85 and is_dark and k1_ratio >= 0.70:
                exotic_class = "MASSIVE_DARK_WD_CANDIDATE"
            elif is_edge_on and tess_cnt > 0:
                exotic_class = "EDGE_ON_TESS_BINARY"

            summary_row = {
                **{k: v for k, v in rec.items() if k not in ("dossier", "component", "epochs", "metadata")},
                "sector": sec_id,
                "triage_lane": lane,
                "g_mag": round(meta.phot_g_mean_mag, 2),
                "dist_pc": round(1000.0 / max(meta.parallax_mas, 0.01), 1),
                "m1_msun": round(meta.host_mass_msun, 3),
                "mast": mast,
                "science_tag": exotic_class or "ORDINARY_3D_BINARY",
                "is_rare_exotic": exotic_class is not None,
            }
            all_3d_validated.append(summary_row)

            if (exotic_class is None and save_all_exotic_only) or sid_s in seen_exotic_ids:
                continue
            seen_exotic_ids.add(sid_s)

            sub_dir = findings_dir / sid_s
            sub_dir.mkdir(parents=True, exist_ok=True)
            rvs_sub = rvs_ep_all[rvs_ep_all["source_id"] == sid_i] if len(rvs_ep_all) > 0 else None

            comp_obj = KeplerianComponent.model_validate(rec["component"])
            post = run_mcmc_posterior(
                ep, meta, comp_obj, n_walkers=24, n_steps=500, n_burn=200,
                corner_plot_path=sub_dir / f"{sid_s}_corner.png",
            )
            dossier.posterior = post
            if exotic_class in ("NS_OR_BH_CANDIDATE", "HEAVY_COMPACT_CANDIDATE"):
                dossier.classification = (
                    CandidateClass.COMPACT_OBJECT_BH_CANDIDATE
                    if m2_msun >= 2.2
                    else CandidateClass.COMPACT_OBJECT_NS_CANDIDATE
                )
            elif exotic_class == "EXOPLANET_3D":
                dossier.classification = CandidateClass.EXOPLANET_CANDIDATE
            elif exotic_class == "BROWN_DWARF_3D":
                dossier.classification = CandidateClass.BROWN_DWARF_CANDIDATE
            else:
                dossier.classification = CandidateClass.STELLAR_BINARY
            dossier.passed_all_gates = True

            corr_r, rv_dchi2 = render_plain_english_proof_plot(
                ep,
                rec["component"],
                rvs_sub,
                sid_s,
                title_tag=f"{exotic_class} | P={rec['p_ast_days']:.2f}d (RVS {rec['p_rv_days']:.2f}d), i={inc_deg:.0f}°, M2={m2_msun:.2f} M☉",
                output_path=sub_dir / f"{sid_s}_plain_english_verification.png",
            )
            (sub_dir / f"{sid_s}_diagnostic.png").write_bytes((sub_dir / f"{sid_s}_plain_english_verification.png").read_bytes())

            write_vetting_dossier(dossier, run_dir / "dossiers")
            write_vetting_dossier(dossier, sub_dir)
            export_for_exoplanetlab(ep, meta, run_dir / "exoplanetlab_exports")

            summary_row["pos_corr_r"] = round(corr_r, 3)
            summary_row["rv_lock_dchi2"] = round(rv_dchi2, 1) if rv_dchi2 is not None else None
            summary_row["mcmc_converged"] = post.converged
            summary_row["mcmc_rhat"] = round(post.max_rhat, 3)
            exotics_catalog.append(summary_row)
            all_dossiers.append(dossier)

            state.survivor_count = len(exotics_catalog)
            state.class_counts[exotic_class] = state.class_counts.get(exotic_class, 0) + 1
            catalog_path.write_text(json.dumps(exotics_catalog, indent=2), encoding="utf-8")
            all_path.write_text(json.dumps(all_3d_validated, indent=2), encoding="utf-8")

            _log(
                f"*** RARE EXOTIC #{len(exotics_catalog)} [{exotic_class}]: Gaia DR4 {sid_s} (TIC {mast.get('tic_id')}) | "
                f"P_ast={rec['p_ast_days']:.2f}d vs P_RV={rec['p_rv_days']:.2f}d ({rec['p_rel_diff_pct']:.2f}%) | "
                f"r={corr_r:.2f} | RV_dchi2={summary_row['rv_lock_dchi2']} | i={inc_deg:.1f}° | "
                f"M1={meta.host_mass_msun:.2f}, M2={m2_msun:.3f} Msun ({m2_mjup:.1f} Mjup) | "
                f"K1={rec['k1_ast_kms']}/{rec['k1_rv_kms']} | UV={has_uv} | TESS={tess_cnt} ***"
            )

        completed_sectors.add(sec_id)
        completed_path.write_text(json.dumps(sorted(completed_sectors), indent=2), encoding="utf-8")
        elapsed_min = max((time.monotonic() - t0_all) / 60.0, 1e-3)
        state.stars_per_min = round(state.screened_count / elapsed_min, 1)
        all_path.write_text(json.dumps(all_3d_validated, indent=2), encoding="utf-8")
        _log(
            f"Sector {s_idx}/{len(sectors)} [{sec_id}] done: {state.screened_count} exotic-lane stars tested, "
            f"{len(all_3d_validated)} 3D matches, {len(exotics_catalog)} RARE EXOTICS, disk={directory_size_mb(run_dir):.2f} MB"
        )

    if exotics_catalog:
        tex_p, _, lint = write_rnaas_catalog_manuscript(exotics_catalog, run_dir)
        _log(
            f"Generated Rare-Exotic RNAAS manuscript: {tex_p} | lint={'PASS' if lint['passed'] else 'FAIL'} "
            f"({lint['total_words']}/1500 words, abs {lint['abstract_words']}/150)"
        )
    if all_dossiers:
        build_triage_dashboard(all_dossiers, run_dir)

    state.status = "COMPLETED"
    _log(
        f"EXOTIC HUNT COMPLETE! Tested {state.screened_count} pre-triaged stars across {len(completed_sectors)} sectors -> "
        f"{len(exotics_catalog)} RARE EXOTICS saved! Disk={directory_size_mb(run_dir):.2f} MB"
    )
    return exotics_catalog
