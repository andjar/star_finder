"""Launch the zero-disk Joint Astrometry + RVS + NASA MAST/GALEX Multi-Sector Gaia DR4 Hunt."""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from star_finder.hunter import HuntState, directory_size_mb
from star_finder.io.gaia_cdn import (
    CDN_BASE,
    HttpRangeFile,
    aggregate_dr4_transits,
    load_esa_dr4_known_sets,
    read_remote_parquet,
)
from star_finder.io.gaia_dr4 import export_for_exoplanetlab
from star_finder.io.host_mass import estimate_host_mass_from_gaia
from star_finder.joint_hunt import (
    _screen_one_joint_target,
    discover_joint_sectors,
    query_nasa_mast_validation,
    render_plain_english_proof_plot,
    write_rnaas_catalog_manuscript,
)
from star_finder.models.posterior import run_mcmc_posterior
from star_finder.reporting.dashboard import build_triage_dashboard
from star_finder.reporting.dossier import write_vetting_dossier
from star_finder.schemas import EpochData, KeplerianComponent, SourceMetadata, VettingDossier
from star_finder.vetting.harness import HarnessConfig


def _now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_joint_3d_hunt(
    run_dir: Path,
    n_sectors: int = 8,
    max_epoch_files: int = 5,
    workers: int = 12,
    min_period_days: float = 35.0,
    max_period_days: float = 2000.0,
) -> list[dict]:
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "hunt_state.json"
    state = HuntState(
        run_dir=str(run_dir),
        niche="dr4-joint-3d-astrometry-rvs-mast",
        mode="live_gaia_dr4_joint_zero_disk",
        status="RUNNING",
        stream_prune=True,
        workers=workers,
        started_at_utc=_now_utc(),
    )

    def _save(msg: str | None = None) -> None:
        if msg:
            ts = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
            state.recent_logs.append(f"[{ts}] {msg}")
            state.recent_logs = state.recent_logs[-50:]
            print(f"[{ts}] {msg}", flush=True)
        state.updated_at_utc = _now_utc()
        state.disk_usage_mb = directory_size_mb(run_dir)
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state.model_dump(), indent=2), encoding="utf-8")
        tmp.replace(state_path)

    esa_exo_ids, esa_bh_ids = load_esa_dr4_known_sets()
    sectors = discover_joint_sectors(max_sectors=n_sectors)
    _save(
        f"Discovered {len(sectors)} aligned Gaia DR4 sectors with RvsTwoBodyOrbit + EpochAstrometryGoldenSample. "
        "Targeting RvsTwoBodyOrbit MINUS NssTwoBodyOrbit (zero raw Parquet saved to disk)!"
    )

    cfg = HarnessConfig(try_two_planet=False)
    validated_records: list[dict] = []
    all_dossiers: list[VettingDossier] = []
    start_mono = time.monotonic()

    for s_idx, sector in enumerate(sectors, start=1):
        _save(f"Sector {s_idx}/{len(sectors)} [{sector['id']}]: loading RvsTwoBodyOrbit & NssTwoBodyOrbit...")
        # 1. Load RvsTwoBodyOrbit (~0.2 MB) and subtract NssTwoBodyOrbit (~2 MB)!
        rvs_tbo_df = pd.concat(
            [
                read_remote_parquet(
                    k,
                    columns=[
                        "source_id", "period", "period_error", "eccentricity",
                        "semi_amplitude_primary", "semi_amplitude_primary_error",
                    ],
                )[0]
                for k in sector["rvs_tbo_keys"]
            ],
            ignore_index=True,
        )
        nss_tbo_ids: set[int] = set()
        for k in sector["nss_tbo_keys"]:
            try:
                nss_tbo_ids.update(read_remote_parquet(k, columns=["source_id"])[0]["source_id"].astype("int64"))
            except Exception:
                pass

        exclude = nss_tbo_ids | esa_exo_ids | esa_bh_ids
        rvs_cand = rvs_tbo_df[
            (~rvs_tbo_df["source_id"].isin(exclude))
            & rvs_tbo_df["period"].notna()
            & (rvs_tbo_df["period"] >= min_period_days)
            & (rvs_tbo_df["period"] <= max_period_days)
            & rvs_tbo_df["semi_amplitude_primary"].notna()
        ].drop_duplicates("source_id")
        if len(rvs_cand) == 0:
            _save(f"Sector {sector['id']}: 0 non-NSS RvsTwoBodyOrbit candidates.")
            continue

        rvs_map = rvs_cand.set_index("source_id").to_dict(orient="index")
        rvs_sids = set(rvs_map.keys())

        # 2. Load GaiaSource metadata for ONLY these candidate IDs
        gs_cols = [
            "source_id", "ra", "dec", "parallax", "parallax_error", "parallax_over_error",
            "phot_g_mean_mag", "bp_rp", "ruwe", "visibility_periods_used",
            "ipd_frac_multi_peak", "ipd_gof_harmonic_amplitude", "unreliable_astrometry",
            "blended", "rv_nb_transits", "rv_assumed_sb2", "fraction_double_lined", "vbroad", "teff", "logg",
        ]
        gs_all = pd.concat([read_remote_parquet(k, columns=gs_cols)[0] for k in sector["gaia_source_keys"]], ignore_index=True)
        gs = gs_all[gs_all["source_id"].isin(rvs_sids)].copy()
        sb2 = gs["rv_assumed_sb2"].map(lambda v: bool(v) if pd.notna(v) else False)
        gs = gs[
            (gs["unreliable_astrometry"] != True)
            & (gs["blended"] != True)
            & (gs["parallax"] >= 0.8)
            & (gs["parallax_over_error"] >= 10.0)
            & (gs["visibility_periods_used"] >= 14)
            & (gs["ipd_frac_multi_peak"].fillna(0.0) < 8.0)
            & (gs["ipd_gof_harmonic_amplitude"].fillna(0.0) < 0.12)
            & (~sb2)
            & (gs["fraction_double_lined"].fillna(0.0) < 0.05)
        ]
        if len(gs) == 0:
            continue

        gs_map = gs.set_index("source_id")
        cand_sids = set(gs_map.index.astype("int64"))

        sp_map: dict[int, float] = {}
        for k in sector["spurious_keys"]:
            try:
                sp_df, _ = read_remote_parquet(k, columns=["source_id", "astro_scanangle_sig35"])
                sub = sp_df[sp_df["source_id"].isin(cand_sids)]
                sp_map.update(dict(zip(sub["source_id"].astype("int64"), sub["astro_scanangle_sig35"].fillna(0.0))))
            except Exception:
                pass

        # 3. Stream matching EpochAstrometryGoldenSample transits via Parquet row-group statistics
        ep_cols = [
            "source_id", "obs_time_tcb", "obs_time_bary_corr", "scan_pos_angle",
            "parallax_factor_al", "centroid_pos_al", "centroid_pos_error_al",
            "used_by_agis_al", "multipeak", "blended",
        ]
        jobs: list[tuple[dict, dict, dict, HarnessConfig]] = []
        seen: set[int] = set()
        for ep_key in sector["epoch_keys"][:max_epoch_files]:
            hf = HttpRangeFile(CDN_BASE + ep_key)
            pf = pq.ParquetFile(hf)
            sid_idx = pf.schema.names.index("source_id")
            rgs = [
                rg for rg in range(pf.num_row_groups)
                if pf.metadata.row_group(rg).column(sid_idx).statistics is None
                or any(int(pf.metadata.row_group(rg).column(sid_idx).statistics.min) <= s <= int(pf.metadata.row_group(rg).column(sid_idx).statistics.max) for s in cand_sids)
            ]
            if not rgs:
                continue
            id_tbl = pf.read_row_groups(rgs, columns=["source_id"], use_threads=False)
            hits = (set(id_tbl.column("source_id").to_pylist()) & cand_sids) - seen
            if not hits:
                continue
            ep_df = pf.read_row_groups(rgs, columns=ep_cols, use_threads=False).to_pandas()
            grouped = ep_df[ep_df["source_id"].isin(hits)].groupby("source_id")
            for sid in sorted(hits):
                if sid not in grouped.groups:
                    continue
                ep = aggregate_dr4_transits(int(sid), grouped.get_group(sid))
                if ep is None:
                    continue
                row = gs_map.loc[sid]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                plx = float(row["parallax"])
                plx_err = max(0.005, float(row["parallax_error"]))
                g_mag = float(row["phot_g_mean_mag"])
                bp_rp = float(row["bp_rp"]) if pd.notna(row["bp_rp"]) else 1.3
                hm = estimate_host_mass_from_gaia(g_mag, plx, bp_rp, plx_err)
                meta = SourceMetadata(
                    source_id=str(sid),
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
                    spurious_signal_score=round(max(0.0, float(sp_map.get(int(sid), 0.0)) / 6.0), 3),
                    rvs_nb_transits=int(row["rv_nb_transits"]) if pd.notna(row["rv_nb_transits"]) else 0,
                    rv_amplitude_robust_kms=round(2.0 * float(rvs_map[int(sid)]["semi_amplitude_primary"]), 2),
                    rvs_sb2_flag=False,
                    nss_solution_type="RvsTwoBodyOrbit_ONLY",
                )
                jobs.append((ep.model_dump(), meta.model_dump(), rvs_map[int(sid)], cfg))
                seen.add(int(sid))

        state.total_queued += len(jobs)
        _save(f"Sector {sector['id']}: {len(jobs)} non-NSS RvsTwoBodyOrbit stars found in GoldenSample -> testing for 3D astrometric orbits...")
        if not jobs:
            continue

        with ProcessPoolExecutor(max_workers=min(workers, max(1, len(jobs)))) as pool:
            results = list(pool.map(_screen_one_joint_target, jobs))

        sector_hits = [r for r in results if r is not None]
        state.screened_count += len(jobs)
        state.rejected_count += len(jobs) - len(sector_hits)

        if not sector_hits:
            elapsed = max(time.monotonic() - start_mono, 0.1)
            state.stars_per_min = round(60.0 * state.screened_count / elapsed, 1)
            _save(f"Sector {sector['id']}: 0 dual-validated 3D orbits (screened {state.screened_count} total).")
            continue

        # 4. Pull raw RvsEpochParametersSingle for THIS sector's validated hits + run NASA MAST/GALEX validation!
        hit_sid_set = {int(h["source_id"]) for h in sector_hits}
        rvs_frames = []
        for rk in sector["rvs_epoch_keys"]:
            hf = HttpRangeFile(CDN_BASE + rk)
            pf = pq.ParquetFile(hf)
            sid_idx = pf.schema.names.index("source_id")
            rgs = [
                rg for rg in range(pf.num_row_groups)
                if pf.metadata.row_group(rg).column(sid_idx).statistics is None
                or any(int(pf.metadata.row_group(rg).column(sid_idx).statistics.min) <= s <= int(pf.metadata.row_group(rg).column(sid_idx).statistics.max) for s in hit_sid_set)
            ]
            if not rgs:
                continue
            id_tbl = pf.read_row_groups(rgs, columns=["source_id"], use_threads=False)
            if not (set(id_tbl.column("source_id").to_pylist()) & hit_sid_set):
                continue
            df = pf.read_row_groups(
                rgs,
                columns=["source_id", "obs_time_rv", "radial_velocity", "radial_velocity_error", "rv_validity_flag", "outlier_status", "rv_outlier_probability"],
                use_threads=False,
            ).to_pandas()
            rvs_frames.append(df[df["source_id"].isin(hit_sid_set)])
        rvs_ep_all = pd.concat(rvs_frames, ignore_index=True) if rvs_frames else pd.DataFrame()

        for rec in sector_hits:
            sid = rec["source_id"]
            ep = EpochData.model_validate(rec["epochs"])
            meta = SourceMetadata.model_validate(rec["metadata"])
            dossier = VettingDossier.model_validate(rec["dossier"])

            # Independent NASA MAST (TIC, GALEX UV, TESS) cross-check!
            mast = query_nasa_mast_validation(meta.ra_deg, meta.dec_deg)
            rec["mast"] = mast

            # Physical science classification!
            m2 = rec["m2_min_msun"]
            m2_jup = rec["m2_min_mjup"]
            if m2_jup < 80.0 and rec["is_dark_consistent"]:
                tag = "SUBSTEALLAR_BD_OR_PLANET" if m2_jup >= 13.0 else "EXOPLANET_3D"
            elif mast.get("galex_uv_excess") and 0.15 <= m2 <= 1.45:
                tag = "WHITE_DWARF_UV_CANDIDATE"
            elif m2 >= 1.1 and rec["is_dark_consistent"]:
                tag = "DARK_COMPACT_NS_BH_CANDIDATE"
            elif rec["is_dark_consistent"]:
                tag = "DARK_OR_FAINT_COMPANION_3D"
            else:
                tag = "LUMINOUS_BINARY_3D"
            rec["science_tag"] = tag

            # Run quick converged MCMC on the validated 3D orbit!
            fdir = run_dir / "findings" / sid
            fdir.mkdir(parents=True, exist_ok=True)
            comp_obj = KeplerianComponent.model_validate(rec["component"])
            post = run_mcmc_posterior(
                ep, meta, comp_obj, n_walkers=24, n_steps=500, n_burn=200,
                corner_plot_path=fdir / f"{sid}_corner.png",
            )
            dossier.posterior = post
            rec["mcmc_converged"] = post.converged
            rec["mcmc_rhat"] = post.max_rhat

            # Render Plain-English 3-Panel Proof Plot (visible directly in Mission Control!)
            rvs_sub = rvs_ep_all[rvs_ep_all["source_id"] == int(sid)] if len(rvs_ep_all) > 0 else None
            corr_r, rv_dchi2 = render_plain_english_proof_plot(
                ep, rec["component"], rvs_sub, sid,
                title_tag=f"{tag} | P={rec['p_ast_days']:.2f}d (RVS {rec['p_rv_days']:.2f}d), i={rec['inc_deg']:.0f}°, M2={m2:.2f} M☉",
                output_path=fdir / f"{sid}_plain_english_verification.png",
            )
            rec["rv_lock_dchi2"] = None if rv_dchi2 is None else round(rv_dchi2, 1)

            # Persist dossier + diagnostic plot + ExoPlanetLab export
            write_vetting_dossier(dossier, run_dir / "dossiers")
            write_vetting_dossier(dossier, fdir)
            export_for_exoplanetlab(ep, meta, run_dir / "exoplanetlab_exports")
            # Copy plain-English plot as the primary diagnostic plot for the Mission Control Dashboard!
            (fdir / f"{sid}_diagnostic.png").write_bytes((fdir / f"{sid}_plain_english_verification.png").read_bytes())

            validated_records.append(rec)
            all_dossiers.append(dossier)
            state.survivor_count += 1
            state.class_counts[tag] = state.class_counts.get(tag, 0) + 1
            _save(
                f"*** VALIDATED 3D ORBIT #{state.survivor_count}: Gaia DR4 {sid} (TIC {mast.get('tic_id')}) | {tag} | "
                f"P_ast={rec['p_ast_days']:.2f}d vs P_RV={rec['p_rv_days']:.2f}d (diff {rec['p_rel_diff_pct']:.2f}%) | "
                f"r={corr_r:.2f} | RV_lock_dchi2={rec['rv_lock_dchi2']} | i={rec['inc_deg']:.1f}deg, M2={m2:.3f} Msun | "
                f"K1_ast/RV={rec['k1_ast_kms']}/{rec['k1_rv_kms']} | GALEX_UV={mast.get('galex_uv_excess')} | TESS={mast.get('tess_obs_count')} ***"
            )

        elapsed = max(time.monotonic() - start_mono, 0.1)
        state.stars_per_min = round(60.0 * state.screened_count / elapsed, 1)
        _save(f"Sector {s_idx}/{len(sectors)} done: {state.screened_count} tested, {state.survivor_count} dual-validated 3D orbits, disk={state.disk_usage_mb:.2f} MB")

    # Save catalog JSON/CSV + build RNAAS mini-catalog manuscript!
    summary_rows = [
        {k: v for k, v in r.items() if k not in ("dossier", "epochs", "metadata", "component")}
        for r in validated_records
    ]
    (run_dir / "validated_3d_catalog.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(run_dir / "validated_3d_catalog.csv", index=False)
        tex_p, _, lint = write_rnaas_catalog_manuscript(validated_records, run_dir)
        _save(
            f"Generated RNAAS mini-catalog manuscript: {tex_p} | lint={'PASS' if lint['passed'] else 'FAIL'} "
            f"({lint['total_words']}/1500 words, abs {lint['abstract_words']}/150, {lint['n_tables']} table)"
        )
    if all_dossiers:
        build_triage_dashboard(all_dossiers, run_dir)

    state.status = "COMPLETED"
    state.eta_seconds = 0.0
    _save(
        f"JOINT 3D HUNT COMPLETE! Tested {state.screened_count} non-NSS RvsTwoBodyOrbit stars -> "
        f"{state.survivor_count} dual-validated 3D orbits with plain-English proof plots & NASA MAST checks! Disk={state.disk_usage_mb:.2f} MB"
    )
    return validated_records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="runs/dr4_joint_3d_hunt")
    p.add_argument("--sectors", type=int, default=6)
    p.add_argument("--max-epoch-files", type=int, default=5)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    run_joint_3d_hunt(
        run_dir=Path(args.run_dir),
        n_sectors=args.sectors,
        max_epoch_files=args.max_epoch_files,
        workers=args.workers,
    )
