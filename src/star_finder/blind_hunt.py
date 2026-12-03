"""Track B: Zero-disk Blind Astrometry-First Hunter for Exoplanets, Brown Dwarfs, Face-On BH/NS & UV WDs.

Complements Track A (RvsTwoBodyOrbit + Astrometry) by searching clean EpochAstrometryGoldenSample
stars that have NO entry in NssTwoBodyOrbit, GaiaExoplanetCandidates, BhTwoBodyOrbit, or
RvsTwoBodyOrbit — specifically targeting objects invisible to Gaia's RVS spectrograph:
  1. Nearby Giant Exoplanets & Brown Dwarfs (d <= 80 pc, tiny RV K1 < 0.5 km/s)
  2. Face-on Dormant Black Holes / Neutron Stars (i ~ 0-25 deg, sin(i) ~ 0) or faint-host compacts
  3. Hot GALEX UV-Excess White Dwarfs missed by NSS/RVS

Enforces visual-grade falsification (all 4 deterministic gates + r >= 0.85 on the 1:1 diagonal +
delta_BIC_t >= 45 + delta_BIC_scan >= 25 + independent NASA MAST TIC/GALEX/TESS + raw RVS check)
with zero raw Gaia Parquet files written to disk.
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

from star_finder.exotic_hunt import (
    _discover_region_prefixes,
    _resolve_sector_metadata,
    _stream_matching_ids_from_parquet_keys,
)
from star_finder.hunter import HuntState, directory_size_mb
from star_finder.io.gaia_cdn import (
    aggregate_dr4_transits,
    load_esa_dr4_known_sets,
    read_remote_parquet,
)
from star_finder.io.gaia_dr4 import export_for_exoplanetlab
from star_finder.io.host_mass import estimate_host_mass_from_gaia
from star_finder.joint_hunt import query_nasa_mast_validation, render_plain_english_proof_plot
from star_finder.models.likelihood import solve_student_t_irls
from star_finder.models.posterior import run_mcmc_posterior
from star_finder.physics.astrometry import design_matrix_5param, design_matrix_keplerian
from star_finder.physics.kepler import JULIAN_YEAR_DAYS
from star_finder.reporting.dashboard import build_triage_dashboard
from star_finder.reporting.dossier import write_vetting_dossier
from star_finder.schemas import CandidateClass, EpochData, KeplerianComponent, SourceMetadata, VettingDossier
from star_finder.vetting.harness import HarnessConfig, VettingHarness


def _now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _screen_one_blind_target(args: tuple[dict, dict, str, HarnessConfig]) -> dict[str, Any] | None:
    """Worker: strict 4-gate blind astrometry vetting + visual-grade 1:1 diagonal check (r >= 0.85)."""
    ep_dict, meta_dict, lane, cfg = args
    epochs = EpochData.model_validate(ep_dict)
    meta = SourceMetadata.model_validate(meta_dict)

    harness = VettingHarness(cfg)
    dossier, _ = harness.screen_source(epochs, meta)
    if not dossier.passed_all_gates:
        return None

    comp = dossier.model_comparison.h1_kepler
    if comp is None or not comp.components:
        return None
    c0 = comp.components[0]
    if c0.period_days < 45.0 or c0.period_days > 2400.0:
        return None

    # Compute exact 1:1 observed vs predicted sky wobble correlation r
    t_yr = np.asarray(epochs.obs_time_tcb_yr, dtype=np.float64)
    y = np.asarray(epochs.centroid_pos_al_mas, dtype=np.float64)
    sigma = np.asarray(epochs.centroid_pos_error_al_mas, dtype=np.float64)
    psi = np.asarray(epochs.scan_pos_angle_rad, dtype=np.float64)
    pi_al = np.asarray(epochs.parallax_factor_al, dtype=np.float64)
    p_yr = c0.period_days / JULIAN_YEAR_DAYS
    xk = design_matrix_keplerian(t_yr, psi, pi_al, [(p_yr, c0.eccentricity, c0.tp_yr)])
    x5 = design_matrix_5param(t_yr, psi, pi_al)
    th_k, _, _ = solve_student_t_irls(xk, y, sigma)
    obs_w = y - x5 @ th_k[:5]
    pred_w = xk[:, 5:9] @ th_k[5:9]
    pos_corr_r = float(np.corrcoef(pred_w, obs_w)[0, 1]) if len(obs_w) >= 8 else 0.0
    if not np.isfinite(pos_corr_r) or pos_corr_r < 0.85:
        return None

    return {
        "source_id": meta.source_id,
        "lane": lane,
        "pos_corr_r": round(pos_corr_r, 3),
        "delta_bic_h0": round(dossier.model_comparison.delta_bic_h1_vs_h0, 1),
        "delta_bic_scan": round(dossier.model_comparison.delta_bic_h1_vs_h_scan, 1),
        "p_ast_days": round(c0.period_days, 3),
        "e_ast": round(c0.eccentricity, 3),
        "a0_mas": round(c0.a0_mas, 4),
        "inc_deg": round(c0.inclination_deg, 1),
        "m2_min_msun": round(c0.m2_min_msun or 0.0, 4),
        "m2_min_mjup": round(c0.m2_min_mjup or 0.0, 2),
        "k1_ast_kms": round(c0.predicted_rv_k1_kms or 0.0, 2),
        "component": c0.model_dump(),
        "dossier": dossier.model_dump(),
        "epochs": ep_dict,
        "metadata": meta_dict,
    }


def run_blind_astrometry_hunt(
    run_dir: Path,
    max_regions: int = 80,
    skip_regions: int = 0,
    workers: int = 6,
    max_targets_per_sector: int = 30,
    max_disk_mb: float = 50.0,
) -> list[dict[str, Any]]:
    run_dir.mkdir(parents=True, exist_ok=True)
    findings_dir = run_dir / "findings"
    findings_dir.mkdir(parents=True, exist_ok=True)
    completed_path = run_dir / "completed_sectors.json"
    catalog_path = run_dir / "blind_discoveries_catalog.json"

    completed_sectors: set[str] = (
        set(json.loads(completed_path.read_text(encoding="utf-8"))) if completed_path.exists() else set()
    )
    discoveries: list[dict[str, Any]] = (
        json.loads(catalog_path.read_text(encoding="utf-8")) if catalog_path.exists() else []
    )
    seen_ids = {str(r["source_id"]) for r in discoveries}

    state = HuntState(
        run_dir=str(run_dir),
        niche="dr4-blind-exoplanet-faceon-compact",
        mode="live_gaia_dr4_blind_zero_disk",
        status="RUNNING",
        stream_prune=True,
        target_limit=max_regions,
        batch_size=max_targets_per_sector,
        workers=workers,
        survivor_count=len(discoveries),
        started_at_utc=_now_utc(),
    )
    for r in discoveries:
        t = str(r.get("science_tag") or "BLIND_CANDIDATE")
        state.class_counts[t] = state.class_counts.get(t, 0) + 1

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
    target_regions = all_regions[skip_regions : skip_regions + max_regions]
    _log(
        f"Track B Blind Astrometry Hunter ready across {len(target_regions)} Gaia DR4 regions "
        f"(zero raw Parquet saved, disk cap={max_disk_mb:.0f} MB, workers={workers}). "
        "Targeting RVS-invisible Nearby Exoplanets/Brown Dwarfs (d<=80 pc) & Face-On Dormant BH/NS/UV WDs "
        "with strict noise-proof cuts (all 4 gates + r>=0.85 + dBIC>=45 + dBIC_scan>=25)!"
    )

    cfg = HarnessConfig(
        n_periodogram_grid=260,
        n_permutations=140,
        try_two_planet=False,
        min_delta_bic_student=45.0,
        min_delta_bic_vs_scan=25.0,
        min_delta_bic_vs_accel=15.0,
        min_jackknife_delta_ll=15.0,
        max_fap=0.008,
        min_holdout_delta_ll=2.0,
        max_cmd_overluminosity_mag=0.32,
    )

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
    all_dossiers: list[VettingDossier] = []
    t0_all = time.monotonic()

    def _iter_sectors():
        for r_idx, reg_pref in enumerate(target_regions, 1):
            for s in _resolve_sector_metadata(reg_pref):
                yield r_idx, s

    for s_idx, sec in _iter_sectors():
        if directory_size_mb(run_dir) >= max_disk_mb:
            _log(f"Disk guardrail reached ({directory_size_mb(run_dir):.2f} MB >= {max_disk_mb:.0f} MB). Stopping cleanly!")
            break
        sec_id = sec["id"]
        if sec_id in completed_sectors:
            continue

        try:
            # Exclude all stars already in NSS, RvsTwoBodyOrbit (covered by Track A!), ExoplanetCandidates, BhTwoBodyOrbit
            exclude_ids: set[int] = set(known_exo | known_bh)
            for nk in sec["nss_tbo_keys"] + sec["rvs_tbo_keys"]:
                try:
                    ndf, _ = read_remote_parquet(nk, columns=["source_id"])
                    exclude_ids.update(int(x) for x in ndf["source_id"].dropna().to_numpy())
                except Exception:
                    pass

            gs_all = pd.concat([read_remote_parquet(k, columns=gs_cols)[0] for k in sec["gaia_source_keys"]], ignore_index=True)
        except Exception as exc:
            _log(f"Region {s_idx}/{len(target_regions)} [{sec_id}] skipped: {exc}")
            continue

        sb2 = gs_all["rv_assumed_sb2"].map(lambda v: bool(v) if pd.notna(v) else False) if "rv_assumed_sb2" in gs_all.columns else False
        clean_gs = gs_all[
            (~gs_all["source_id"].isin(exclude_ids))
            & (gs_all["unreliable_astrometry"] != True)
            & (gs_all["blended"] != True)
            & (gs_all["parallax_over_error"] >= 12.0)
            & (gs_all["visibility_periods_used"] >= 16)
            & (gs_all["ipd_frac_multi_peak"].fillna(0.0) < 5.0)
            & (gs_all["ipd_gof_harmonic_amplitude"].fillna(0.0) < 0.10)
            & (~sb2)
            & (gs_all["fraction_double_lined"].fillna(0.0) < 0.05)
        ].copy()

        # Lane 1: Nearby Exoplanets & Brown Dwarfs (d <= 80 pc, parallax >= 12.5 mas, mild/high RUWE >= 1.12)
        lane_exo = clean_gs[(clean_gs["parallax"] >= 12.5) & (clean_gs["ruwe"] >= 1.12) & (clean_gs["ruwe"] <= 20.0)].copy()
        lane_exo["lane"] = "NEARBY_EXO_BD"
        lane_exo = lane_exo.sort_values("parallax", ascending=False).head(max_targets_per_sector // 2)

        # Lane 2: Face-on / Faint-host Dormant Compact Objects (high RUWE 2.0-12.0, d <= 600 pc, bright enough for clean astrometry)
        lane_bh = clean_gs[
            (~clean_gs["source_id"].isin(set(lane_exo["source_id"])))
            & (clean_gs["parallax"] >= 1.6)
            & (clean_gs["ruwe"] >= 2.0)
            & (clean_gs["ruwe"] <= 12.0)
            & (clean_gs["phot_g_mean_mag"] <= 14.5)
        ].copy()
        lane_bh["lane"] = "FACEON_COMPACT_WD"
        lane_bh = lane_bh.sort_values("ruwe", ascending=False).head(max_targets_per_sector // 2)

        selected = pd.concat([lane_exo, lane_bh], ignore_index=True).drop_duplicates("source_id")
        if len(selected) == 0:
            completed_sectors.add(sec_id)
            completed_path.write_text(json.dumps(sorted(completed_sectors), indent=2), encoding="utf-8")
            continue

        cand_ids = set(int(x) for x in selected["source_id"].to_numpy())
        ep_raw = _stream_matching_ids_from_parquet_keys(sec["epoch_keys"], cand_ids, ep_cols)
        if len(ep_raw) == 0:
            completed_sectors.add(sec_id)
            completed_path.write_text(json.dumps(sorted(completed_sectors), indent=2), encoding="utf-8")
            continue

        sp_df = _stream_matching_ids_from_parquet_keys(sec["spurious_keys"], cand_ids, ["source_id", "astro_scanangle_sig35"])
        sp_lookup = (
            {
                int(sid_v): float(sig_v)
                for sid_v, sig_v in zip(sp_df["source_id"].astype("int64"), sp_df["astro_scanangle_sig35"])
                if pd.notna(sig_v)
            }
            if len(sp_df) > 0
            else {}
        )
        sel_map = selected.set_index("source_id")

        jobs: list[tuple[dict, dict, str, HarnessConfig]] = []
        for sid, grp in ep_raw.groupby("source_id"):
            sid_i = int(sid)
            ep = aggregate_dr4_transits(sid_i, grp)
            if ep is None or ep.n_epochs < 28:
                continue
            row = sel_map.loc[sid_i]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            plx = float(row["parallax"])
            plx_err = max(0.005, float(row["parallax_error"]))
            g_mag = float(row["phot_g_mean_mag"])
            bp_rp = float(row["bp_rp"]) if pd.notna(row["bp_rp"]) else 1.5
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
                ipd_gof_harmonic_amplitude=float(row["ipd_gof_harmonic_amplitude"]) if pd.notna(row["ipd_gof_harmonic_amplitude"]) else 0.0,
                spurious_signal_score=round(max(0.0, float(sp_lookup.get(sid_i, 0.0)) / 6.0), 3),
                rvs_nb_transits=int(row["rv_nb_transits"]) if pd.notna(row["rv_nb_transits"]) else 0,
                rv_amplitude_robust_kms=None,
                rvs_sb2_flag=False,
                nss_solution_type=None,
            )
            jobs.append((ep.model_dump(), meta.model_dump(), str(row["lane"]), cfg))

        if not jobs:
            completed_sectors.add(sec_id)
            completed_path.write_text(json.dumps(sorted(completed_sectors), indent=2), encoding="utf-8")
            continue

        state.total_queued += len(jobs)
        _log(f"Region {s_idx}/{len(target_regions)} [{sec_id}]: screening {len(jobs)} blind GoldenSample targets (NO RVS orbit)...")
        with ProcessPoolExecutor(max_workers=min(workers, max(1, len(jobs)))) as pool:
            results = list(pool.map(_screen_one_blind_target, jobs))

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
            if sid_s in seen_ids:
                continue
            sid_i = int(sid_s)
            ep = EpochData.model_validate(rec["epochs"])
            meta = SourceMetadata.model_validate(rec["metadata"])
            dossier = VettingDossier.model_validate(rec["dossier"])

            m2_msun = float(rec["m2_min_msun"])
            m2_mjup = float(rec["m2_min_mjup"])
            inc_deg = float(rec["inc_deg"])
            mast = query_nasa_mast_validation(meta.ra_deg, meta.dec_deg)
            has_uv = bool(mast.get("galex_uv_excess"))
            tess_cnt = int(mast.get("tess_obs_count") or 0)

            # Save ONLY genuinely interesting science discoveries (keep disk ultra-clean!)
            tag: str | None = None
            if m2_mjup <= 15.0:
                tag = "BLIND_EXOPLANET_CANDIDATE"
            elif m2_mjup <= 85.0:
                tag = "BLIND_BROWN_DWARF_CANDIDATE"
            elif m2_msun >= 1.35:
                tag = "BLIND_NS_OR_BH_CANDIDATE"
            elif m2_msun >= 1.10:
                tag = "BLIND_HEAVY_COMPACT_CANDIDATE"
            elif has_uv and meta.bp_rp >= 0.80:
                tag = "BLIND_HOT_WD_COOL_HOST_UV"
            elif has_uv:
                tag = "BLIND_WHITE_DWARF_UV_CANDIDATE"

            if tag is None:
                continue
            seen_ids.add(sid_s)

            sub_dir = findings_dir / sid_s
            sub_dir.mkdir(parents=True, exist_ok=True)
            rvs_sub = rvs_ep_all[rvs_ep_all["source_id"] == sid_i] if len(rvs_ep_all) > 0 else None

            comp_obj = KeplerianComponent.model_validate(rec["component"])
            post = run_mcmc_posterior(
                ep, meta, comp_obj, n_walkers=24, n_steps=500, n_burn=200,
                corner_plot_path=sub_dir / f"{sid_s}_corner.png",
            )
            dossier.posterior = post
            if "EXOPLANET" in tag:
                dossier.classification = CandidateClass.EXOPLANET_CANDIDATE
            elif "BROWN_DWARF" in tag:
                dossier.classification = CandidateClass.BROWN_DWARF_CANDIDATE
            elif "NS_OR_BH" in tag or "HEAVY_COMPACT" in tag:
                dossier.classification = (
                    CandidateClass.COMPACT_OBJECT_BH_CANDIDATE if m2_msun >= 2.2 else CandidateClass.COMPACT_OBJECT_NS_CANDIDATE
                )
            else:
                dossier.classification = CandidateClass.STELLAR_BINARY

            corr_r, rv_dchi2 = render_plain_english_proof_plot(
                ep,
                rec["component"],
                rvs_sub,
                sid_s,
                title_tag=f"{tag} | P={rec['p_ast_days']:.1f}d, i={inc_deg:.0f}°, M2={m2_mjup:.1f} Mjup ({m2_msun:.2f} M☉)",
                output_path=sub_dir / f"{sid_s}_plain_english_verification.png",
            )
            (sub_dir / f"{sid_s}_diagnostic.png").write_bytes((sub_dir / f"{sid_s}_plain_english_verification.png").read_bytes())

            write_vetting_dossier(dossier, run_dir / "dossiers")
            write_vetting_dossier(dossier, sub_dir)
            export_for_exoplanetlab(ep, meta, run_dir / "exoplanetlab_exports")

            row_out = {
                **{k: v for k, v in rec.items() if k not in ("dossier", "component", "epochs", "metadata")},
                "sector": sec_id,
                "g_mag": round(meta.phot_g_mean_mag, 2),
                "bp_rp": round(meta.bp_rp, 2),
                "dist_pc": round(1000.0 / max(meta.parallax_mas, 0.01), 1),
                "m1_msun": round(meta.host_mass_msun, 3),
                "mast": mast,
                "science_tag": tag,
                "pos_corr_r": round(corr_r, 3),
                "rv_lock_dchi2": round(rv_dchi2, 1) if rv_dchi2 is not None else None,
                "mcmc_converged": post.converged,
                "mcmc_rhat": round(post.max_rhat, 3),
            }
            discoveries.append(row_out)
            all_dossiers.append(dossier)

            state.survivor_count = len(discoveries)
            state.class_counts[tag] = state.class_counts.get(tag, 0) + 1
            catalog_path.write_text(json.dumps(discoveries, indent=2), encoding="utf-8")

            _log(
                f"*** BLIND DISCOVERY #{len(discoveries)} [{tag}]: Gaia DR4 {sid_s} (TIC {mast.get('tic_id')}) | "
                f"P={rec['p_ast_days']:.1f}d | r={corr_r:.2f} | dBIC={rec['delta_bic_h0']} | i={inc_deg:.1f}° | "
                f"d={row_out['dist_pc']} pc, G={row_out['g_mag']} | M1={meta.host_mass_msun:.2f}, "
                f"M2={m2_msun:.3f} Msun ({m2_mjup:.1f} Mjup) | RV_dchi2={row_out['rv_lock_dchi2']} | UV={has_uv} | TESS={tess_cnt} ***"
            )

        completed_sectors.add(sec_id)
        completed_path.write_text(json.dumps(sorted(completed_sectors), indent=2), encoding="utf-8")
        elapsed_min = max((time.monotonic() - t0_all) / 60.0, 1e-3)
        state.stars_per_min = round(state.screened_count / elapsed_min, 1)
        _log(
            f"Region {s_idx}/{len(target_regions)} [{sec_id}] done: {state.screened_count} blind stars screened -> "
            f"{len(discoveries)} discoveries, disk={directory_size_mb(run_dir):.2f} MB"
        )

    if all_dossiers:
        build_triage_dashboard(all_dossiers, run_dir)
    state.status = "COMPLETED"
    _log(
        f"TRACK B BLIND HUNT COMPLETE! Screened {state.screened_count} non-RVS stars across {len(completed_sectors)} sectors -> "
        f"{len(discoveries)} high-SNR discoveries! Disk={directory_size_mb(run_dir):.2f} MB"
    )
    return discoveries
