"""Refit all 23 dual astrometry+RVS targets using the calibrated v3 joint MCMC:

  - Strict physical photocenter dilution bound f_phot = a0 / a1 in (0, 1]
  - Unconstrained astrometry-vs-RV profile likelihood-ratio tension diagnostic
  - Laplace-marginalized Student-t astrometry & RVS with explicit astrometric excess noise
  - Explicit parallax sampling inside the likelihood under GaiaSource Gaussian prior
  - Wide eccentricity (e < 0.96) and period bounds with automatic deeper pass if Rhat > 1.06
  - Posterior-probability classification (P(M2 > 1.38 Msun), P(M2 < 80 Mjup), P(f_phot >= 0.70))
  - Attaches exact ground-truth Gaia DR4 NSS & RvsTwoBodyOrbit membership from
    runs/audit_v3/dr4_exhaustive_audit.json (zero hardcoded absence claims!).

Outputs:
  - runs/zenodo_upload_ready_v3/catalog_v3_calibrated.json
  - runs/zenodo_upload_ready_v3/catalog_v3_calibrated.csv
  - runs/zenodo_upload_ready_v3/figures/{sid}_joint_fit.png & _joint_corner.png
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from star_finder.io.gaia_dr4 import GAIA_DR4_REF_TCB_DAYS
from star_finder.models.joint_mcmc import run_simultaneous_joint_mcmc
from star_finder.physics.kepler import JULIAN_YEAR_DAYS
from star_finder.schemas import EpochData, SourceMetadata


def _load_epoch_from_csv(csv_path: Path, sid: str) -> EpochData:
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


def _find_dossier(sid: str) -> dict[str, Any]:
    for rdir in (
        Path("runs/dr4_exotic_hunt_wave3_overnight"),
        Path("runs/dr4_exotic_hunt_wave2_120s"),
        Path("runs/dr4_exotic_hunt_40s"),
        Path("runs/dr4_joint_3d_hunt"),
        Path("runs/dr4_blind_exo_compact_wave2_overnight"),
        Path("runs/dr4_blind_exo_compact_80s"),
    ):
        p = rdir / "findings" / sid / f"{sid}_dossier.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Could not locate original dossier for {sid}")


def _worker_refit_one(payload: dict[str, Any]) -> dict[str, Any]:
    sid = payload["source_id"]
    ep = EpochData(**payload["epochs"])
    meta = SourceMetadata(**payload["metadata"])
    rvs_df = pd.read_csv(payload["rvs_csv_path"])
    fig_path = Path(payload["figure_path"])
    cor_path = Path(payload["corner_path"])

    # Pass 1: 44 walkers x 3000 steps (1200 burn-in)
    res = run_simultaneous_joint_mcmc(
        epochs=ep,
        metadata=meta,
        init_comp=payload["init_comp"],
        rvs_df=rvs_df,
        k1_rv_init=float(payload["k1_rv_init"]),
        host_mass_override=payload.get("host_mass_override"),
        n_walkers=44,
        n_steps=3000,
        n_burn=1200,
        seed=int(payload["seed"]),
        figure_path=fig_path,
        corner_path=cor_path,
    )

    # Automatic deeper Pass 2 (5000 steps, 2200 burn-in) if chain has not yet reached Rhat <= 1.06!
    if not res["converged"]:
        refined_init = {
            "period_days": res["period_days"]["median"],
            "eccentricity": min(0.92, max(0.02, res["eccentricity"]["median"])),
            "tp_yr": payload["init_comp"]["tp_yr"],
            "a0_mas": max(0.02, res["a0_mas"]["median"]),
            "inclination_deg": res["inclination_deg"]["median"],
            "omega_deg": res["omega_deg"]["median"],
            "big_omega_deg": res["big_omega_deg"]["median"],
        }
        res2 = run_simultaneous_joint_mcmc(
            epochs=ep,
            metadata=meta,
            init_comp=refined_init,
            rvs_df=rvs_df,
            k1_rv_init=float(res["k1_rv_kms"]["median"]),
            host_mass_override=payload.get("host_mass_override"),
            n_walkers=48,
            n_steps=5000,
            n_burn=2200,
            seed=int(payload["seed"]) + 777,
            figure_path=fig_path,
            corner_path=cor_path,
        )
        # Keep whichever pass achieved better convergence (lower max_rhat)
        if res2["max_rhat"] < res["max_rhat"]:
            res = res2
        else:
            # Re-render figures for pass 1 if pass 1 was better
            res = run_simultaneous_joint_mcmc(
                epochs=ep,
                metadata=meta,
                init_comp=payload["init_comp"],
                rvs_df=rvs_df,
                k1_rv_init=float(payload["k1_rv_init"]),
                host_mass_override=payload.get("host_mass_override"),
                n_walkers=44,
                n_steps=3000,
                n_burn=1200,
                seed=int(payload["seed"]),
                figure_path=fig_path,
                corner_path=cor_path,
            )

    return {"source_id": sid, "joint": res}


def main() -> None:
    t0 = time.time()
    v2_root = Path("runs/zenodo_upload_ready_v2")
    v3_root = Path("runs/zenodo_upload_ready_v3")
    fig_dir = v3_root / "figures"
    ep_dir = v3_root / "epochs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ep_dir.mkdir(parents=True, exist_ok=True)

    v2_cat = json.loads((v2_root / "catalog_flagship_23_joint_orbits_v2.json").read_text(encoding="utf-8"))
    audit = json.loads(Path("runs/audit_v3/dr4_exhaustive_audit.json").read_text(encoding="utf-8"))
    audit_targets = audit["targets"]

    payloads: list[dict[str, Any]] = []
    meta_by_sid: dict[str, dict[str, Any]] = {}

    for idx, row in enumerate(v2_cat):
        sid = str(row["source_id"])
        meta_by_sid[sid] = row
        ast_src = v2_root / "epochs" / f"{sid}_epoch_astrometry.csv"
        rvs_src = v2_root / "epochs" / f"{sid}_epoch_rvs.csv"
        shutil.copy2(ast_src, ep_dir / ast_src.name)
        shutil.copy2(rvs_src, ep_dir / rvs_src.name)

        ep = _load_epoch_from_csv(ast_src, sid)
        dos = _find_dossier(sid)
        meta = SourceMetadata(**dos["metadata"])
        c0 = dos["model_comparison"]["h1_kepler"]["components"][0]
        old_j = row.get("joint_mcmc", {})

        # Use original blind/RVS seed (or prior median for tp_yr)
        init_comp = {
            "period_days": float(old_j.get("period_days", {}).get("median", c0["period_days"])),
            "eccentricity": float(old_j.get("eccentricity", {}).get("median", c0["eccentricity"])),
            "tp_yr": float(c0["tp_yr"]),
            "a0_mas": float(c0["a0_mas"]),
            "inclination_deg": float(c0["inclination_deg"]),
            "omega_deg": float(c0["omega_deg"]),
            "big_omega_deg": float(c0["big_omega_deg"]),
        }
        k1_init = float(old_j.get("k1_rv_kms", {}).get("median", 15.0))
        hm_ov = old_j.get("host_mass_used_msun")

        payloads.append({
            "source_id": sid,
            "epochs": ep.model_dump(),
            "metadata": meta.model_dump(),
            "rvs_csv_path": str(rvs_src),
            "init_comp": init_comp,
            "k1_rv_init": k1_init,
            "host_mass_override": hm_ov,
            "seed": 4200 + idx * 17,
            "figure_path": str(fig_dir / f"{sid}_joint_fit.png"),
            "corner_path": str(fig_dir / f"{sid}_joint_corner.png"),
        })

    print(f"Refitting all {len(payloads)} dual targets with calibrated v3 joint MCMC (f_phot <= 1, Laplace REML + ast_jit)...", flush=True)
    results_by_sid: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, out in enumerate(ex.map(_worker_refit_one, payloads), 1):
            sid = out["source_id"]
            j = out["joint"]
            results_by_sid[sid] = j
            pc = j["posterior_probabilities"]
            print(
                f"  [{i:2d}/{len(payloads)}] {sid:19s} | "
                f"M2={j['m2_dyn_msun']['median']:.2f}(+{j['m2_dyn_msun']['err_plus']:.2f}/-{j['m2_dyn_msun']['err_minus']:.2f}) Msun | "
                f"f_phot={j['dilution_a0_over_a1']['median']:.2f} (unc={j['unconstrained_a0_over_a1']:.2f}, tens={j['ast_rv_tension']}) | "
                f"e={j['eccentricity']['median']:.2f} | Rhat={j['max_rhat']:.3f} | {pc['probabilistic_class']}",
                flush=True,
            )

    # Assemble clean v3 catalog with exact DR4 audit provenance + calibrated posteriors
    v3_rows: list[dict[str, Any]] = []
    for row in v2_cat:
        sid = str(row["source_id"])
        j = results_by_sid[sid]
        aud = audit_targets[sid]
        t_aud = aud["tables"]
        in_rvs = bool(t_aud["RvsTwoBodyOrbit"]["matched"])
        in_acc = bool(t_aud["NssAccelerationAstro"]["matched"])

        merged = dict(row)
        merged["joint_mcmc"] = j
        merged["honest_class"] = j["posterior_probabilities"]["probabilistic_class"]
        merged["class_tier"] = j["posterior_probabilities"]["class_tier"]
        merged["dr4_audit_v3"] = {
            "positive_control_in_GaiaSource": bool(aud["positive_control_in_GaiaSource"]),
            "in_NssTwoBodyOrbit": bool(t_aud["NssTwoBodyOrbit"]["matched"]),
            "in_NssTwoBodyOrbitSupp": bool(t_aud["NssTwoBodyOrbitSupp"]["matched"]),
            "in_NssMultipleOrbits": bool(t_aud["NssMultipleOrbits"]["matched"]),
            "in_NssMultipleOrbitsSupp": bool(t_aud["NssMultipleOrbitsSupp"]["matched"]),
            "in_NssAccelerationAstro": in_acc,
            "in_RvsTwoBodyOrbit": in_rvs,
            "in_GaiaExoplanetCandidates": bool(aud["in_GaiaExoplanetCandidates"]),
            "in_BhTwoBodyOrbit": bool(aud["in_BhTwoBodyOrbit"]),
            "discovery_channel": "Track A (DR4 RvsTwoBodyOrbit SB1 + new astrometric inclination/mass)" if in_rvs else "Track B (Blind astrometric detection + raw RVS epochs; absent from RvsTwoBodyOrbit)",
        }
        v3_rows.append(merged)

    # Sort cleanly: converged non-tension compact/WD/substellar first, then tension/provisional
    tier_order = {
        "compact_candidate": 0,
        "massive_wd_candidate": 1,
        "wd_candidate": 2,
        "substellar_candidate": 3,
        "borderline_substellar": 4,
        "stellar_companion": 5,
        "luminous_binary": 6,
        "tension": 7,
        "provisional": 8,
    }
    v3_rows.sort(
        key=lambda r: (
            tier_order.get(r["class_tier"], 9),
            -r["joint_mcmc"]["m2_dyn_msun"]["median"],
        )
    )

    out_json = v3_root / "catalog_v3_calibrated.json"
    out_json.write_text(json.dumps(v3_rows, indent=2), encoding="utf-8")

    # Export clean machine-readable CSV
    csv_cols = [
        "source_id", "in_RvsTwoBodyOrbit", "in_NssAccelerationAstro", "probabilistic_class",
        "converged", "max_rhat", "min_ess", "ast_rv_tension",
        "period_days", "period_err", "ecc", "ecc_err", "inc_deg", "inc_err",
        "k1_rv_kms", "k1_err", "a0_mas", "f_phot", "f_phot_err", "unconstrained_a0_over_a1",
        "ast_jit_mas", "m2_dyn_msun", "m2_err_plus", "m2_err_minus", "m2_dyn_mjup",
        "p_above_chandra", "p_wd_range", "p_substellar_lt_80mj", "p_dark_fphot_ge_070",
    ]
    with (v3_root / "catalog_v3_calibrated.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_cols)
        w.writeheader()
        for r in v3_rows:
            j = r["joint_mcmc"]
            pc = j["posterior_probabilities"]
            a3 = r["dr4_audit_v3"]
            w.writerow({
                "source_id": r["source_id"],
                "in_RvsTwoBodyOrbit": a3["in_RvsTwoBodyOrbit"],
                "in_NssAccelerationAstro": a3["in_NssAccelerationAstro"],
                "probabilistic_class": pc["probabilistic_class"],
                "converged": j["converged"],
                "max_rhat": j["max_rhat"],
                "min_ess": j["min_ess"],
                "ast_rv_tension": j["ast_rv_tension"],
                "period_days": j["period_days"]["median"],
                "period_err": round(0.5 * (j["period_days"]["err_plus"] + j["period_days"]["err_minus"]), 4),
                "ecc": j["eccentricity"]["median"],
                "ecc_err": round(0.5 * (j["eccentricity"]["err_plus"] + j["eccentricity"]["err_minus"]), 4),
                "inc_deg": j["inclination_deg"]["median"],
                "inc_err": round(0.5 * (j["inclination_deg"]["err_plus"] + j["inclination_deg"]["err_minus"]), 2),
                "k1_rv_kms": j["k1_rv_kms"]["median"],
                "k1_err": round(0.5 * (j["k1_rv_kms"]["err_plus"] + j["k1_rv_kms"]["err_minus"]), 3),
                "a0_mas": j["a0_mas"]["median"],
                "f_phot": j["dilution_a0_over_a1"]["median"],
                "f_phot_err": round(0.5 * (j["dilution_a0_over_a1"]["err_plus"] + j["dilution_a0_over_a1"]["err_minus"]), 3),
                "unconstrained_a0_over_a1": j["unconstrained_a0_over_a1"],
                "ast_jit_mas": j["ast_jitter_mas"]["median"],
                "m2_dyn_msun": j["m2_dyn_msun"]["median"],
                "m2_err_plus": j["m2_dyn_msun"]["err_plus"],
                "m2_err_minus": j["m2_dyn_msun"]["err_minus"],
                "m2_dyn_mjup": j["m2_dyn_mjup"]["median"],
                "p_above_chandra": pc["p_above_chandra_gt_138msun"],
                "p_wd_range": pc["p_wd_range_045_138msun"],
                "p_substellar_lt_80mj": pc["p_substellar_lt_80mj"],
                "p_dark_fphot_ge_070": pc["p_dark_fphot_ge_070"],
            })

    n_conv = sum(1 for r in v3_rows if r["joint_mcmc"]["converged"])
    n_tens = sum(1 for r in v3_rows if r["joint_mcmc"]["ast_rv_tension"])
    print(f"\nDONE in {time.time() - t0:.1f}s: {n_conv}/{len(v3_rows)} converged (Rhat <= 1.06), {n_tens} flagged with astrometry-RV tension.", flush=True)
    print(f"Saved calibrated catalog to {out_json}")


if __name__ == "__main__":
    main()
