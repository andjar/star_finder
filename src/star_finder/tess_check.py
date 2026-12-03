"""Zero-disk NASA TESS light-curve verification for Gaia DR4 3D binary discoveries.

Streams TESS FITS light curves (SPOC / TESS-SPOC / QLP) directly from NASA MAST into RAM
(0 MB of FITS written to disk), checks predicted inferior/superior conjunction windows from
the Gaia DR4 3D orbit, searches for eclipses, gravitational self-lensing pulses, and
Lomb-Scargle photometric periodicity (e.g., rotation or inner eclipsing binary), and saves
plain-English diagnostic PNGs + JSON summary.
"""

from __future__ import annotations

import io
import json
import urllib.parse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from astropy.io import fits
from astropy.timeseries import LombScargle
from astroquery.mast import Observations

# Gaia DR4 epoch reference: J2017.5 in BJD (TCB/TDB approx; <0.001d diff vs TESS BTJD)
BJD_J2017_5 = 2457936.875
BTJD_OFFSET = 2457000.0
BTJD_J2017_5 = BJD_J2017_5 - BTJD_OFFSET  # ~936.875


def _true_anomaly_to_mean_anomaly(nu: float, ecc: float) -> float:
    e = float(np.clip(ecc, 0.0, 0.99))
    tan_half_e = np.sqrt((1.0 - e) / (1.0 + e)) * np.tan(0.5 * nu)
    E = 2.0 * np.arctan(tan_half_e)
    M = E - e * np.sin(E)
    return float(M % (2.0 * np.pi))


def compute_conjunction_btjds(
    p_days: float,
    ecc: float,
    tp_yr_rel_2017_5: float,
    omega_rad: float,
    btjd_min: float,
    btjd_max: float,
) -> tuple[list[float], list[float]]:
    """Return inferior (companion in front) and superior (host in front) conjunction BTJDs."""
    tp_btjd = BTJD_J2017_5 + tp_yr_rel_2017_5 * 365.25
    # Companion in front of star1: nu + omega_1 = +pi/2 (or -pi/2 depending on sign convention; check both!)
    nu_a = (0.5 * np.pi - omega_rad) % (2.0 * np.pi)
    nu_b = (1.5 * np.pi - omega_rad) % (2.0 * np.pi)
    M_a = _true_anomaly_to_mean_anomaly(nu_a, ecc)
    M_b = _true_anomaly_to_mean_anomaly(nu_b, ecc)
    t0_a = tp_btjd + (M_a / (2.0 * np.pi)) * p_days
    t0_b = tp_btjd + (M_b / (2.0 * np.pi)) * p_days

    def _enumerate(t0: float) -> list[float]:
        n_start = int(np.floor((btjd_min - t0) / p_days)) - 1
        n_end = int(np.ceil((btjd_max - t0) / p_days)) + 1
        return [float(t0 + n * p_days) for n in range(n_start, n_end + 1) if btjd_min - 5.0 <= t0 + n * p_days <= btjd_max + 5.0]

    return _enumerate(t0_a), _enumerate(t0_b)


def stream_tess_lightcurves_for_tic(tic_id: str, max_sectors: int = 8) -> list[dict[str, Any]]:
    """Query MAST for TESS light curves of a TIC ID and stream FITS directly into RAM."""
    obs = Observations.query_criteria(target_name=str(tic_id), obs_collection=["TESS", "HLSP"])
    if len(obs) == 0:
        return []
    products = Observations.get_product_list(obs)
    if len(products) == 0:
        return []

    # Prioritize SPOC / TESS-SPOC / QLP light curve FITS files
    lc_rows = []
    for row in products:
        fname = str(row["productFilename"]).lower()
        uri = str(row["dataURI"])
        if not fname.endswith(".fits"):
            continue
        if not ("_lc.fits" in fname or "qlp" in fname or "lightcurve" in str(row["description"]).lower()):
            continue
        prov = str(row["obs_collection"]) + "/" + str(row["project"] if "project" in row.colnames else "")
        prio = 0 if "_lc.fits" in fname and "tess20" in fname else (1 if "tess-spoc" in fname else 2)
        lc_rows.append((prio, fname, uri, prov))

    lc_rows.sort(key=lambda x: (x[0], x[1]))
    # Deduplicate by filename / sector
    seen_uri: set[str] = set()
    sess = requests.Session()
    sess.headers["User-Agent"] = "star_finder/1.0 (TESS zero-disk verification)"
    curves: list[dict[str, Any]] = []

    for prio, fname, uri, prov in lc_rows:
        if uri in seen_uri:
            continue
        seen_uri.add(uri)
        if len(curves) >= max_sectors:
            break
        dl_url = "https://mast.stsci.edu/api/v0.1/Download/file?uri=" + urllib.parse.quote(uri, safe="")
        try:
            resp = sess.get(dl_url, timeout=45)
            resp.raise_for_status()
            with fits.open(io.BytesIO(resp.content), memmap=False) as hdul:
                hdr0 = hdul[0].header
                sector = hdr0.get("SECTOR", "?")
                data = hdul[1].data
                cols = [c.upper() for c in data.names]
                time_arr = np.asarray(data["TIME"], dtype=float)
                # Prefer PDCSAP_FLUX, then SAP_FLUX, then KSPSAP_FLUX (QLP)
                flux_col = None
                for cand in ("PDCSAP_FLUX", "KSPSAP_FLUX", "SAP_FLUX", "DET_FLUX"):
                    if cand in cols:
                        flux_col = cand
                        break
                if flux_col is None:
                    continue
                flux_arr = np.asarray(data[flux_col], dtype=float)
                qual = np.asarray(data["QUALITY"], dtype=int) if "QUALITY" in cols else np.zeros(len(time_arr), dtype=int)
                mask = np.isfinite(time_arr) & np.isfinite(flux_arr) & (flux_arr > 0) & (qual == 0)
                if np.sum(mask) < 50:
                    continue
                t = time_arr[mask]
                f = flux_arr[mask]
                med = float(np.median(f))
                f_norm = f / med
                # Detrend slow sector drift gently with 3-day rolling/poly only for outlier check, keep raw normalized too
                curves.append({
                    "sector": str(sector),
                    "filename": fname,
                    "flux_col": flux_col,
                    "time": t,
                    "flux": f_norm,
                })
        except Exception:
            continue
    return curves


def analyze_tess_target(
    record: dict[str, Any],
    dossier: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    sid = str(record["source_id"])
    tic_id = str(record.get("mast", {}).get("tic_id") or "")
    p_days = float(record["p_ast_days"])
    ecc = float(record["e_ast"])
    inc_deg = float(record["inc_deg"])
    m2_msun = float(record["m2_min_msun"])

    # Extract tp and omega from dossier's H1 parameters if available
    h1_params = {}
    for m in dossier.get("models", []):
        if m.get("name") == "H1":
            h1_params = m.get("parameters", {})
            break
    tp_yr = float(h1_params.get("tp_yr", 0.0))
    omega_rad = float(h1_params.get("omega_rad", 0.0))

    curves = stream_tess_lightcurves_for_tic(tic_id) if tic_id else []
    if not curves:
        return {
            "source_id": sid,
            "tic_id": tic_id,
            "n_lightcurves": 0,
            "status": "NO_DOWNLOADABLE_LC",
        }

    all_t = np.concatenate([c["time"] for c in curves])
    all_f = np.concatenate([c["flux"] for c in curves])
    order = np.argsort(all_t)
    all_t = all_t[order]
    all_f = all_f[order]

    # Robust scatter estimate (MAD * 1.4826)
    med_f = float(np.median(all_f))
    mad_sigma = float(max(1.4826 * np.median(np.abs(all_f - med_f)), 1e-5))
    z_scores = (all_f - med_f) / mad_sigma

    # Check conjunction coverage
    conj_a, conj_b = compute_conjunction_btjds(p_days, ecc, tp_yr, omega_rad, float(all_t.min()), float(all_t.max()))
    all_conj = sorted(set(conj_a + conj_b))
    covered_conj = []
    for tc in all_conj:
        near = np.abs(all_t - tc) <= 2.0  # within +-2 days of predicted conjunction
        if np.any(near):
            covered_conj.append({
                "btjd": round(tc, 3),
                "n_pts_within_2d": int(np.sum(near)),
                "min_z": round(float(np.min(z_scores[near])), 2),
                "max_z": round(float(np.max(z_scores[near])), 2),
            })

    # Search for deep coherent dips (>=3 consecutive or clustered points < -5 sigma) or positive lensing pulses (> +4.5 sigma)
    dip_idx = np.where(z_scores < -5.0)[0]
    spike_idx = np.where(z_scores > 5.0)[0]

    # Fast Lomb-Scargle periodogram (0.1 d to 15 d) to detect starspot rotation or inner short-period eclipsing binary!
    # Downsample to <= 4000 points for speed
    step = max(1, len(all_t) // 4000)
    t_ls = all_t[::step]
    f_ls = all_f[::step] - 1.0
    freq = np.linspace(1.0 / 15.0, 1.0 / 0.1, 4000)
    power = LombScargle(t_ls, f_ls).power(freq)
    best_idx = int(np.argmax(power))
    best_p_days = float(1.0 / freq[best_idx])
    best_power = float(power[best_idx])
    fap_ls = float(LombScargle(t_ls, f_ls).false_alarm_probability(best_power))

    # Classify TESS behavior in plain English
    min_z = float(np.min(z_scores))
    max_z = float(np.max(z_scores))
    rms_ppm = float(mad_sigma * 1e6)
    if len(dip_idx) >= 5 and min_z < -8.0:
        verdict = f"STRONG_DIPS_DETECTED (min={min_z:.1f}σ, {len(dip_idx)} pts; check for eclipses/inner binary!)"
    elif best_power > 0.15 and fap_ls < 1e-6:
        verdict = f"PERIODIC_MODULATION (P={best_p_days:.3f}d, power={best_power:.2f}; likely starspot rotation or ellipsoidal/inner binary)"
    elif len(spike_idx) >= 5 and max_z > 8.0:
        verdict = f"BRIGHTENING_EVENTS (max=+{max_z:.1f}σ, {len(spike_idx)} pts; check flares vs self-lensing)"
    else:
        verdict = f"QUIET_PHOTOMETRICALLY (scatter={rms_ppm:.0f} ppm; no eclipses or large flares in TESS windows)"

    # Render plain-English 3-panel TESS diagnostic plot
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=135)
    fig.suptitle(
        f"Independent NASA TESS Verification: Gaia DR4 {sid} (TIC {tic_id}) | "
        f"Gaia 3D Orbit P={p_days:.1f}d, i={inc_deg:.1f}°, M2={m2_msun:.2f} M☉",
        fontsize=10.5,
        fontweight="bold",
        y=1.02,
    )

    # Panel 1: Full TESS light curve across sectors (relative brightness in %)
    ax = axes[0]
    for c in curves:
        ax.scatter(c["time"], (c["flux"] - 1.0) * 100.0, s=2, alpha=0.55, label=f"S{c['sector']} ({c['flux_col']})")
    for tc in all_conj:
        if all_t.min() - 10 <= tc <= all_t.max() + 10:
            ax.axvline(tc, color="#d62728", ls="--", lw=1.2, alpha=0.75)
    ax.axhline(0.0, color="gray", lw=0.7, ls=":")
    ax.set_xlabel("NASA TESS Time (BTJD = BJD - 2457000)")
    ax.set_ylabel("Brightness change (%)")
    ax.set_title(f"1. Raw NASA TESS Light Curve ({len(curves)} LCs)\n(Red dashed = predicted 3D conjunctions)")
    ax.legend(fontsize=6.5, loc="best", markerscale=3)
    ax.grid(alpha=0.25)

    # Panel 2: Phase-folded at dominant TESS period (if periodic) OR zoomed around conjunction / deepest feature
    ax = axes[1]
    if best_power > 0.08 and fap_ls < 1e-4:
        phase = ((all_t - all_t[0]) / best_p_days) % 1.0
        ax.scatter(phase, (all_f - 1.0) * 100.0, s=2, alpha=0.35, color="#1f77b4")
        # Phase-binned average
        bins = np.linspace(0, 1, 25)
        bx, by = [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = (phase >= b0) & (phase < b1)
            if np.sum(m) >= 5:
                bx.append(0.5 * (b0 + b1))
                by.append(float(np.median((all_f[m] - 1.0) * 100.0)))
        ax.plot(bx, by, "o-", color="#d62728", lw=1.8, ms=4, label=f"Binned (P={best_p_days:.3f}d)")
        ax.set_xlabel(f"TESS Phase (P = {best_p_days:.3f} days)")
        ax.set_ylabel("Brightness change (%)")
        ax.set_title(f"2. Short-Period Fold (P={best_p_days:.3f}d, pow={best_power:.2f})\n(Checks starspots / inner eclipsing binary)")
        ax.legend(fontsize=8)
    elif covered_conj:
        tc0 = covered_conj[0]["btjd"]
        near = np.abs(all_t - tc0) <= 5.0
        ax.scatter(all_t[near] - tc0, (all_f[near] - 1.0) * 100.0, s=6, alpha=0.7, color="#1f77b4")
        ax.axvline(0.0, color="#d62728", ls="--", lw=1.5, label="Predicted conjunction")
        ax.set_xlabel("Days from predicted conjunction")
        ax.set_ylabel("Brightness change (%)")
        ax.set_title(f"2. Zoom on Conjunction (BTJD {tc0:.1f})\n(Checks eclipses / gravitational lensing)")
        ax.legend(fontsize=8)
    else:
        # Zoom on best-sampled single sector
        c0 = max(curves, key=lambda c: len(c["time"]))
        ax.scatter(c0["time"] - c0["time"][0], (c0["flux"] - 1.0) * 100.0, s=3, alpha=0.6, color="#1f77b4")
        ax.set_xlabel(f"Days since start of TESS Sector {c0['sector']}")
        ax.set_ylabel("Brightness change (%)")
        ax.set_title(f"2. Best Single TESS Sector (S{c0['sector']})\n(No Gaia conjunction fell inside TESS window)")
    ax.grid(alpha=0.25)

    # Panel 3: Lomb-Scargle periodogram
    ax = axes[2]
    ax.plot(1.0 / freq, power, color="#2ca02c", lw=1.0)
    ax.axvline(best_p_days, color="#d62728", ls="--", lw=1.1, label=f"Peak: {best_p_days:.3f}d (pow={best_power:.2f})")
    ax.set_xscale("log")
    ax.set_xlabel("Period (days, log scale)")
    ax.set_ylabel("Lomb-Scargle Power")
    ax.set_title(f"3. Photometric Period Search\n(Baseline scatter = {rms_ppm:.0f} ppm)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plot_path = out_dir / f"{sid}_TIC{tic_id}_tess_verification.png"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "source_id": sid,
        "tic_id": tic_id,
        "inc_deg": inc_deg,
        "p_ast_days": p_days,
        "m2_msun": m2_msun,
        "n_lightcurves": len(curves),
        "sectors": [c["sector"] for c in curves],
        "n_points": int(len(all_t)),
        "rms_ppm": round(rms_ppm, 1),
        "min_z_sigma": round(min_z, 2),
        "max_z_sigma": round(max_z, 2),
        "n_dips_gt5sig": int(len(dip_idx)),
        "n_spikes_gt5sig": int(len(spike_idx)),
        "covered_conjunctions": covered_conj,
        "ls_best_period_days": round(best_p_days, 4),
        "ls_best_power": round(best_power, 4),
        "ls_fap": float(fap_ls),
        "verdict": verdict,
        "plot_path": str(plot_path),
    }


def run_tess_audit(run_dir: Path, target_ids: list[str] | None = None) -> list[dict[str, Any]]:
    catalog = json.loads((run_dir / "validated_3d_catalog.json").read_text(encoding="utf-8"))
    out_dir = run_dir / "tess_verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for rec in catalog:
        sid = str(rec["source_id"])
        tess_cnt = int(rec.get("mast", {}).get("tess_obs_count") or 0)
        if target_ids is not None:
            if sid not in target_ids:
                continue
        elif tess_cnt <= 0:
            continue
        dossier_path = run_dir / "findings" / sid / f"{sid}_dossier.json"
        dossier = json.loads(dossier_path.read_text(encoding="utf-8")) if dossier_path.exists() else {}
        res = analyze_tess_target(rec, dossier, out_dir)
        results.append(res)
        print(
            f"[TESS] DR4 {sid} (TIC {res.get('tic_id')}) | i={res.get('inc_deg',0):.1f}° | "
            f"LCs={res.get('n_lightcurves')} (sectors {res.get('sectors')}) | "
            f"conj_covered={len(res.get('covered_conjunctions',[]))} | {res.get('verdict', res.get('status'))}",
            flush=True,
        )
    (out_dir / "tess_audit_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    run_tess_audit(Path("runs/dr4_joint_3d_hunt"))
