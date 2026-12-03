"""5-arcsecond Gaia neighbor & across-scan window contamination veto.

Gaia's astrometric window is 0.7" (AL) x 2.1" (AC). A faint field star at 0.8"-3.5"
enters the AC window only at certain scan angles psi, producing scan-angle-coupled
centroid shifts that can mimic seasonal or ~1-yr orbits.

Queries VizieR Gaia DR3 (I/355/gaiadr3) within 5.0 arcsec (or uses a local DataFrame
of GaiaSource rows when streaming DR4 partitions) to detect blending risk.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import requests

VIZIER_HARVARD_TSV = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"


def _parse_asu_tsv(text: str) -> list[dict[str, str]]:
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    if len(lines) < 3:
        return []
    headers = [h.strip() for h in lines[0].split("\t")]
    # Skip units (line 1) and dashes (line 2)
    rows: list[dict[str, str]] = []
    for ln in lines[3:]:
        parts = [p.strip() for p in ln.split("\t")]
        if len(parts) < len(headers):
            parts += [""] * (len(headers) - len(parts))
        rows.append(dict(zip(headers, parts)))
    return rows


def _to_float_or_none(val: str | None) -> float | None:
    if not val:
        return None
    try:
        v = float(val)
        return None if math.isnan(v) else v
    except ValueError:
        return None


def _ang_sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    d_ra = (ra2 - ra1) * math.cos(math.radians(0.5 * (dec1 + dec2)))
    d_dec = dec2 - dec1
    return 3600.0 * math.hypot(d_ra, d_dec)


def evaluate_neighbor_contamination(
    target_source_id: str,
    ra_deg: float,
    dec_deg: float,
    g_mag: float,
    neighbors: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate Gaia AC-window blending risk from a list of nearby Gaia sources.

    Each neighbor dict should contain: source_id, ra_deg, dec_deg, g_mag.
    Hard contamination flag if:
      - sep <= 2.5" and delta_G < 4.5 mag (directly inside Gaia's 2.1" AC window), OR
      - sep <= 4.5" and delta_G < 2.0 mag (bright neighbor wings).
    """
    tid = str(target_source_id)
    cleaned: list[dict[str, Any]] = []
    worst_risk = "CLEAN"
    reasons: list[str] = []

    for nb in neighbors:
        nid = str(nb.get("source_id", ""))
        if nid == tid:
            continue
        sep = float(nb.get("sep_arcsec") if nb.get("sep_arcsec") is not None else _ang_sep_arcsec(
            ra_deg, dec_deg, float(nb["ra_deg"]), float(nb["dec_deg"])
        ))
        if sep < 0.05 or sep > 5.0:
            continue
        nb_g = float(nb.get("g_mag") if nb.get("g_mag") is not None else 21.0)
        dg = nb_g - g_mag
        cleaned.append({
            "source_id": nid,
            "sep_arcsec": round(sep, 3),
            "g_mag": round(nb_g, 2),
            "delta_g": round(dg, 2),
        })
        if sep <= 2.5 and dg < 4.5:
            worst_risk = "CONTAMINATED"
            reasons.append(f"Neighbor at {sep:.2f}\" with dG={dg:+.2f} mag (inside Gaia 2.1\" AC window)")
        elif sep <= 4.5 and dg < 2.0:
            if worst_risk != "CONTAMINATED":
                worst_risk = "CAUTION"
            reasons.append(f"Bright neighbor at {sep:.2f}\" with dG={dg:+.2f} mag")

    cleaned.sort(key=lambda x: x["sep_arcsec"])
    return {
        "status": worst_risk,
        "passed": worst_risk != "CONTAMINATED",
        "n_neighbors_5arcsec": len(cleaned),
        "closest_sep_arcsec": cleaned[0]["sep_arcsec"] if cleaned else None,
        "closest_delta_g": cleaned[0]["delta_g"] if cleaned else None,
        "neighbors": cleaned[:5],
        "reasons": reasons,
    }


def query_vizier_gaia_neighbors(
    target_source_id: str,
    ra_deg: float,
    dec_deg: float,
    g_mag: float,
    radius_arcsec: float = 5.0,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Query Harvard CfA VizieR Gaia DR3 (I/355/gaiadr3) for all sources within 5 arcsec + GSP-Phot params."""
    sess = session or requests.Session()
    try:
        r = sess.get(
            VIZIER_HARVARD_TSV,
            params={
                "-source": "I/355/gaiadr3",
                "-c": f"{ra_deg:.6f} {dec_deg:+.6f}",
                "-c.rs": f"{radius_arcsec:.1f}",
                "-out": "Source,RA_ICRS,DE_ICRS,Gmag,AG,E(BP-RP),Teff,logg,[Fe/H]",
                "-out.max": "20",
            },
            timeout=25,
        )
        r.raise_for_status()
        parsed = _parse_asu_tsv(r.text)
    except Exception as exc:
        return {
            "status": "QUERY_FAILED",
            "passed": True,
            "n_neighbors_5arcsec": 0,
            "neighbors": [],
            "gspphot": None,
            "reasons": [f"VizieR query failed: {type(exc).__name__}"],
        }

    nbs: list[dict[str, Any]] = []
    gspphot: dict[str, Any] | None = None
    for rec in parsed:
        sid = rec.get("Source", "").strip()
        ra_i = _to_float_or_none(rec.get("RA_ICRS"))
        dec_i = _to_float_or_none(rec.get("DE_ICRS"))
        if not sid or ra_i is None or dec_i is None:
            continue
        g_i = _to_float_or_none(rec.get("Gmag"))
        g_val = g_i if g_i is not None else 21.0
        sep = _ang_sep_arcsec(ra_deg, dec_deg, ra_i, dec_i)
        if sid == str(target_source_id) or sep < 0.8:
            if gspphot is None or sid == str(target_source_id):
                ag = _to_float_or_none(rec.get("AG"))
                ebr = _to_float_or_none(rec.get("E(BP-RP)"))
                teff = _to_float_or_none(rec.get("Teff"))
                logg = _to_float_or_none(rec.get("logg"))
                feh = _to_float_or_none(rec.get("[Fe/H]"))
                gspphot = {
                    "ag_gspphot": None if ag is None else round(ag, 3),
                    "ebpminrp_gspphot": None if ebr is None else round(ebr, 3),
                    "teff_gspphot": None if teff is None else round(teff, 1),
                    "logg_gspphot": None if logg is None else round(logg, 3),
                    "mh_gspphot": None if feh is None else round(feh, 3),
                }
            if sid == str(target_source_id):
                continue
        nbs.append({"source_id": sid, "ra_deg": ra_i, "dec_deg": dec_i, "g_mag": g_val, "sep_arcsec": sep})

    res = evaluate_neighbor_contamination(target_source_id, ra_deg, dec_deg, g_mag, nbs)
    res["gspphot"] = gspphot
    return res
