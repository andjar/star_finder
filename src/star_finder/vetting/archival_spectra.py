"""Public multi-band SED (2MASS + AllWISE) & archival spectroscopic survey cross-match.

Uses Harvard CfA VizieR ASU-TSV (vizier.cfa.harvard.edu) to query:
  1. 2MASS Point Source Catalog (II/246/out): J, H, Ks magnitudes
  2. AllWISE (II/328/allwise): W1, W2 magnitudes
     -> Computes (G - Ks)_0 color excess to test for cool K/M-dwarf inner binary NIR excess!
  3. Public ground-based spectroscopic archives:
     - APOGEE DR17 (III/286/dr17all)
     - LAMOST DR9 LRS (V/156/dr9lrs)
     - GALAH DR3 (J/MNRAS/506/150/catalog)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import requests

from star_finder.vetting.neighbors import VIZIER_HARVARD_TSV, _parse_asu_tsv, _to_float_or_none

_BPRP_GRID = np.array([0.0, 0.3, 0.6, 0.82, 1.0, 1.25, 1.5, 1.85, 2.2, 2.6, 3.0, 3.5], dtype=np.float64)
_GKS_GRID = np.array([0.0, 0.55, 1.15, 1.52, 1.82, 2.18, 2.52, 2.98, 3.38, 3.82, 4.25, 4.75], dtype=np.float64)


def expected_ms_g_minus_ks(bp_rp_0: float) -> float:
    return float(np.interp(bp_rp_0, _BPRP_GRID, _GKS_GRID))


def _vizier_cone(source: str, ra_deg: float, dec_deg: float, radius_arcsec: float, out_cols: str, sess: requests.Session) -> list[dict[str, str]]:
    r = sess.get(
        VIZIER_HARVARD_TSV,
        params={
            "-source": source,
            "-c": f"{ra_deg:.6f} {dec_deg:+.6f}",
            "-c.rs": f"{radius_arcsec:.1f}",
            "-out": out_cols,
            "-out.max": "3",
        },
        timeout=20,
    )
    r.raise_for_status()
    return _parse_asu_tsv(r.text)


def query_sed_and_archival_spectra(
    ra_deg: float,
    dec_deg: float,
    g_mag: float,
    bp_rp: float,
    ag_gspphot: float | None = None,
    ebpminrp_gspphot: float | None = None,
    radius_arcsec: float = 3.5,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Query 2MASS, AllWISE, APOGEE DR17, LAMOST DR9, and GALAH DR3 via Harvard CfA VizieR."""
    sess = session or requests.Session()
    out: dict[str, Any] = {
        "twomass": None,
        "allwise": None,
        "nir_excess_mag": None,
        "nir_excess_flag": False,
        "archival_spectra": [],
    }

    # 1. 2MASS J, H, Ks
    try:
        rows = _vizier_cone("II/246/out", ra_deg, dec_deg, radius_arcsec, "Jmag,Hmag,Kmag", sess)
        if rows:
            j_m = _to_float_or_none(rows[0].get("Jmag"))
            h_m = _to_float_or_none(rows[0].get("Hmag"))
            k_m = _to_float_or_none(rows[0].get("Kmag"))
            if k_m is not None:
                out["twomass"] = {
                    "j_mag": None if j_m is None else round(j_m, 3),
                    "h_mag": None if h_m is None else round(h_m, 3),
                    "ks_mag": round(k_m, 3),
                }
                ag = float(ag_gspphot or 0.0)
                ebr = float(ebpminrp_gspphot or 0.0)
                ak = 0.11 * ag
                g_ks_0 = (g_mag - ag) - (k_m - ak)
                g_ks_exp = expected_ms_g_minus_ks(bp_rp - ebr)
                nir_exc = g_ks_0 - g_ks_exp
                out["nir_excess_mag"] = round(float(nir_exc), 3)
                out["nir_excess_flag"] = bool(nir_exc > 0.35)
    except Exception:
        pass

    # 2. AllWISE W1, W2
    try:
        rows = _vizier_cone("II/328/allwise", ra_deg, dec_deg, radius_arcsec, "W1mag,W2mag", sess)
        if rows:
            w1 = _to_float_or_none(rows[0].get("W1mag"))
            w2 = _to_float_or_none(rows[0].get("W2mag"))
            if w1 is not None:
                out["allwise"] = {"w1_mag": round(w1, 3), "w2_mag": None if w2 is None else round(w2, 3)}
    except Exception:
        pass

    # 3. APOGEE DR17
    try:
        rows = _vizier_cone("III/286/dr17all", ra_deg, dec_deg, radius_arcsec, "APOGEE,Nvis,Vhelio,Vscat,Teff,logg", sess)
        if rows:
            out["archival_spectra"].append({
                "survey": "APOGEE DR17",
                "id": rows[0].get("APOGEE", ""),
                "n_visits": int(_to_float_or_none(rows[0].get("Nvis")) or 1),
                "rv_kms": _to_float_or_none(rows[0].get("Vhelio")),
                "rv_scatter_kms": _to_float_or_none(rows[0].get("Vscat")),
                "teff": _to_float_or_none(rows[0].get("Teff")),
                "logg": _to_float_or_none(rows[0].get("logg")),
            })
    except Exception:
        pass

    # 4. LAMOST DR9 LRS
    try:
        rows = _vizier_cone("V/156/dr9lrs", ra_deg, dec_deg, radius_arcsec, "ObsID,RV,Teff,logg", sess)
        if rows:
            out["archival_spectra"].append({
                "survey": "LAMOST DR9",
                "id": rows[0].get("ObsID", ""),
                "rv_kms": _to_float_or_none(rows[0].get("RV")),
                "teff": _to_float_or_none(rows[0].get("Teff")),
                "logg": _to_float_or_none(rows[0].get("logg")),
            })
    except Exception:
        pass

    # 5. GALAH DR3
    try:
        rows = _vizier_cone("J/MNRAS/506/150/catalog", ra_deg, dec_deg, radius_arcsec, "sobject_id,rv_galah,teff,logg", sess)
        if rows:
            out["archival_spectra"].append({
                "survey": "GALAH DR3",
                "id": rows[0].get("sobject_id", ""),
                "rv_kms": _to_float_or_none(rows[0].get("rv_galah")),
                "teff": _to_float_or_none(rows[0].get("teff")),
                "logg": _to_float_or_none(rows[0].get("logg")),
            })
    except Exception:
        pass

    return out
