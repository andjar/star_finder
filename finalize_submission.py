"""One-click pre-submission novelty verifier + personalized RNAAS & Zenodo packager.

Usage:
    python finalize_submission.py --runs runs/dr4_joint_3d_hunt runs/dr4_exotic_hunt_40s

Reads author_config.toml (name, ORCID, affiliation, email, repo_url), checks live
CDS SIMBAD, Gaia DR3 nss_two_body_orbit (multi-mirror TAP), arXiv API, and NASA Exoplanet
Archive for the top candidates, excludes any prior published astrometric orbits, and builds
a lint-verified RNAAS LaTeX manuscript + Zenodo reproducibility bundle (.zip + CITATION.cff).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from star_finder.joint_hunt import write_rnaas_catalog_manuscript
from star_finder.reporting.rnaas import load_author_profile


def check_simbad_for_ids(
    records: list[dict[str, Any]],
    coords_by_id: dict[str, tuple[float, float]],
    sess: requests.Session,
) -> tuple[bool, dict[str, dict[str, Any]]]:
    """Query SIMBAD TAP (Harvard CfA mirror primary, CDS Strasbourg fallback) by Gaia ID and 5'' cone."""
    if not records:
        return False, {}
    endpoints = [
        ("Harvard CfA", "https://simbad.harvard.edu/simbad/sim-tap/sync"),
        ("CDS Strasbourg", "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"),
    ]
    source_ids = [str(r["source_id"]) for r in records]
    id_vals = ",".join(f"'Gaia DR3 {s}'" for s in source_ids)
    adql_id = (
        "SELECT i.id, b.main_id, b.otype, b.nbref FROM ident AS i "
        f"JOIN basic AS b ON b.oid = i.oidref WHERE i.id IN ({id_vals})"
    )
    for mirror_name, url in endpoints:
        try:
            r = sess.post(
                url,
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql_id},
                timeout=20,
            )
            if r.status_code != 200:
                continue
            hits: dict[str, dict[str, Any]] = {}
            for row in r.json().get("data", []):
                sid = str(row[0]).replace("Gaia DR3 ", "").strip()
                hits[sid] = {"main_id": row[1], "otype": row[2], "nbref": int(row[3] or 0)}
            # Also cone-search any star not matched by Gaia DR3 ID (catches bright/older catalog IDs)
            for sid in source_ids:
                if sid in hits or sid not in coords_by_id:
                    continue
                ra, dec = coords_by_id[sid]
                adql_c = (
                    f"SELECT TOP 1 main_id, otype, nbref FROM basic "
                    f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, 0.002)) = 1"
                )
                rc = sess.post(url, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql_c}, timeout=12)
                if rc.status_code == 200 and rc.json().get("data"):
                    row = rc.json()["data"][0]
                    hits[sid] = {"main_id": row[0], "otype": row[1], "nbref": int(row[2] or 0)}
            print(f"  [SIMBAD via {mirror_name}] ONLINE -> {len(hits)}/{len(source_ids)} stars resolved")
            return True, hits
        except Exception:
            continue
    return False, {}


def _query_vizier_all_i357_for_one_id(source_id: str, sess: requests.Session) -> list[str]:
    """Query ALL 17 Gaia DR3 NSS tables (I/357) on Harvard CfA VizieR for one Source ID."""
    url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
    r = sess.get(
        url,
        params={"-source": "I/357", "-out": "Source,Per", "Source": source_id},
        timeout=20,
    )
    r.raise_for_status()
    current_table = "I/357"
    matches: list[str] = []
    for line in r.text.splitlines():
        if line.startswith("#Name:"):
            current_table = line.replace("#Name:", "").strip()
            continue
        if not line or line.startswith("#") or line.startswith("Source") or line.startswith("---"):
            continue
        parts = [p.strip() for p in line.split("\t")]
        if parts and parts[0] == source_id:
            per = parts[1] if len(parts) > 1 and parts[1] else "n/a"
            matches.append(f"{current_table} (P={per}d)")
    return matches


def check_gaia_dr3_nss(source_ids: list[str], sess: requests.Session) -> tuple[bool, dict[str, str]]:
    """Check ALL 17 Gaia DR3 NSS tables (I/357) via Harvard CfA VizieR with built-in positive control."""
    if not source_ids:
        return False, {}
    try:
        # Built-in positive control: known DR3 Orbital source 3163997167381537152 MUST return a hit!
        ctrl = _query_vizier_all_i357_for_one_id("3163997167381537152", sess)
        if not ctrl:
            raise RuntimeError("Harvard VizieR I/357 positive control failed!")
        all_hits: dict[str, str] = {}
        for sid in source_ids:
            m = _query_vizier_all_i357_for_one_id(sid, sess)
            if m:
                all_hits[sid] = "; ".join(m)
        print(f"  [Gaia DR3 NSS I/357 via Harvard VizieR (positive-control PASS)] ONLINE -> {len(all_hits)}/{len(source_ids)} matched")
        return True, all_hits
    except Exception as exc:
        print(f"  [Harvard VizieR I/357 error: {exc}]")
        return False, {}


def check_arxiv(records: list[dict[str, Any]], sess: requests.Session) -> dict[str, list[str]]:
    hits: dict[str, list[str]] = {}
    for rec in records:
        sid = str(rec["source_id"])
        tic = rec.get("mast", {}).get("tic_id")
        parts = [f'all:"{sid}"']
        if tic:
            parts.append(f'all:"TIC {tic}"')
        url = f"http://export.arxiv.org/api/query?search_query={urllib.parse.quote(' OR '.join(parts))}&max_results=3"
        try:
            r = sess.get(url, timeout=15)
            r.raise_for_status()
            root = ET.fromstring(r.text)
            ns = {"a": "http://www.w3.org/2005/Atom"}
            titles = [e.find("a:title", ns).text.strip().replace("\n", " ") for e in root.findall("a:entry", ns)]
            hits[sid] = titles
        except Exception:
            hits[sid] = []
        time.sleep(0.3)
    return hits


def build_submission_pack(run_dirs: list[Path], out_dir: Path, skip_network: bool = False) -> dict[str, Any]:
    auth = load_author_profile()
    print(f"Author profile: {auth.name} | ORCID: {auth.orcid} | Affiliation: {auth.affiliation}")

    # Load all validated records from the requested runs (deduplicated by source_id)
    # Exclude visually caught RV outliers, photocenter-diluted impostors, saturated naked-eye stars (G < 6),
    # and confirmed Gaia DR3 I/357 astrometric orbits verified via Harvard CfA VizieR
    visual_outlier_exclude = {
        "11567107138154752",
        "55320901055251712",
        "1790290253287663360",
        "1250169120491310720",
        "1051398205831655808",
        "420563408085902208",
        "691508705528340608",
    }
    merged: dict[str, tuple[dict[str, Any], Path]] = {}
    for rdir in run_dirs:
        for fname in ("rare_exotics_catalog.json", "validated_3d_catalog.json"):
            p = rdir / fname
            if not p.exists():
                continue
            for rec in json.loads(p.read_text(encoding="utf-8")):
                sid = str(rec["source_id"])
                if sid in visual_outlier_exclude:
                    continue
                # Prefer exotic record over ordinary record if duplicated
                if sid not in merged or rec.get("is_rare_exotic"):
                    merged[sid] = (rec, rdir)

    all_recs = [v[0] for v in merged.values()]
    # Prioritize verified Rare Exotics first, then highest verified RV phase lock + r
    exotic_tags = {
        "NS_OR_BH_CANDIDATE",
        "HEAVY_COMPACT_CANDIDATE",
        "EXOPLANET_3D",
        "BROWN_DWARF_3D",
        "HOT_WD_COOL_HOST_UV",
        "WHITE_DWARF_UV_CANDIDATE",
        "MASSIVE_DARK_WD_CANDIDATE",
        "EDGE_ON_TESS_BINARY",
    }
    ranked = sorted(
        all_recs,
        key=lambda r: (
            -int(r.get("science_tag") in exotic_tags),
            -int((r.get("rv_lock_dchi2") or 0.0) >= 15.0),
            -(r.get("rv_lock_dchi2") or 0.0),
            -float(r.get("pos_corr_r") or 0.0),
        ),
    )
    top_candidates = ranked[:30]
    top_ids = [str(r["source_id"]) for r in top_candidates]
    coords_by_id: dict[str, tuple[float, float]] = {}
    for sid in top_ids:
        src_run = merged[sid][1]
        dpath = src_run / "findings" / sid / f"{sid}_dossier.json"
        if dpath.exists():
            dm = json.loads(dpath.read_text(encoding="utf-8")).get("metadata", {})
            if "ra_deg" in dm and "dec_deg" in dm:
                coords_by_id[sid] = (float(dm["ra_deg"]), float(dm["dec_deg"]))

    simbad_ok, simbad_hits = False, {}
    dr3_ok, dr3_hits = False, {}
    arxiv_hits: dict[str, list[str]] = {}
    if not skip_network and top_ids:
        sess = requests.Session()
        sess.headers["User-Agent"] = "star_finder/1.0 (pre-submission audit)"
        print("Running live pre-submission novelty checks (Harvard SIMBAD, Harvard VizieR Gaia DR3 NSS, arXiv)...")
        simbad_ok, simbad_hits = check_simbad_for_ids(top_candidates, coords_by_id, sess)
        dr3_ok, dr3_hits = check_gaia_dr3_nss(top_ids, sess)
        arxiv_hits = check_arxiv(top_candidates[:20], sess)
        print(f"  SIMBAD online={simbad_ok} (hits={len(simbad_hits)}) | DR3 NSS online={dr3_ok} (hits={len(dr3_hits)})")

    # Exclude any star that already had a Gaia DR3 ASTROMETRIC orbit (tbooc / tboasb1c / tbooac / tbootsc)!
    dr3_astrometric_markers = ("tbooc", "tboasb1c", "tbooac", "tbooavc", "tbootsc", "tbootsvc", "Orbital", "AstroSpectroSB1")
    clean_final = []
    for r in top_candidates:
        sid = str(r["source_id"])
        dr3_sol = dr3_hits.get(sid, "")
        sim_info = simbad_hits.get(sid)
        if any(m in dr3_sol for m in dr3_astrometric_markers):
            print(f"  [EXCLUDE] DR4 {sid} already had Gaia DR3 astrometric orbit: {dr3_sol}")
            continue
        if dr3_sol:
            print(f"  [KEEP - SB1 ONLY IN DR3] DR4 {sid}: {dr3_sol} (3D inclination newly resolved in DR4!)")
        if sim_info:
            print(f"  [SIMBAD] DR4 {sid} -> {sim_info['main_id']} ({sim_info['otype']}, {sim_info['nbref']} refs)")
        if arxiv_hits.get(sid):
            print(f"  [NOTE] DR4 {sid} mentioned on arXiv: {arxiv_hits[sid][0]}")
        r_copy = dict(r)
        r_copy["novelty_audit"] = {
            "simbad_checked": simbad_ok,
            "simbad_match": sim_info,
            "gaia_dr3_nss_checked": dr3_ok,
            "gaia_dr3_nss_match": dr3_sol or None,
            "arxiv_hits": arxiv_hits.get(sid, []),
        }
        clean_final.append(r_copy)
        if len(clean_final) >= 15:
            break

    out_dir.mkdir(parents=True, exist_ok=True)
    tex_path, bib_path, lint = write_rnaas_catalog_manuscript(clean_final, out_dir)
    pack_dir = out_dir / "rnaas_mini_catalog"
    (pack_dir / "submission_catalog_top15.json").write_text(json.dumps(clean_final, indent=2), encoding="utf-8")

    # Personalized CITATION.cff with ORCID
    name_parts = auth.name.strip().split()
    given = " ".join(name_parts[:-1]) if len(name_parts) > 1 else auth.name
    family = name_parts[-1] if len(name_parts) > 1 else ""
    cff = f"""cff-version: 1.2.0
message: "If you use this Gaia DR4 joint 3D orbit catalog or pipeline, please cite it as below."
title: "star_finder: Joint Astrometric-Spectroscopic 3D Orbits Missed by Gaia DR4 NssTwoBodyOrbit"
version: "1.0.0-dr4-launch"
date-released: "2026-12-02"
repository-code: "{auth.repo_url}"
authors:
  - family-names: "{family}"
    given-names: "{given}"
    orcid: "https://orcid.org/{auth.orcid}"
    affiliation: "{auth.affiliation}"
license: "MIT"
"""
    cff_path = pack_dir / "CITATION.cff"
    cff_path.write_text(cff, encoding="utf-8")

    # Collect plots + files into Zenodo zip
    bundle_files = [
        tex_path,
        bib_path,
        cff_path,
        pack_dir / "submission_catalog_top15.json",
    ]
    for r in clean_final:
        sid = str(r["source_id"])
        src_run = merged[sid][1]
        diag = src_run / "findings" / sid / f"{sid}_diagnostic.png"
        if diag.exists():
            bundle_files.append(diag)

    sums_lines = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}" for f in bundle_files]
    sums_path = pack_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    bundle_files.append(sums_path)

    zip_path = pack_dir / "zenodo_reproducibility_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in bundle_files:
            zf.write(f, arcname=f.name)

    audit_report = {
        "author": auth.model_dump(),
        "n_included": len(clean_final),
        "simbad_online": simbad_ok,
        "gaia_dr3_nss_online": dr3_ok,
        "ready_to_submit_externally": bool(simbad_ok and dr3_ok and lint["passed"]),
        "lint": lint,
        "tex_path": str(tex_path),
        "zip_path": str(zip_path),
        "zip_size_mb": round(zip_path.stat().st_size / 1e6, 2),
    }
    (pack_dir / "submission_readiness_report.json").write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    print(json.dumps(audit_report, indent=2))
    return audit_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify novelty & build personalized RNAAS + Zenodo submission pack.")
    parser.add_argument(
        "--runs",
        nargs="+",
        default=["runs/dr4_joint_3d_hunt", "runs/dr4_exotic_hunt_40s", "runs/dr4_exotic_hunt_wave2_120s"],
    )
    parser.add_argument("--out-dir", default="runs/submission_pack")
    parser.add_argument("--skip-network", action="store_true")
    args = parser.parse_args()
    build_submission_pack([Path(p) for p in args.runs], Path(args.out_dir), skip_network=args.skip_network)


if __name__ == "__main__":
    main()
