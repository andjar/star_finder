"""Strict, zero-truncation, zero-silent-skip ESA Gaia DR4 NSS cross-match audit.

Verifies EVERY candidate in site/data/flagship_cases.json against ALL ESA Gaia DR4
non-single-star and companion catalogs via:
  1. Live ESA Gaia Archive TAP (if online & responding 200), AND
  2. Exhaustively paginated S3 CDN reads (`list_s3_prefix_all`, zero `max_keys=10` cap,
     zero swallowed exceptions!) across EVERY Parquet file in each target's sky partition for:
       - Gaia/gdr4/Non-single_stars/NssTwoBodyOrbit/data/{rel_dir}
       - Gaia/gdr4/Non-single_stars/NssTwoBodyOrbitSupp/data/{rel_dir}
       - Gaia/gdr4/Non-single_stars/NssMultipleOrbits/data/{rel_dir}
       - Gaia/gdr4/Non-single_stars/NssMultipleOrbitsSupp/data/{rel_dir}
       - Gaia/gdr4/Non-single_stars/NssAccelerationAstro/data/{rel_dir}
       - Gaia/gdr4/Spectroscopy/RvsTwoBodyOrbit/data/{rel_dir}  (verifies SB1 membership!)
       - Global GaiaExoplanetCandidates.parquet & BhTwoBodyOrbit.parquet

Includes a mandatory positive control verifying that NssTwoBodyOrbit reads actually return
real published DR4 orbital rows. Fails loudly on ANY unreadable file!

Outputs: runs/audit_v3/dr4_exhaustive_audit.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from star_finder.io.gaia_cdn import (
    CDN_BASE,
    HttpRangeFile,
    list_s3_prefix_all,
    load_esa_dr4_known_sets,
    read_remote_parquet,
)

DR4_SECTOR_TABLES = {
    "NssTwoBodyOrbit": "Gaia/gdr4/Non-single_stars/NssTwoBodyOrbit/data/",
    "NssTwoBodyOrbitSupp": "Gaia/gdr4/Non-single_stars/NssTwoBodyOrbitSupp/data/",
    "NssMultipleOrbits": "Gaia/gdr4/Non-single_stars/NssMultipleOrbits/data/",
    "NssMultipleOrbitsSupp": "Gaia/gdr4/Non-single_stars/NssMultipleOrbitsSupp/data/",
    "NssAccelerationAstro": "Gaia/gdr4/Non-single_stars/NssAccelerationAstro/data/",
    "RvsTwoBodyOrbit": "Gaia/gdr4/Spectroscopy/RvsTwoBodyOrbit/data/",
}


def _try_esa_tap_check(source_ids: list[str]) -> dict[str, Any]:
    """Attempt live ESA Gaia Archive TAP query across DR4 NSS tables (if DR4 TAP is online)."""
    tap_url = "https://gea.esac.esa.int/tap-server/tap/sync"
    id_csv = ",".join(source_ids)
    out: dict[str, Any] = {"tap_online": False, "tables": {}}
    sess = requests.Session()
    sess.headers["User-Agent"] = "star_finder/3.0 (exhaustive-dr4-audit)"
    for tbl in (
        "gaiadr4.nss_two_body_orbit",
        "gaiadr4.nss_two_body_orbit_supp",
        "gaiadr4.nss_acceleration_astro",
        "gaiadr4.nss_multiple_orbits",
    ):
        try:
            r = sess.post(
                tap_url,
                data={
                    "REQUEST": "doQuery",
                    "LANG": "ADQL",
                    "FORMAT": "json",
                    "QUERY": f"SELECT source_id FROM {tbl} WHERE source_id IN ({id_csv})",
                },
                timeout=20,
            )
            if r.status_code == 200:
                out["tap_online"] = True
                data = r.json().get("data", [])
                out["tables"][tbl] = [str(row[0]) for row in data]
            else:
                out["tables"][tbl] = f"HTTP_{r.status_code}"
        except Exception as exc:
            out["tables"][tbl] = f"ERR_{type(exc).__name__}"
    return out


def _strict_scan_parquet_keys(keys: list[str], target_ids: set[int]) -> tuple[dict[int, dict[str, Any]], int, int]:
    """Read ENTIRE source_id column from EVERY key strictly with ZERO row-group skipping.

    Eliminates any possibility of Parquet leaf-vs-Arrow-column index mismatch or
    unsorted/corrupt min-max statistics. Fails loudly on any unreadable file!
    Returns (matches_by_id, total_files_read, total_rows_scanned).
    """
    matches: dict[int, dict[str, Any]] = {}
    total_rows = 0
    for k in keys:
        rf = HttpRangeFile(CDN_BASE + k.lstrip("/"))
        pf = pq.ParquetFile(rf)
        names = pf.schema_arrow.names
        if "source_id" not in names:
            raise RuntimeError(f"Missing source_id column in {k}")
        total_rows += pf.metadata.num_rows

        # Read the ENTIRE source_id column (no row-group min/max pruning!)
        sid_tbl = pf.read(columns=["source_id"], use_threads=False)
        sids_all = [int(x) for x in sid_tbl.column("source_id").to_pylist() if x is not None]
        hit_ids = set(sids_all) & target_ids
        if not hit_ids:
            continue

        want_cols = ["source_id"]
        for opt in (
            "nss_solution_type",
            "period",
            "eccentricity",
            "semi_amplitude_primary",
            "a_thiele_innes",
            "b_thiele_innes",
            "f_thiele_innes",
            "g_thiele_innes",
            "significance",
        ):
            if opt in names:
                want_cols.append(opt)
        tbl = pf.read(columns=want_cols, use_threads=False)
        # NEVER use pandas df.iterrows() on mixed int64+float64 frames (it upcasts 64-bit
        # Gaia source_ids > 2^53 to float64 and corrupts the low bits!). Use PyArrow to_pylist()!
        for row in tbl.to_pylist():
            raw_sid = row.get("source_id")
            if raw_sid is None:
                continue
            sid_i = int(raw_sid)
            if sid_i not in hit_ids:
                continue
            info: dict[str, Any] = {"file": k}
            for opt in want_cols:
                if opt == "source_id":
                    continue
                val = row.get(opt)
                if val is not None and not (isinstance(val, float) and val != val):
                    info[opt] = val if isinstance(val, str) else round(float(val), 4)
            matches[sid_i] = info
    return matches, len(keys), total_rows


def _locate_sector_for_source(sid: str) -> str:
    """Recover exact sector string from the source run catalogs."""
    for p in (
        Path("runs/zenodo_upload_ready_v2/catalog_flagship_23_joint_orbits_v2.json"),
        Path("runs/zenodo_upload_ready_v2/vetted_blind_substellar.json"),
        Path("runs/dr4_exotic_hunt_wave3_overnight/rare_exotics_catalog.json"),
        Path("runs/dr4_exotic_hunt_wave2_120s/rare_exotics_catalog.json"),
        Path("runs/dr4_exotic_hunt_40s/rare_exotics_catalog.json"),
        Path("runs/dr4_blind_exo_compact_80s/blind_discoveries_catalog.json"),
        Path("runs/dr4_blind_exo_compact_wave2_overnight/blind_discoveries_catalog.json"),
    ):
        if not p.exists():
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        rows = raw.get("verified_novel", []) if isinstance(raw, dict) else raw
        for r in rows:
            if str(r.get("source_id")) == sid and r.get("sector"):
                return str(r["sector"])
    raise KeyError(f"Could not find sector for {sid}")


def main() -> None:
    out_dir = Path("runs/audit_v3")
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = json.loads(Path("site/data/flagship_cases.json").read_text(encoding="utf-8"))
    sids = [str(c["source_id"]) for c in cases]
    print(f"Running EXHAUSTIVE, ZERO-TRUNCATION ESA Gaia DR4 NSS audit on all {len(sids)} targets...", flush=True)

    # 1. Try ESA TAP directly first
    tap_res = _try_esa_tap_check(sids)
    print(f"  [ESA Gaia TAP] online={tap_res['tap_online']} | details={tap_res['tables']}", flush=True)

    # 2. Global DR4 Exoplanet & BH catalogs (zero swallowed errors)
    known_exo, known_bh = load_esa_dr4_known_sets()
    print(f"  [Global DR4 PV tables] GaiaExoplanetCandidates={len(known_exo)}, BhTwoBodyOrbit={len(known_bh)}", flush=True)

    # 3. Group all 32 targets by exact sector rel_dir
    by_rel_dir: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        sid = str(c["source_id"])
        sec = _locate_sector_for_source(sid)
        rel_dir = sec.replace("_sector_", "/sector_") + "/"
        by_rel_dir.setdefault(rel_dir, []).append({"case_id": c["case_id"], "source_id": sid, "tier": c["evidence_tier"], "sector": sec})

    print(f"  Scanning {len(by_rel_dir)} unique sky partitions across all 6 per-sector DR4 NSS/RVS tables...", flush=True)

    # Mandatory positive control: check first partition's NssTwoBodyOrbit has > 0 rows and returns its own first ID!
    first_rel = next(iter(by_rel_dir))
    _, ctrl_files = list_s3_prefix_all(DR4_SECTOR_TABLES["NssTwoBodyOrbit"] + first_rel)
    ctrl_keys = sorted(k for k, _ in ctrl_files if k.endswith(".parquet"))
    if not ctrl_keys:
        raise RuntimeError(f"Positive control failed: no NssTwoBodyOrbit parquet files in {first_rel}")
    ctrl_df, _ = read_remote_parquet(ctrl_keys[0], columns=["source_id"])
    ctrl_id = int(ctrl_df["source_id"].dropna().iloc[0])
    ctrl_hit, _, _ = _strict_scan_parquet_keys(ctrl_keys, {ctrl_id})
    if ctrl_id not in ctrl_hit:
        raise RuntimeError(f"Positive control FAILED: known DR4 NssTwoBodyOrbit source {ctrl_id} was not matched!")
    print(f"  [POSITIVE CONTROL PASS] Confirmed NssTwoBodyOrbit scan recovered known DR4 source {ctrl_id} ({len(ctrl_keys)} parquet files in {first_rel})", flush=True)

    # Scan every sector across all 6 tables strictly (no silent failures, full S3 pagination!)
    audit_by_sid: dict[str, dict[str, Any]] = {
        str(c["source_id"]): {
            "case_id": c["case_id"],
            "source_id": str(c["source_id"]),
            "evidence_tier": c["evidence_tier"],
            "category_label": c["category_label"],
            "in_GaiaExoplanetCandidates": int(c["source_id"]) in known_exo,
            "in_BhTwoBodyOrbit": int(c["source_id"]) in known_bh,
            "tables": {},
        }
        for c in cases
    }

    max_files_seen: dict[str, int] = {t: 0 for t in DR4_SECTOR_TABLES}
    gaia_source_matched = 0
    for idx_rel, (rel_dir, members) in enumerate(sorted(by_rel_dir.items()), 1):
        id_set = {int(m["source_id"]) for m in members}
        reg_only = rel_dir.split("/")[0] + "/"

        # Per-target positive control: confirm EVERY target appears in GaiaSource in this partition!
        gs_dirs, gs_top = list_s3_prefix_all("Gaia/gdr4/GaiaSource/data/" + reg_only)
        gs_keys = [k for k, _ in gs_top if k.endswith(".parquet")]
        for sd in gs_dirs:
            _, sfiles = list_s3_prefix_all(sd)
            gs_keys.extend(k for k, _ in sfiles if k.endswith(".parquet"))
        gs_matches, _, _ = _strict_scan_parquet_keys(sorted(set(gs_keys)), id_set)
        for m in members:
            in_gs = int(m["source_id"]) in gs_matches
            audit_by_sid[m["source_id"]]["positive_control_in_GaiaSource"] = in_gs
            if in_gs:
                gaia_source_matched += 1
            else:
                raise RuntimeError(
                    f"Per-target positive control FAILED: {m['source_id']} not found in GaiaSource under {reg_only}!"
                )

        # Scan EVERY sector_* directory under region=<X>/ across all 6 NSS/RVS tables (zero truncation, zero row-group skipping!)
        for tbl_name, base_pref in DR4_SECTOR_TABLES.items():
            sub_dirs, top_files = list_s3_prefix_all(base_pref + reg_only)
            keys = [k for k, _ in top_files if k.endswith(".parquet")]
            for sd in sub_dirs:
                _, sfiles = list_s3_prefix_all(sd)
                keys.extend(k for k, _ in sfiles if k.endswith(".parquet"))
            keys = sorted(set(keys))
            max_files_seen[tbl_name] = max(max_files_seen[tbl_name], len(keys))
            matches, n_files, n_rows = _strict_scan_parquet_keys(keys, id_set)
            for m in members:
                sid_i = int(m["source_id"])
                audit_by_sid[m["source_id"]]["sector"] = m["sector"]
                audit_by_sid[m["source_id"]]["tables"][tbl_name] = {
                    "matched": sid_i in matches,
                    "match_info": matches.get(sid_i),
                    "files_scanned": n_files,
                    "rows_in_partition": n_rows,
                }
        print(f"  [{idx_rel:2d}/{len(by_rel_dir)}] Audited {reg_only} ({len(members)} target(s), GaiaSource verified)", flush=True)
    print(f"  [PER-TARGET POSITIVE CONTROL PASS] {gaia_source_matched}/{len(cases)} targets confirmed in GaiaSource!", flush=True)

    # Print clear ground-truth summary!
    print("\n=== EXHAUSTIVE DR4 AUDIT GROUND TRUTH ===")
    print("Max Parquet files per partition:", max_files_seen)
    n_tbo, n_tbo_supp, n_mult, n_mult_supp, n_acc, n_rvs = 0, 0, 0, 0, 0, 0
    for c in cases:
        sid = str(c["source_id"])
        rec = audit_by_sid[sid]
        t = rec["tables"]
        m_tbo = t["NssTwoBodyOrbit"]["matched"]
        m_sup = t["NssTwoBodyOrbitSupp"]["matched"]
        m_mul = t["NssMultipleOrbits"]["matched"]
        m_msp = t["NssMultipleOrbitsSupp"]["matched"]
        m_acc = t["NssAccelerationAstro"]["matched"]
        m_rvs = t["RvsTwoBodyOrbit"]["matched"]
        n_tbo += int(m_tbo)
        n_tbo_supp += int(m_sup)
        n_mult += int(m_mul)
        n_mult_supp += int(m_msp)
        n_acc += int(m_acc)
        n_rvs += int(m_rvs)
        flags = []
        if m_tbo:
            flags.append(f"IN_NssTwoBodyOrbit({t['NssTwoBodyOrbit']['match_info']})")
        if m_sup:
            flags.append(f"IN_NssTwoBodyOrbitSupp({t['NssTwoBodyOrbitSupp']['match_info']})")
        if m_mul:
            flags.append("IN_NssMultipleOrbits")
        if m_msp:
            flags.append("IN_NssMultipleOrbitsSupp")
        if m_acc:
            flags.append("NssAccelerationAstro")
        if m_rvs:
            flags.append("RvsTwoBodyOrbit(SB1)")
        if not flags:
            flags.append("NONE_ALL_DR4_NSS_AND_RVS")
        print(f"  {c['case_id']} | {sid:19s} | {c['evidence_tier']:15s} | {', '.join(flags)}")

    print(
        f"\nTOTALS across {len(cases)} targets: "
        f"NssTwoBodyOrbit={n_tbo}, NssTwoBodyOrbitSupp={n_tbo_supp}, "
        f"NssMultipleOrbits={n_mult}, NssMultipleOrbitsSupp={n_mult_supp}, "
        f"NssAccelerationAstro={n_acc}, RvsTwoBodyOrbit(SB1)={n_rvs}"
    )
    out_path = out_dir / "dr4_exhaustive_audit.json"
    out_path.write_text(
        json.dumps(
            {
                "tap_check": tap_res,
                "max_files_per_partition": max_files_seen,
                "positive_control_id": ctrl_id,
                "totals": {
                    "n_targets": len(cases),
                    "NssTwoBodyOrbit": n_tbo,
                    "NssTwoBodyOrbitSupp": n_tbo_supp,
                    "NssMultipleOrbits": n_mult,
                    "NssMultipleOrbitsSupp": n_mult_supp,
                    "NssAccelerationAstro": n_acc,
                    "RvsTwoBodyOrbit": n_rvs,
                },
                "targets": audit_by_sid,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved exhaustive audit to {out_path}")


if __name__ == "__main__":
    main()
