"""Zero-disk HTTP Range Parquet streamer for ESA's official Gaia DR4 CDN (cdn.gea.esac.esa.int)."""

from __future__ import annotations

import io
import math
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from star_finder.io.host_mass import estimate_host_mass_from_gaia
from star_finder.physics.kepler import JULIAN_YEAR_S
from star_finder.schemas import EpochData, SourceMetadata

CDN_BASE = "https://cdn.gea.esac.esa.int/"
S3_LIST_BASE = "https://gaia-dr4.eu-1.cdn77-storage.com/"

_HTTP_SESSION = requests.Session()
_HTTP_SESSION.headers.update({"User-Agent": "star_finder/0.1"})


class HttpRangeFile(io.RawIOBase):
    """Keep-alive, retry-hardened seekable HTTP Range reader for pyarrow.parquet.ParquetFile."""

    def __init__(self, url: str, timeout: int = 35, max_retries: int = 4) -> None:
        self.url = url
        self.timeout = timeout
        self.max_retries = max_retries
        self.size = self._head_size()
        self.pos = 0
        self.bytes_fetched = 0

    def _head_size(self) -> int:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                r = _HTTP_SESSION.head(self.url, timeout=self.timeout)
                r.raise_for_status()
                return int(r.headers["Content-Length"])
            except Exception as exc:
                last_err = exc
                time.sleep(0.5 * (2**attempt))
        raise RuntimeError(f"HEAD failed for {self.url}: {last_err}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                r = _HTTP_SESSION.get(
                    self.url,
                    headers={"Range": f"bytes={self.pos}-{end}"},
                    timeout=self.timeout,
                )
                r.raise_for_status()
                data = r.content
                self.pos += len(data)
                self.bytes_fetched += len(data)
                return data
            except Exception as exc:
                last_err = exc
                time.sleep(0.5 * (2**attempt))
        raise RuntimeError(f"Range GET failed for {self.url} [{self.pos}-{end}]: {last_err}")


def list_s3_prefix(prefix: str, max_keys: int = 100) -> tuple[list[str], list[tuple[str, int]]]:
    """List subdirectories and files under a Gaia DR4 CDN S3 prefix (with 429/503 backoff)."""
    url = f"{S3_LIST_BASE}?delimiter=/&max-keys={max_keys}&prefix={prefix}"
    last_err: Exception | None = None
    r = None
    for attempt in range(7):
        try:
            r = _HTTP_SESSION.get(url, timeout=25)
            if r.status_code in (429, 500, 502, 503, 504):
                retry_after = r.headers.get("Retry-After")
                wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else min(45.0, 2.5 * (2**attempt))
                last_err = RuntimeError(f"HTTP {r.status_code} for {url}")
                time.sleep(wait_s)
                continue
            r.raise_for_status()
            break
        except Exception as exc:
            last_err = exc
            time.sleep(min(30.0, 1.5 * (2**attempt)))
    else:
        raise RuntimeError(f"S3 list failed for {prefix}: {last_err}")
    assert r is not None
    root = ET.fromstring(r.content)
    ns = {"s3": root.tag.split("}")[0].strip("{")} if "}" in root.tag else {}
    p_tag = "s3:CommonPrefixes" if ns else "CommonPrefixes"
    pref_tag = "s3:Prefix" if ns else "Prefix"
    c_tag = "s3:Contents" if ns else "Contents"
    k_tag = "s3:Key" if ns else "Key"
    sz_tag = "s3:Size" if ns else "Size"
    dirs = [el.findtext(pref_tag, "", ns) for el in root.findall(p_tag, ns)]
    files = [(el.findtext(k_tag, "", ns), int(el.findtext(sz_tag, "0", ns))) for el in root.findall(c_tag, ns)]
    return dirs, files


def list_s3_prefix_all(prefix: str) -> tuple[list[str], list[tuple[str, int]]]:
    """Exhaustively paginate an S3 prefix until IsTruncated is false (zero truncation)."""
    all_dirs: list[str] = []
    all_files: list[tuple[str, int]] = []
    marker: str | None = None
    while True:
        url = f"{S3_LIST_BASE}?delimiter=/&max-keys=1000&prefix={prefix}"
        if marker:
            url += f"&marker={marker}"
        last_err: Exception | None = None
        r = None
        for attempt in range(7):
            try:
                r = _HTTP_SESSION.get(url, timeout=25)
                if r.status_code in (429, 500, 502, 503, 504):
                    retry_after = r.headers.get("Retry-After")
                    wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else min(45.0, 2.5 * (2**attempt))
                    last_err = RuntimeError(f"HTTP {r.status_code} for {url}")
                    time.sleep(wait_s)
                    continue
                r.raise_for_status()
                break
            except Exception as exc:
                last_err = exc
                time.sleep(min(30.0, 1.5 * (2**attempt)))
        else:
            raise RuntimeError(f"Exhaustive S3 list failed for {prefix}: {last_err}")
        assert r is not None
        root = ET.fromstring(r.content)
        ns = {"s3": root.tag.split("}")[0].strip("{")} if "}" in root.tag else {}
        p_tag = "s3:CommonPrefixes" if ns else "CommonPrefixes"
        pref_tag = "s3:Prefix" if ns else "Prefix"
        c_tag = "s3:Contents" if ns else "Contents"
        k_tag = "s3:Key" if ns else "Key"
        sz_tag = "s3:Size" if ns else "Size"
        tr_tag = "s3:IsTruncated" if ns else "IsTruncated"
        nm_tag = "s3:NextMarker" if ns else "NextMarker"

        dirs = [el.findtext(pref_tag, "", ns) for el in root.findall(p_tag, ns)]
        files = [(el.findtext(k_tag, "", ns), int(el.findtext(sz_tag, "0", ns))) for el in root.findall(c_tag, ns)]
        all_dirs.extend(dirs)
        all_files.extend(files)

        is_trunc = (root.findtext(tr_tag, "false", ns) or "false").lower() == "true"
        if not is_trunc:
            break
        next_marker = root.findtext(nm_tag, "", ns)
        if next_marker:
            marker = next_marker
        elif files:
            marker = files[-1][0]
        elif dirs:
            marker = dirs[-1]
        else:
            break
    return all_dirs, all_files


def read_remote_parquet(
    key: str,
    columns: list[str] | None = None,
    row_groups: list[int] | None = None,
) -> tuple[pd.DataFrame, float]:
    """Stream selected columns/row-groups of a Gaia DR4 Parquet file straight into RAM. Returns (df, mb_fetched)."""
    hf = HttpRangeFile(CDN_BASE + key)
    pf = pq.ParquetFile(hf)
    if row_groups is None:
        tbl = pf.read(columns=columns, use_threads=False)
    else:
        valid_rgs = [rg for rg in row_groups if rg < pf.num_row_groups]
        tbl = pf.read_row_groups(valid_rgs, columns=columns, use_threads=False)
    return tbl.to_pandas(), hf.bytes_fetched / 1e6


def discover_golden_sample_sectors(max_sectors: int = 5) -> list[dict[str, Any]]:
    """Discover aligned sector bundles: 1 GaiaSource/NSS/Spurious file + all GoldenSample epoch sub-files per sector."""
    sectors_out: list[dict[str, Any]] = []
    regions, _ = list_s3_prefix("Gaia/gdr4/Golden_sample/EpochAstrometryGoldenSample/data/", max_keys=40)
    for reg_pref in regions:
        sec_dirs, _ = list_s3_prefix(reg_pref, max_keys=20)
        for sec_pref in sec_dirs:
            _, ep_files = list_s3_prefix(sec_pref, max_keys=50)
            ep_keys = sorted(k for k, _ in ep_files if k.endswith(".parquet"))
            if not ep_keys:
                continue
            rel_dir = sec_pref.replace("Gaia/gdr4/Golden_sample/EpochAstrometryGoldenSample/data/", "")
            _, gs_files = list_s3_prefix(f"Gaia/gdr4/GaiaSource/data/{rel_dir}", max_keys=20)
            _, sp_files = list_s3_prefix(f"Gaia/gdr4/SpuriousSignal/data/{rel_dir}", max_keys=20)
            _, tbo_files = list_s3_prefix(f"Gaia/gdr4/Non-single_stars/NssTwoBodyOrbit/data/{rel_dir}", max_keys=20)
            _, acc_files = list_s3_prefix(f"Gaia/gdr4/Non-single_stars/NssAccelerationAstro/data/{rel_dir}", max_keys=20)

            sectors_out.append(
                {
                    "id": rel_dir.strip("/").replace("/", "_"),
                    "epoch_keys": ep_keys,
                    "gaia_source_keys": sorted(k for k, _ in gs_files if k.endswith(".parquet")),
                    "spurious_keys": sorted(k for k, _ in sp_files if k.endswith(".parquet")),
                    "nss_tbo_keys": sorted(k for k, _ in tbo_files if k.endswith(".parquet")),
                    "nss_acc_keys": sorted(k for k, _ in acc_files if k.endswith(".parquet")),
                }
            )
            if len(sectors_out) >= max_sectors:
                return sectors_out
    return sectors_out


def stream_sector_candidates(
    sector: dict[str, Any],
    esa_exo_ids: set[int],
    esa_bh_ids: set[int],
    min_parallax_mas: float = 2.0,
    min_ruwe: float = 1.15,
    max_ruwe: float = 15.0,
    max_epoch_files: int = 10,
    max_targets: int = 200,
) -> CdnCandidateBatch:
    """Load sector metadata once, pre-filter clean non-NSS wobblers, and stream matching GoldenSample transits."""
    total_mb = 0.0

    # 1. Load ESA NSS exclusion/acceleration sets for the whole sector (~3 MB)
    nss_tbo_ids: set[int] = set()
    nss_acc_ids: set[int] = set()
    for k in sector["nss_tbo_keys"]:
        try:
            df, mb = read_remote_parquet(k, columns=["source_id"])
            total_mb += mb
            nss_tbo_ids.update(df["source_id"].astype("int64"))
        except Exception:
            pass
    for k in sector["nss_acc_keys"]:
        try:
            df, mb = read_remote_parquet(k, columns=["source_id"])
            total_mb += mb
            nss_acc_ids.update(df["source_id"].astype("int64"))
        except Exception:
            pass

    # 2. Load GaiaSource for this sector (selected columns only) & pre-filter ALL clean non-TBO wobblers!
    gs_cols = [
        "source_id", "ra", "dec", "parallax", "parallax_error", "parallax_over_error",
        "phot_g_mean_mag", "bp_rp", "ruwe", "visibility_periods_used",
        "ipd_frac_multi_peak", "ipd_gof_harmonic_amplitude", "unreliable_astrometry",
        "blended", "rv_nb_transits", "rv_assumed_sb2", "fraction_double_lined", "vbroad",
    ]
    gs_frames: list[pd.DataFrame] = []
    for k in sector["gaia_source_keys"]:
        df, mb = read_remote_parquet(k, columns=gs_cols)
        total_mb += mb
        gs_frames.append(df)
    gs = pd.concat(gs_frames, ignore_index=True)
    known_exclude = nss_tbo_ids | esa_exo_ids | esa_bh_ids

    sb2_series = gs["rv_assumed_sb2"].map(lambda v: bool(v) if pd.notna(v) else False)
    mask = (
        (~gs["source_id"].isin(known_exclude))
        & (gs["unreliable_astrometry"] != True)  # noqa: E712
        & (gs["blended"] != True)  # noqa: E712
        & (gs["parallax"] >= min_parallax_mas)
        & (gs["parallax_over_error"] >= 15.0)
        & (gs["visibility_periods_used"] >= 14)
        & (gs["ipd_frac_multi_peak"].fillna(0.0) < 8.0)
        & (gs["ipd_gof_harmonic_amplitude"].fillna(0.0) < 0.10)
        & (~sb2_series)
        & (gs["fraction_double_lined"].fillna(0.0) < 0.05)
        & (
            ((gs["ruwe"] >= min_ruwe) & (gs["ruwe"] <= max_ruwe))
            | (gs["source_id"].isin(nss_acc_ids))
        )
    )
    cand_gs = gs[mask].copy()
    cand_gs["is_nss_acc"] = cand_gs["source_id"].isin(nss_acc_ids)
    cand_map = cand_gs.set_index("source_id")
    cand_sid_set = set(cand_map.index.astype("int64"))

    # 3. Load SpuriousSignal ONLY for candidate stars
    sp_map: dict[int, float] = {}
    for k in sector["spurious_keys"]:
        try:
            sp_df, mb = read_remote_parquet(k, columns=["source_id", "astro_scanangle_sig35"])
            total_mb += mb
            sp_sub = sp_df[sp_df["source_id"].isin(cand_sid_set)]
            sp_map.update(dict(zip(sp_sub["source_id"].astype("int64"), sp_sub["astro_scanangle_sig35"].fillna(0.0))))
        except Exception:
            pass

    # 4. Stream across GoldenSample epoch sub-files, reading ONLY row groups containing candidate source_ids!
    ep_cols = [
        "source_id", "obs_time_tcb", "obs_time_bary_corr", "scan_pos_angle",
        "parallax_factor_al", "centroid_pos_al", "centroid_pos_error_al",
        "used_by_agis_al", "multipeak", "blended",
    ]
    targets: list[tuple[EpochData, SourceMetadata]] = []
    seen_sids: set[int] = set()
    total_golden_stars = 0

    for ep_key in sector["epoch_keys"][:max_epoch_files]:
        if len(targets) >= max_targets:
            break
        hf = HttpRangeFile(CDN_BASE + ep_key)
        pf = pq.ParquetFile(hf)
        # First check which row groups actually intersect our pre-filtered candidate source_id set!
        matching_rgs: list[int] = []
        sid_col_idx = pf.schema.names.index("source_id")
        for rg_i in range(pf.num_row_groups):
            stats = pf.metadata.row_group(rg_i).column(sid_col_idx).statistics
            if stats is not None and stats.has_min_max:
                lo, hi = int(stats.min), int(stats.max)
                if any(lo <= s <= hi for s in cand_sid_set):
                    matching_rgs.append(rg_i)
            else:
                matching_rgs.append(rg_i)
        if not matching_rgs:
            total_mb += hf.bytes_fetched / 1e6
            continue

        # Read source_id column first for matching row groups (~2 MB) to verify actual overlap
        id_tbl = pf.read_row_groups(matching_rgs, columns=["source_id"], use_threads=False)
        rg_sids = set(id_tbl.column("source_id").to_pylist())
        total_golden_stars += len(rg_sids)
        hit_sids = (rg_sids & cand_sid_set) - seen_sids
        if not hit_sids:
            total_mb += hf.bytes_fetched / 1e6
            continue

        # Read full transit arrays ONLY for matching row groups that actually have candidate hits!
        tbl = pf.read_row_groups(matching_rgs, columns=ep_cols, use_threads=False)
        total_mb += hf.bytes_fetched / 1e6
        ep_df = tbl.to_pandas()
        ep_sel = ep_df[ep_df["source_id"].isin(hit_sids)]
        grouped = ep_sel.groupby("source_id")

        for sid in sorted(hit_sids):
            if len(targets) >= max_targets:
                break
            if sid not in grouped.groups:
                continue
            ep = aggregate_dr4_transits(int(sid), grouped.get_group(sid))
            if ep is None:
                continue
            row = cand_map.loc[sid]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            plx = float(row["parallax"])
            plx_err = max(0.005, float(row["parallax_error"]))
            g_mag = float(row["phot_g_mean_mag"])
            bp_rp = float(row["bp_rp"]) if pd.notna(row["bp_rp"]) else 1.5
            hm = estimate_host_mass_from_gaia(g_mag, plx, bp_rp, plx_err)
            sig35 = float(sp_map.get(int(sid), 0.0))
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
                spurious_signal_score=round(max(0.0, sig35 / 6.0), 3),
                rvs_nb_transits=int(row["rv_nb_transits"]) if pd.notna(row["rv_nb_transits"]) else 0,
                rvs_vbroad_kms=float(row["vbroad"]) if pd.notna(row["vbroad"]) else None,
                rvs_sb2_flag=False,
                nss_solution_type="NssAccelerationAstro" if bool(row["is_nss_acc"]) else None,
            )
            targets.append((ep, meta))
            seen_sids.add(int(sid))

    return CdnCandidateBatch(sector["id"], total_golden_stars, targets, round(total_mb, 2))


def load_esa_dr4_known_sets() -> tuple[set[int], set[int]]:
    """Load the official Gaia DR4 ExoplanetCandidates (9,595) & BhTwoBodyOrbit (126) source_id sets (<0.3 MB total)."""
    exo_df, _ = read_remote_parquet(
        "Gaia/gdr4/Performance_verification/GaiaExoplanetCandidates/data/GaiaExoplanetCandidates.parquet",
        columns=["source_id"],
    )
    bh_df, _ = read_remote_parquet(
        "Gaia/gdr4/Performance_verification/BhTwoBodyOrbit/data/BhTwoBodyOrbit.parquet",
        columns=["source_id"],
    )
    return set(exo_df["source_id"].astype("int64")), set(bh_df["source_id"].astype("int64"))


def aggregate_dr4_transits(
    sid: int,
    sub_df: pd.DataFrame,
    attitude_floor_mas: float = 0.04,
) -> EpochData | None:
    """Convert raw Gaia DR4 EpochAstrometry transit rows into clean FoV-averaged EpochData.

    Filters strictly to:
      - CCDs where used_by_agis_al == True
      - Transits where multipeak == False and blended == False
    Applies a realistic 0.04 mas attitude/calibration floor (validated on clean DR4 single stars).
    """
    t_list: list[float] = []
    y_list: list[float] = []
    e_list: list[float] = []
    p_list: list[float] = []
    pf_list: list[float] = []

    for _, row in sub_df.iterrows():
        if bool(row.get("multipeak", False)) or bool(row.get("blended", False)):
            continue
        used = np.asarray(row["used_by_agis_al"], dtype=bool)
        if not np.any(used):
            continue
        t_ns = np.asarray(row["obs_time_tcb"], dtype=np.float64)[used] + float(row["obs_time_bary_corr"])
        w_al = np.asarray(row["centroid_pos_al"], dtype=np.float64)[used]
        s_al = np.asarray(row["centroid_pos_error_al"], dtype=np.float64)[used]
        psi_deg = np.asarray(row["scan_pos_angle"], dtype=np.float64)[used]
        valid = np.isfinite(w_al) & np.isfinite(s_al) & (s_al > 0.0) & np.isfinite(t_ns) & np.isfinite(psi_deg)
        if not np.any(valid):
            continue
        w_al, s_al, t_ns, psi_deg = w_al[valid], s_al[valid], t_ns[valid], psi_deg[valid]
        inv_var = 1.0 / (s_al * s_al)
        w_sum = float(np.sum(inv_var))
        w_mean = float(np.sum(w_al * inv_var) / w_sum)
        s_formal = math.sqrt(1.0 / w_sum)
        # Inflate by empirical intra-transit CCD scatter if CCDs disagree beyond formal error
        if len(w_al) >= 3:
            chi2_ccd = float(np.sum(((w_al - w_mean) / s_al) ** 2)) / (len(w_al) - 1)
            s_formal *= max(1.0, math.sqrt(chi2_ccd))
        s_comb = math.hypot(s_formal, attitude_floor_mas)
        t_yr = (float(np.mean(t_ns)) * 1e-9) / JULIAN_YEAR_S - 7.5  # exact J2017.5 reference epoch
        # Circular mean of scan angle in radians
        psi_rad_arr = np.deg2rad(psi_deg)
        psi_rad = math.atan2(float(np.mean(np.sin(psi_rad_arr))), float(np.mean(np.cos(psi_rad_arr))))

        t_list.append(t_yr)
        y_list.append(w_mean)
        e_list.append(s_comb)
        p_list.append(psi_rad)
        pf_list.append(float(row["parallax_factor_al"]))

    if len(t_list) < 20:
        return None
    order = np.argsort(t_list)
    return EpochData(
        source_id=str(sid),
        obs_time_tcb_yr=[t_list[i] for i in order],
        centroid_pos_al_mas=[y_list[i] for i in order],
        centroid_pos_error_al_mas=[e_list[i] for i in order],
        scan_pos_angle_rad=[p_list[i] for i in order],
        parallax_factor_al=[pf_list[i] for i in order],
    )


@dataclass
class CdnCandidateBatch:
    """Filtered real Gaia DR4 targets ready for star_finder's 4-gate falsification harness."""

    shard_id: str
    total_golden_stars: int
    targets: list[tuple[EpochData, SourceMetadata]]
    mb_fetched: float


def stream_novel_targets_from_shard(
    shard: dict[str, str],
    esa_exo_ids: set[int],
    esa_bh_ids: set[int],
    row_group: int = 0,
    min_parallax_mas: float = 10.0,
    min_ruwe: float = 1.15,
    max_ruwe: float = 15.0,
    max_targets: int = 120,
) -> CdnCandidateBatch:
    """Stream one Gaia DR4 CDN shard row-group into RAM and extract clean targets MISSING from ESA NSS/Exo/BH!"""
    total_mb = 0.0

    # 1. Read only source_id from EpochAstrometryGoldenSample row-group first (~2 MB) to know which stars exist!
    ep_id_df, mb = read_remote_parquet(shard["epoch_key"], columns=["source_id"], row_groups=[row_group])
    total_mb += mb
    golden_sids = set(ep_id_df["source_id"].astype("int64").unique())

    # 2. Load ESA's NssTwoBodyOrbit & NssAccelerationAstro for this shard (only ~2-3 MB total!)
    nss_tbo_ids: set[int] = set()
    nss_acc_ids: set[int] = set()
    try:
        tbo_df, mb = read_remote_parquet(shard["nss_tbo_key"], columns=["source_id"])
        total_mb += mb
        nss_tbo_ids = set(tbo_df["source_id"].astype("int64"))
    except Exception:
        pass
    try:
        acc_df, mb = read_remote_parquet(shard["nss_acc_key"], columns=["source_id"])
        total_mb += mb
        nss_acc_ids = set(acc_df["source_id"].astype("int64"))
    except Exception:
        pass

    # 3. Load GaiaSource metadata for matching golden stars
    gs_cols = [
        "source_id", "ra", "dec", "parallax", "parallax_error", "parallax_over_error",
        "phot_g_mean_mag", "bp_rp", "ruwe", "visibility_periods_used",
        "ipd_frac_multi_peak", "ipd_gof_harmonic_amplitude", "unreliable_astrometry",
        "blended", "rv_nb_transits", "rv_assumed_sb2", "fraction_double_lined",
        "astrometric_excess_noise", "vbroad",
    ]
    gs_df, mb = read_remote_parquet(shard["gaia_source_key"], columns=gs_cols)
    total_mb += mb
    gs = gs_df[gs_df["source_id"].isin(golden_sids)].copy()

    # Load SpuriousSignal astro_scanangle_sig35 if available (~5 MB)
    sp_map: dict[int, float] = {}
    try:
        sp_df, mb = read_remote_parquet(shard["spurious_key"], columns=["source_id", "astro_scanangle_sig35"])
        total_mb += mb
        sp_sub = sp_df[sp_df["source_id"].isin(golden_sids)]
        sp_map = dict(zip(sp_sub["source_id"].astype("int64"), sp_sub["astro_scanangle_sig35"].fillna(0.0)))
    except Exception:
        pass

    # 4. Select HIGHEST-ODDS UNEXPLAINED targets NOT in NssTwoBodyOrbit, GaiaExoplanetCandidates, or BhTwoBodyOrbit!
    known_exclude = nss_tbo_ids | esa_exo_ids | esa_bh_ids
    mask = (
        (~gs["source_id"].isin(known_exclude))
        & (gs["unreliable_astrometry"] != True)  # noqa: E712
        & (gs["blended"] != True)  # noqa: E712
        & (gs["parallax"] >= min_parallax_mas)
        & (gs["parallax_over_error"] >= 15.0)
        & (gs["visibility_periods_used"] >= 14)
        & (gs["ipd_frac_multi_peak"].fillna(0.0) < 8.0)
        & (gs["ipd_gof_harmonic_amplitude"].fillna(0.0) < 0.10)
        & (gs["rv_assumed_sb2"].fillna(False) != True)  # noqa: E712
        & (gs["fraction_double_lined"].fillna(0.0) < 0.05)
        & (
            ((gs["ruwe"] >= min_ruwe) & (gs["ruwe"] <= max_ruwe))
            | (gs["source_id"].isin(nss_acc_ids))
        )
    )
    cand_gs = gs[mask].copy()
    # Prioritize: 1) in NssAccelerationAstro or moderate-RUWE nearby dwarfs, 2) highest parallax
    cand_gs["is_nss_acc"] = cand_gs["source_id"].isin(nss_acc_ids)
    cand_gs = cand_gs.sort_values(["is_nss_acc", "ruwe", "parallax"], ascending=[False, False, False]).head(max_targets)

    if len(cand_gs) == 0:
        return CdnCandidateBatch(shard["id"], len(golden_sids), [], round(total_mb, 2))

    # 5. Fetch the actual epoch astrometry arrays for this row-group and extract ONLY our selected candidates!
    selected_sids = set(cand_gs["source_id"].astype("int64"))
    ep_cols = [
        "source_id", "obs_time_tcb", "obs_time_bary_corr", "scan_pos_angle",
        "parallax_factor_al", "centroid_pos_al", "centroid_pos_error_al",
        "used_by_agis_al", "multipeak", "blended",
    ]
    ep_df, mb = read_remote_parquet(shard["epoch_key"], columns=ep_cols, row_groups=[row_group])
    total_mb += mb
    ep_sel = ep_df[ep_df["source_id"].isin(selected_sids)]
    grouped = ep_sel.groupby("source_id")

    targets: list[tuple[EpochData, SourceMetadata]] = []
    for _, row in cand_gs.iterrows():
        sid = int(row["source_id"])
        if sid not in grouped.groups:
            continue
        ep = aggregate_dr4_transits(sid, grouped.get_group(sid))
        if ep is None:
            continue
        plx = float(row["parallax"])
        plx_err = max(0.005, float(row["parallax_error"]))
        g_mag = float(row["phot_g_mean_mag"])
        bp_rp = float(row["bp_rp"]) if pd.notna(row["bp_rp"]) else 1.5
        hm = estimate_host_mass_from_gaia(g_mag, plx, bp_rp, plx_err)
        # Convert astro_scanangle_sig35 (>3 = bad) to our [0, 1+] spurious_signal_score scale (threshold 0.5)
        sig35 = float(sp_map.get(sid, 0.0))
        spurious_score = round(max(0.0, sig35 / 6.0), 3)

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
            spurious_signal_score=spurious_score,
            rvs_nb_transits=int(row["rv_nb_transits"]) if pd.notna(row["rv_nb_transits"]) else 0,
            rvs_vbroad_kms=float(row["vbroad"]) if pd.notna(row["vbroad"]) else None,
            rvs_sb2_flag=bool(row["rv_assumed_sb2"]) if pd.notna(row["rv_assumed_sb2"]) else False,
            nss_solution_type="NssAccelerationAstro" if bool(row["is_nss_acc"]) else None,
        )
        targets.append((ep, meta))

    return CdnCandidateBatch(shard["id"], len(golden_sids), targets, round(total_mb, 2))
