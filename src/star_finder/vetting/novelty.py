"""Gate 5: External archival novelty, preprint & binary cross-match (NEA, TESS TOI, SIMBAD, VizieR, arXiv)."""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Protocol

from star_finder.schemas import (
    ArchivalCrossMatch,
    GateResult,
    ModelComparison,
    NoveltyStatus,
    SourceMetadata,
)

# SIMBAD object types indicating a known stellar binary / multiple star system
BINARY_SIMBAD_OTYPES: tuple[str, ...] = (
    "SB*",
    "EB*",
    "**",
    "Al*",
    "bL*",
    "WU*",
    "El*",
    "RS*",
    "BY*",
    "CV*",
    "Sy*",
    "XB*",
    "HMX",
    "LMX",
)

# Keywords in recent arXiv titles/abstracts indicating an existing companion/discovery claim
_COMPANION_KEYWORDS: tuple[str, ...] = (
    "planet",
    "exoplanet",
    "black hole",
    "neutron star",
    "brown dwarf",
    "companion",
    "astrometric orbit",
    "gaia dr4",
    "gaia bh",
    "gaia ns",
)


def build_manual_check_links(source_id: str, ra_deg: float, dec_deg: float, simbad_main_id: str | None = None) -> dict[str, str]:
    """Generate one-click external verification URLs for rapid 10-second human sanity checks."""
    q_id = urllib.parse.quote_plus(simbad_main_id or source_id)
    q_sid = urllib.parse.quote_plus(source_id)
    coord_q = urllib.parse.quote_plus(f"{ra_deg:.5f} {dec_deg:+.5f}")
    return {
        "SIMBAD": f"https://simbad.harvard.edu/simbad/sim-coo?Coord={coord_q}&Radius=20&Radius.unit=arcsec",
        "arXiv": f"https://arxiv.org/search/?query={q_id}&searchtype=all&source=header",
        "NASA_ADS": f"https://ui.adsabs.harvard.edu/search/q={q_id}",
        "ExoFOP_TESS": f"https://exofop.ipac.caltech.edu/tess/gototicid.php?target={q_id}",
        "Gaia_Archive": f"https://gea.esac.esa.int/archive/?source_id={q_sid}",
    }


def _safe_search_radius_arcsec(metadata: SourceMetadata, base_radius_arcsec: float = 15.0) -> float:
    """Scale cone radius for nearby high-proper-motion stars (parallax > 20 mas can drift 10-30\" since J2000)."""
    # Heuristic upper bound on proper motion drift over ~20 yr baseline if pm isn't explicitly passed
    if metadata.parallax_mas >= 40.0:
        return max(base_radius_arcsec, 30.0)
    if metadata.parallax_mas >= 20.0:
        return max(base_radius_arcsec, 20.0)
    return base_radius_arcsec


class ArchiveBackend(Protocol):
    """Protocol for external archival lookups (enables deterministic offline unit testing)."""

    def query_exoplanet_archive(self, ra_deg: float, dec_deg: float, radius_arcsec: float) -> list[dict[str, Any]]: ...

    def query_tess_tois(self, ra_deg: float, dec_deg: float, radius_arcsec: float) -> list[dict[str, Any]]: ...

    def query_simbad(
        self, source_id: str, ra_deg: float, dec_deg: float, radius_arcsec: float
    ) -> dict[str, Any] | None: ...

    def query_vizier_catalogs(
        self, ra_deg: float, dec_deg: float, radius_arcsec: float
    ) -> tuple[list[str], list[str]]: ...

    def query_arxiv_preprints(self, identifiers: list[str]) -> list[dict[str, Any]]: ...


class LiveAstroqueryBackend:
    """Rate-limited live archive backend wrapping astroquery (NEA, TOI, SIMBAD, VizieR) + arXiv API."""

    def __init__(self, min_interval_s: float = 0.40) -> None:
        self.min_interval_s = min_interval_s
        self._last_call = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_call
        if elapsed < self.min_interval_s:
            time.sleep(self.min_interval_s - elapsed)
        self._last_call = time.monotonic()

    def query_exoplanet_archive(self, ra_deg: float, dec_deg: float, radius_arcsec: float) -> list[dict[str, Any]]:
        self._throttle()
        from astropy import units as u
        from astropy.coordinates import SkyCoord
        from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive

        coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
        tbl = NasaExoplanetArchive.query_region(
            table="pscomppars",
            coordinates=coord,
            radius=radius_arcsec * u.arcsec,
            select="pl_name,hostname,pl_orbper,discoverymethod,disc_year",
        )
        if tbl is None or len(tbl) == 0:
            return []
        rows: list[dict[str, Any]] = []
        for row in tbl:
            p_val = row["pl_orbper"]
            rows.append(
                {
                    "pl_name": str(row["pl_name"]),
                    "hostname": str(row["hostname"]),
                    "period_days": None if (p_val is None or str(p_val) == "--") else float(p_val),
                    "discovery_method": str(row["discoverymethod"]),
                    "disc_year": None if str(row["disc_year"]) == "--" else int(row["disc_year"]),
                }
            )
        return rows

    def query_tess_tois(self, ra_deg: float, dec_deg: float, radius_arcsec: float) -> list[dict[str, Any]]:
        self._throttle()
        from astropy import units as u
        from astropy.coordinates import SkyCoord
        from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive

        coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
        tbl = NasaExoplanetArchive.query_region(
            table="toi",
            coordinates=coord,
            radius=radius_arcsec * u.arcsec,
            select="toi,tid,tfopwg_disp,pl_orbper",
        )
        if tbl is None or len(tbl) == 0:
            return []
        rows: list[dict[str, Any]] = []
        for row in tbl:
            p_val = row["pl_orbper"]
            rows.append(
                {
                    "toi": str(row["toi"]),
                    "tic_id": str(row["tid"]),
                    "disposition": str(row["tfopwg_disp"]),
                    "period_days": None if (p_val is None or str(p_val) == "--") else float(p_val),
                }
            )
        return rows

    def query_simbad(
        self, source_id: str, ra_deg: float, dec_deg: float, radius_arcsec: float
    ) -> dict[str, Any] | None:
        self._throttle()
        from astropy import units as u
        from astropy.coordinates import SkyCoord
        from astroquery.simbad import Simbad

        sim = Simbad()
        sim.add_votable_fields("otype", "otypes", "ids", "bibcodelist")

        # 1. Exact Gaia identifier lookup first (completely immune to proper-motion drift!)
        tbl = None
        if source_id.isdigit():
            try:
                tbl = sim.query_object(f"Gaia DR3 {source_id}")
            except Exception:
                tbl = None

        # 2. Fallback to PM-safe cone search
        if tbl is None or len(tbl) == 0:
            coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
            tbl = sim.query_region(coord, radius=radius_arcsec * u.arcsec)

        if tbl is None or len(tbl) == 0:
            return None

        row = tbl[0]
        cols = {c.lower(): c for c in tbl.colnames}
        main_id = str(row[cols.get("main_id", tbl.colnames[0])]).strip()
        otype = str(row[cols["otype"]]).strip() if "otype" in cols else ""
        otypes_all = str(row[cols["otypes"]]).strip() if "otypes" in cols else otype
        ids_raw = str(row[cols["ids"]]) if "ids" in cols else ""
        aliases = [a.strip() for a in ids_raw.split("|") if a.strip() and a.strip() != "--"][:20]
        bibs_raw = str(row[cols["bibcodelist"]]) if "bibcodelist" in cols else ""
        bib_count = len([b for b in bibs_raw.split("|") if b.strip()]) if bibs_raw and bibs_raw != "--" else 0
        return {
            "main_id": main_id,
            "otype": otype,
            "otypes": otypes_all,
            "aliases": aliases,
            "bibcode_count": bib_count,
        }

    def query_vizier_catalogs(
        self, ra_deg: float, dec_deg: float, radius_arcsec: float
    ) -> tuple[list[str], list[str]]:
        """Return (known_binary_catalogs, prior_acceleration_catalogs)."""
        self._throttle()
        from astropy import units as u
        from astropy.coordinates import SkyCoord
        from astroquery.vizier import Vizier

        coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
        viz = Vizier(row_limit=5)
        binary_cats = {
            "B/wds/wds": "WDS",
            "B/sb9/main": "SB9",
            "I/357/tbooc": "Gaia_DR3_NSS",
        }
        accel_cats = {
            "J/A+A/657/A7/tablea1": "Kervella2022_PMa",
            "J/ApJS/254/42/hgca": "Brandt2021_HGCA",
        }
        all_keys = list(binary_cats.keys()) + list(accel_cats.keys())
        result = viz.query_region(coord, radius=radius_arcsec * u.arcsec, catalog=all_keys)
        bin_hits: list[str] = []
        acc_hits: list[str] = []
        if result is None:
            return bin_hits, acc_hits
        for k, label in binary_cats.items():
            if k in result.keys() and len(result[k]) > 0:
                bin_hits.append(label)
        for k, label in accel_cats.items():
            if k in result.keys() and len(result[k]) > 0:
                acc_hits.append(label)
        return bin_hits, acc_hits

    def query_arxiv_preprints(self, identifiers: list[str]) -> list[dict[str, Any]]:
        """Query live arXiv API (export.arxiv.org) for preprints mentioning the Gaia ID or SIMBAD main ID."""
        hits: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        ns = {"atom": "http://www.w3.org/2005/Atom"}

        for ident in identifiers[:2]:
            clean = ident.strip()
            if len(clean) < 5:
                continue
            self._throttle()
            query = urllib.parse.quote(f'all:"{clean}" AND cat:astro-ph*')
            url = f"https://export.arxiv.org/api/query?search_query={query}&sortBy=submittedDate&sortOrder=descending&max_results=5"
            req = urllib.request.Request(url, headers={"User-Agent": "star_finder/0.1 (Gaia DR4 novelty check)"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                xml_bytes = resp.read()
            root = ET.fromstring(xml_bytes)
            for entry in root.findall("atom:entry", ns):
                link = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
                if not link or link in seen_urls:
                    continue
                seen_urls.add(link)
                title = " ".join((entry.findtext("atom:title", default="", namespaces=ns) or "").split())
                summary = " ".join((entry.findtext("atom:summary", default="", namespaces=ns) or "").split())
                published = (entry.findtext("atom:published", default="", namespaces=ns) or "")[:10]
                text_lc = f"{title} {summary}".lower()
                is_companion_paper = any(kw in text_lc for kw in _COMPANION_KEYWORDS)
                hits.append(
                    {
                        "matched_id": clean,
                        "title": title,
                        "published": published,
                        "url": link,
                        "is_companion_paper": is_companion_paper,
                    }
                )
        return hits


class OfflineNullBackend:
    """Offline dry-run backend returning clean empty archive responses (no network calls)."""

    def query_exoplanet_archive(self, ra_deg: float, dec_deg: float, radius_arcsec: float) -> list[dict[str, Any]]:
        return []

    def query_tess_tois(self, ra_deg: float, dec_deg: float, radius_arcsec: float) -> list[dict[str, Any]]:
        return []

    def query_simbad(
        self, source_id: str, ra_deg: float, dec_deg: float, radius_arcsec: float
    ) -> dict[str, Any] | None:
        return None

    def query_vizier_catalogs(
        self, ra_deg: float, dec_deg: float, radius_arcsec: float
    ) -> tuple[list[str], list[str]]:
        return [], []

    def query_arxiv_preprints(self, identifiers: list[str]) -> list[dict[str, Any]]:
        return []


def evaluate_novelty_gate(
    metadata: SourceMetadata,
    comparison: ModelComparison,
    backend: ArchiveBackend | None = None,
    cache_dir: str | Path | None = None,
    search_radius_arcsec: float = 15.0,
    period_match_tol_frac: float = 0.25,
) -> tuple[GateResult, ArchivalCrossMatch]:
    """Run Gate 5 archival & preprint cross-match on a surviving finalist to verify true novelty."""
    cache_file = Path(cache_dir) / f"{metadata.source_id}_novelty.json" if cache_dir is not None else None
    if cache_file is not None and cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        cross = ArchivalCrossMatch.model_validate(cached)
        return _crossmatch_to_gate(cross), cross

    b = backend or LiveAstroqueryBackend()
    notes: list[str] = []
    radius = _safe_search_radius_arcsec(metadata, base_radius_arcsec=search_radius_arcsec)

    try:
        known_planets = b.query_exoplanet_archive(metadata.ra_deg, metadata.dec_deg, radius)
    except Exception as exc:
        known_planets = []
        notes.append(f"Exoplanet Archive lookup error: {exc}")

    try:
        tess_tois = b.query_tess_tois(metadata.ra_deg, metadata.dec_deg, radius)
    except Exception as exc:
        tess_tois = []
        notes.append(f"TESS TOI lookup error: {exc}")

    try:
        simbad_info = b.query_simbad(metadata.source_id, metadata.ra_deg, metadata.dec_deg, radius)
    except Exception as exc:
        simbad_info = None
        notes.append(f"SIMBAD lookup error: {exc}")

    try:
        vizier_bins, prior_accels = b.query_vizier_catalogs(metadata.ra_deg, metadata.dec_deg, radius)
    except Exception as exc:
        vizier_bins, prior_accels = [], []
        notes.append(f"VizieR lookup error: {exc}")

    sim_id = simbad_info.get("main_id") if simbad_info else None
    sim_otype = simbad_info.get("otype") if simbad_info else None
    sim_otypes_str = simbad_info.get("otypes", sim_otype or "") if simbad_info else ""
    sim_aliases = list(simbad_info.get("aliases", [])) if simbad_info else []
    sim_bibs = int(simbad_info.get("bibcode_count", 0)) if simbad_info else 0

    # Query arXiv using Gaia source_id AND SIMBAD main ID to catch same-week preprints!
    arxiv_ids: list[str] = []
    if metadata.source_id.isdigit() or metadata.source_id.startswith("Gaia"):
        arxiv_ids.append(metadata.source_id)
    if sim_id and sim_id not in arxiv_ids:
        arxiv_ids.append(sim_id)
    try:
        arxiv_hits = b.query_arxiv_preprints(arxiv_ids) if arxiv_ids else []
    except Exception as exc:
        arxiv_hits = []
        notes.append(f"arXiv lookup error: {exc}")

    binary_flags = list(vizier_bins)
    if sim_otypes_str:
        tokens = [t.strip() for t in sim_otypes_str.replace(",", "|").split("|") if t.strip()]
        for tok in tokens:
            if any(tok.startswith(btype) for btype in BINARY_SIMBAD_OTYPES):
                binary_flags.append(f"SIMBAD:{tok}")

    if prior_accels:
        notes.append(f"Prior Hipparcos-Gaia proper-motion anomaly noted ({', '.join(prior_accels)}); cite if publishing orbit.")
    if tess_tois:
        notes.append(f"TESS TOI candidate(s) on host: {[t.get('toi') for t in tess_tois]}.")

    # Check for recent (2025-2026) companion/discovery preprints on arXiv
    recent_companion_preprints = [
        h for h in arxiv_hits if h.get("is_companion_paper") and str(h.get("published", ""))[:4] >= "2025"
    ]

    active_model = (
        comparison.h2_kepler
        if (comparison.h2_kepler is not None and (comparison.delta_bic_h2_vs_h1 or 0.0) >= 15.0)
        else comparison.h1_kepler
    )
    fitted_periods = [c.period_days for c in active_model.components]

    if binary_flags:
        status = NoveltyStatus.KNOWN_BINARY_VETO
        notes.append(f"Matched known binary/multiple catalog(s): {', '.join(sorted(set(binary_flags)))}")
    elif recent_companion_preprints:
        status = NoveltyStatus.RECENT_PREPRINT_FOUND
        notes.append(
            f"Recent arXiv companion preprint found ({recent_companion_preprints[0]['published']}): "
            f"{recent_companion_preprints[0]['title']}"
        )
    elif known_planets:
        known_periods = [p["period_days"] for p in known_planets if p.get("period_days") is not None]
        any_new_period = any(
            not any(abs(fp - kp) / max(kp, 1e-6) <= period_match_tol_frac for kp in known_periods)
            for fp in fitted_periods
        )
        if any_new_period:
            status = NoveltyStatus.NEW_COMPANION_IN_KNOWN_SYSTEM
            notes.append(
                f"Host has {len(known_planets)} known planet(s), but candidate period(s) {fitted_periods} differ by >{int(100*period_match_tol_frac)}%"
            )
        else:
            status = NoveltyStatus.KNOWN_PLANET_RECOVERY
            notes.append(f"Matches known planet(s) in NASA Exoplanet Archive: {[p['pl_name'] for p in known_planets]}")
    else:
        status = NoveltyStatus.NOVEL_CANDIDATE
        notes.append("No matching planet in NEA, no recent arXiv companion preprint, and no binary flag in SIMBAD/VizieR")

    cross = ArchivalCrossMatch(
        source_id=metadata.source_id,
        novelty_status=status,
        simbad_main_id=sim_id,
        simbad_otype=sim_otype,
        simbad_aliases=sim_aliases,
        simbad_bibcode_count=sim_bibs,
        known_planets=known_planets,
        tess_tois=tess_tois,
        known_binary_catalogs=sorted(set(binary_flags)),
        prior_accelerations=sorted(set(prior_accels)),
        arxiv_hits=arxiv_hits,
        manual_check_links=build_manual_check_links(metadata.source_id, metadata.ra_deg, metadata.dec_deg, sim_id),
        notes=notes,
    )

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(cross.model_dump(), indent=2), encoding="utf-8")

    return _crossmatch_to_gate(cross), cross


def _crossmatch_to_gate(cross: ArchivalCrossMatch) -> GateResult:
    passed = cross.novelty_status in (
        NoveltyStatus.NOVEL_CANDIDATE,
        NoveltyStatus.NEW_COMPANION_IN_KNOWN_SYSTEM,
    )
    reasons: list[str] = []
    if cross.novelty_status == NoveltyStatus.KNOWN_BINARY_VETO:
        reasons.append(f"Known binary in archival catalogs: {', '.join(cross.known_binary_catalogs)}")
    elif cross.novelty_status == NoveltyStatus.KNOWN_PLANET_RECOVERY:
        names = [p.get("pl_name", "?") for p in cross.known_planets]
        reasons.append(f"Already-confirmed planet recovery ({', '.join(names)}); not a novel discovery")
    elif cross.novelty_status == NoveltyStatus.RECENT_PREPRINT_FOUND:
        top = cross.arxiv_hits[0] if cross.arxiv_hits else {}
        reasons.append(
            f"Recent arXiv preprint conflict ({top.get('published', '?')}): {top.get('title', 'check arXiv')}"
        )

    return GateResult(
        gate_name="Gate5_Archival_Novelty",
        passed=passed,
        severity="HARD",
        metrics={
            "novelty_status": cross.novelty_status.value,
            "simbad_main_id": cross.simbad_main_id,
            "simbad_otype": cross.simbad_otype,
            "simbad_bibcode_count": cross.simbad_bibcode_count,
            "n_known_planets": len(cross.known_planets),
            "n_tess_tois": len(cross.tess_tois),
            "n_arxiv_hits": len(cross.arxiv_hits),
            "prior_accelerations": cross.prior_accelerations,
            "known_binary_catalogs": cross.known_binary_catalogs,
        },
        reasons=reasons,
    )
