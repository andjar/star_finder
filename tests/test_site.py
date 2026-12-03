"""Automated validation for the Star Finder GitHub Pages static site.

Verifies:
  - site/build.py builds cleanly into site/_site/
  - All 23 non-rejected cases get individual case pages
  - Zero broken relative internal links or missing local figure assets
  - Transparent Google Neon AI disclosure present on homepage and methodology
  - Zero institutional affiliation leaks (Independent Researcher only)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "site"))
import build as site_build


def test_site_build_links_assets_and_disclosures() -> None:
    out_dir = site_build.build_site()
    cases = json.loads((ROOT / "site" / "data" / "flagship_cases.json").read_text(encoding="utf-8"))
    assert len(cases) == 32
    assert sum(1 for c in cases if c.get("evidence_tier") == "dual_ast_rvs") == 23
    assert sum(1 for c in cases if c.get("evidence_tier") == "astrometry_only") == 9

    # Required top-level pages
    for rel in ("index.html", "cases/index.html", "guide/index.html", "methodology/index.html", "static/style.css", ".nojekyll"):
        assert (out_dir / rel).exists(), f"Missing generated file: {rel}"

    # Every non-rejected case must have its own case page and figures
    for c in cases:
        page = out_dir / "cases" / c["slug"] / "index.html"
        assert page.exists(), f"Missing case page: {page}"
        assert (out_dir / c["fit_figure"]).exists(), f"Missing fit figure: {c['fit_figure']}"
        assert (out_dir / c["corner_figure"]).exists(), f"Missing corner figure: {c['corner_figure']}"

    # Verify calibrated v3/v4 physical bounds, Shahaf triage, sky dossiers & benchmarks
    for c in cases:
        if c.get("evidence_tier") == "dual_ast_rvs":
            jm = c["joint_mcmc"]
            assert jm["dilution_a0_over_a1"]["median"] <= 1.0, f"Unphysical f_phot > 1 on {c['source_id']}"
            assert jm.get("posterior_probabilities") is not None, f"Missing posterior_probabilities on {c['source_id']}"
            assert c.get("sky_figure") and (out_dir / c["sky_figure"]).exists(), f"Missing 2D sky dossier figure on {c['source_id']}"
            assert (c.get("v4_anti_impostor") or {}).get("shahaf") is not None, f"Missing Shahaf triage on {c['source_id']}"
    assert (out_dir / "figures" / "dr4_official_orbit_benchmark.png").exists()
    assert (out_dir / "figures" / "injection_recovery_calibration.png").exists()

    # Verify all relative href/src links inside every generated HTML page resolve on disk
    html_files = list(out_dir.rglob("*.html"))
    assert len(html_files) == len(cases) + 4
    for hf in html_files:
        txt = hf.read_text(encoding="utf-8")
        # Privacy check: never leak institutional affiliation
        assert not re.search(r"\bNTNU\b", txt, flags=re.IGNORECASE), f"Unexpected institutional mention in {hf}"
        # Tone / hygiene checks: zero hype claims or leftover placeholders
        assert "verified-novel" not in txt.lower(), f"Hype wording 'verified-novel' leaked into {hf}"
        assert "ZENODO_DOI_PLACEHOLDER" not in txt, f"Placeholder leaked into {hf}"
        # Every page footer declares Google Neon and Transit Trials site inspiration transparently
        assert "Google Neon" in txt, f"Missing Google Neon disclosure in {hf}"
        assert "https://derek.io/transit-trials/" in txt, f"Missing Transit Trials attribution in {hf}"

        for attr, target in re.findall(r'(href|src)="([^"]+)"', txt):
            if target.startswith(("http://", "https://", "mailto:", "#", "javascript:")):
                continue
            clean = target.split("#", 1)[0].split("?", 1)[0]
            if not clean:
                continue
            resolved = (hf.parent / clean).resolve()
            assert resolved.exists(), f"Broken {attr}='{target}' in {hf.relative_to(out_dir)}"
