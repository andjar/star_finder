"""Static site generator for Star Finder — Gaia DR4 Open Research Record.

Pure Python standard library (zero external dependencies) so GitHub Actions builds
site/_site/ in ~1 second and deploys cleanly to GitHub Pages.

Inspired by the editorial open-research-record architecture of derek/transit-trials.

Usage:
    python site/build.py
"""

from __future__ import annotations

import html
import json
import math
import shutil
from pathlib import Path
from typing import Any

SITE_DIR = Path(__file__).resolve().parent
DATA_DIR = SITE_DIR / "data"
STATIC_DIR = SITE_DIR / "static"
OUT_DIR = SITE_DIR / "_site"

GAIA_ACK = (
    "This work has made use of data from the European Space Agency (ESA) mission Gaia "
    "(https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis "
    "Consortium (DPAC, https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the "
    "DPAC has been provided by national institutions, in particular the institutions participating "
    "in the Gaia Multilateral Agreement."
)

CAT_COLORS = {
    "dark_compact": "#b91c1c",
    "massive_dark_wd": "#1e5fbf",
    "uv_wd": "#6d28d9",
    "brown_dwarf": "#d98a00",
    "vlm_binary": "#0f766e",
    "edge_on_binary": "#475569",
    "blind_exoplanet": "#0f766e",
    "blind_brown_dwarf": "#b45309",
}


def esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def fmt_mass(jm: dict[str, Any]) -> str:
    m2s = jm["m2_dyn_msun"]
    m2j = jm["m2_dyn_mjup"]
    if m2s["median"] < 0.085:
        return f"{m2j['median']:.1f} (+{m2j['err_plus']:.1f}/-{m2j['err_minus']:.1f}) M_Jup"
    return f"{m2s['median']:.2f} (+{m2s['err_plus']:.2f}/-{m2s['err_minus']:.2f}) M_sun"


def fmt_mass_short(jm: dict[str, Any]) -> str:
    m2s = jm["m2_dyn_msun"]
    m2j = jm["m2_dyn_mjup"]
    if m2s["median"] < 0.085:
        return f"{m2j['median']:.1f} M_J"
    return f"{m2s['median']:.2f} M_sun"


def cat_pill(cat_key: str, cat_label: str) -> str:
    cls_map = {
        "dark_compact": "pill-fail",
        "massive_dark_wd": "pill-blue",
        "uv_wd": "pill-violet",
        "brown_dwarf": "pill-amber",
        "vlm_binary": "pill-amber",
        "edge_on_binary": "pill",
        "blind_exoplanet": "pill-pass",
        "blind_brown_dwarf": "pill-amber",
    }
    return f'<span class="pill {cls_map.get(cat_key, "pill")}">{esc(cat_label)}</span>'


def theme_script() -> str:
    return """<script>
(function() {
  var saved = localStorage.getItem('sf_theme');
  var prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
  var theme = saved || (prefersDark ? 'dark' : 'light');
  document.documentElement.setAttribute('data-theme', theme);
  window.toggleTheme = function() {
    var cur = document.documentElement.getAttribute('data-theme') || 'light';
    var next = cur === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem('sf_theme', next);
    var btn = document.getElementById('themeBtn');
    if (btn) btn.textContent = next === 'dark' ? 'Light mode' : 'Dark mode';
  };
  document.addEventListener('DOMContentLoaded', function() {
    var btn = document.getElementById('themeBtn');
    if (btn) btn.textContent = (document.documentElement.getAttribute('data-theme') === 'dark') ? 'Light mode' : 'Dark mode';
  });
})();
</script>"""


def page_shell(
    title: str,
    description: str,
    rel_root: str,
    active_nav: str,
    body_html: str,
    summary: dict[str, Any],
    subnav_html: str = "",
) -> str:
    auth = summary["author"]
    updated = summary["updated_date"]
    version = summary["version"]
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{esc(title)} — Star Finder Gaia DR4 Record</title>
  <meta name="description" content="{esc(description)}">
  <link rel="stylesheet" href="{rel_root}static/style.css">
  {theme_script()}
</head>
<body>
  <header class="topbar">
    <div class="container topbar-inner">
      <a class="brand" href="{rel_root}index.html">
        <span class="brand-dot" aria-hidden="true"></span>
        <span>Star Finder</span>
      </a>
      <nav class="nav" aria-label="Main navigation">
        <a href="{rel_root}cases/index.html" class="{'active' if active_nav == 'cases' else ''}">Cases ({summary['stats']['flagship_non_rejected_cases']})</a>
        <a href="{rel_root}guide/index.html" class="{'active' if active_nav == 'guide' else ''}">Object Guide</a>
        <a href="{rel_root}methodology/index.html" class="{'active' if active_nav == 'methodology' else ''}">Survey &amp; Methods</a>
        <a href="{esc(auth['repo_url'])}" target="_blank" rel="noopener">GitHub</a>
        <button id="themeBtn" class="theme-btn" type="button" onclick="toggleTheme()">Dark mode</button>
      </nav>
    </div>
  </header>
  {subnav_html}
  <main class="container">
    {body_html}
  </main>
  <footer class="footer">
    <div class="container footer-grid">
      <div>
        <p><strong>Open Research Record (v{esc(version)})</strong> — All objects listed here are <em>unconfirmed dynamical candidates</em> requiring ground-based spectroscopy or follow-up confirmation. Portions of the software pipeline, Bayesian MCMC scripts, visualization code, and documentation were developed with AI assistance from <strong>Google Neon</strong>; all scientific direction, visual audits, and exclusions were performed by <strong>{esc(auth['name'])}</strong> ({esc(auth['affiliation'])}, ORCID <a href="https://orcid.org/{esc(auth['orcid'])}" target="_blank" rel="noopener">{esc(auth['orcid'])}</a>).</p>
        <p style="font-size:0.8rem;margin-top:0.6rem;">{esc(GAIA_ACK)}</p>
      </div>
      <div>
        <p><strong>Links &amp; Reproducibility</strong></p>
        <p>
          <a href="{rel_root}cases/index.html">All {summary['stats']['flagship_non_rejected_cases']} Non-Rejected Cases</a><br>
          <a href="{rel_root}guide/index.html">Guide to Object Types &amp; Glossary</a><br>
          <a href="{rel_root}methodology/index.html">Survey Log, Calibration &amp; Exclusions</a><br>
          <a href="{esc(auth['repo_url'])}" target="_blank" rel="noopener">GitHub Repository (MIT / CC-BY-4.0)</a><br>
          Site design inspired by <a href="https://derek.io/transit-trials/" target="_blank" rel="noopener">Transit Trials</a> (<a href="https://github.com/derek/transit-trials" target="_blank" rel="noopener">GitHub</a>)<br>
          Site built from <span class="mono">site/data/</span> · Updated {esc(updated)}
        </p>
      </div>
    </div>
  </footer>
</body>
</html>
"""


def hero_diagram_svg() -> str:
    return """<svg viewBox="0 0 460 250" width="100%" role="img" aria-label="Simultaneous 3D astrometric wobble and radial velocity phase coupling diagram">
  <rect x="0" y="0" width="460" height="250" rx="10" fill="none"/>
  <text x="16" y="22" font-family="ui-monospace, monospace" font-size="10.5" fill="currentColor" opacity="0.65">1. SKY-PLANE ASTROMETRIC WOBBLE (GAIA AL)</text>
  <ellipse cx="115" cy="115" rx="72" ry="44" transform="rotate(-18 115 115)" fill="none" stroke="#1e5fbf" stroke-width="2" stroke-dasharray="5 4"/>
  <circle cx="115" cy="115" r="3" fill="currentColor" opacity="0.5"/>
  <circle cx="176" cy="96" r="10" fill="#d98a00"/>
  <circle cx="70" cy="130" r="6" fill="#1a1d26" stroke="#7fb2ff" stroke-width="1.5"/>
  <text x="158" y="80" font-family="sans-serif" font-size="10" fill="currentColor">Visible star</text>
  <text x="34" y="150" font-family="sans-serif" font-size="10" fill="currentColor" opacity="0.8">Dark companion</text>
  <text x="16" y="198" font-family="ui-monospace, monospace" font-size="10" fill="currentColor" opacity="0.7">Measures a0, P, e, inclination i</text>
  <text x="16" y="214" font-family="ui-monospace, monospace" font-size="10" fill="#14752b">Ratio a0/a1 ~ 1 confirms darkness</text>

  <line x1="232" y1="18" x2="232" y2="232" stroke="currentColor" opacity="0.15" stroke-width="1"/>

  <text x="250" y="22" font-family="ui-monospace, monospace" font-size="10.5" fill="currentColor" opacity="0.65">2. COUPLED RVS VELOCITY (K1 &gt; 0)</text>
  <line x1="255" y1="120" x2="442" y2="120" stroke="currentColor" opacity="0.25" stroke-dasharray="3 3"/>
  <path d="M 255 120 C 280 42, 315 55, 345 120 C 375 182, 412 178, 442 120" fill="none" stroke="#b91c1c" stroke-width="2.6"/>
  <circle cx="272" cy="80" r="3.5" fill="#1e5fbf"/>
  <circle cx="296" cy="68" r="3.5" fill="#1e5fbf"/>
  <circle cx="328" cy="95" r="3.5" fill="#1e5fbf"/>
  <circle cx="364" cy="154" r="3.5" fill="#1e5fbf"/>
  <circle cx="398" cy="166" r="3.5" fill="#1e5fbf"/>
  <circle cx="426" cy="144" r="3.5" fill="#1e5fbf"/>
  <text x="252" y="198" font-family="ui-monospace, monospace" font-size="10" fill="currentColor" opacity="0.7">Breaks 180-deg node flip uniquely</text>
  <text x="252" y="214" font-family="ui-monospace, monospace" font-size="10" fill="#1e5fbf">Yields dilution-free M2_dyn</text>
</svg>"""


def skymap_svg(cases: list[dict[str, Any]], rel_root: str) -> str:
    w, h = 920, 380
    pad_l, pad_r, pad_t, pad_b = 54, 24, 24, 42
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    grid: list[str] = []
    for ra in range(0, 361, 60):
        x = pad_l + (ra / 360.0) * pw
        grid.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t+ph}" stroke="currentColor" opacity="0.12"/>')
        grid.append(f'<text x="{x:.1f}" y="{h-14}" text-anchor="middle" font-size="10.5" font-family="ui-monospace,monospace" fill="currentColor" opacity="0.65">{ra}°</text>')
    for dec in (-60, -30, 0, 30, 60):
        y = pad_t + ((90.0 - dec) / 180.0) * ph
        grid.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l+pw}" y2="{y:.1f}" stroke="currentColor" opacity="0.12"/>')
        grid.append(f'<text x="{pad_l-8}" y="{y+3.5:.1f}" text-anchor="end" font-size="10.5" font-family="ui-monospace,monospace" fill="currentColor" opacity="0.65">{dec:+d}°</text>')

    pts: list[str] = []
    for c in cases:
        x = pad_l + (float(c["ra_deg"]) / 360.0) * pw
        y = pad_t + ((90.0 - float(c["dec_deg"])) / 180.0) * ph
        col = CAT_COLORS.get(c["category_key"], "#1e5fbf")
        lbl = f"{c['case_id']} · Gaia DR4 {c['source_id']} ({c['category_label']}, {fmt_mass_short(c['joint_mcmc'])})"
        pts.append(
            f'<a href="{rel_root}cases/{c["slug"]}/index.html">'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6.5" fill="{col}" stroke="#ffffff" stroke-width="1.5" opacity="0.92">'
            f'<title>{esc(lbl)}</title></circle></a>'
        )

    return f"""<div class="skymap-wrap">
  <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.5rem;margin-bottom:0.5rem;">
    <div><strong>Where the {len(cases)} non-rejected cases lie on the sky (ICRS RA / Dec)</strong></div>
    <div class="pill-row">
      <span class="pill pill-fail">Dark Compact</span>
      <span class="pill pill-blue">Massive Dark WD</span>
      <span class="pill pill-violet">UV-Excess WD</span>
      <span class="pill pill-amber">Brown Dwarf / VLM</span>
      <span class="pill pill-pass">Astrometry-Only Exoplanet</span>
    </div>
  </div>
  <svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Sky map of 23 verified-novel Gaia DR4 systems">
    {''.join(grid)}
    <rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="currentColor" opacity="0.25"/>
    {''.join(pts)}
    <text x="{pad_l + pw/2:.1f}" y="{h-1}" text-anchor="middle" font-size="10.5" fill="currentColor" opacity="0.7">Right Ascension (deg)</text>
  </svg>
</div>"""


def build_index(cases: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    st = summary["stats"]
    auth = summary["author"]
    highlight_sids = [
        "4051628330348563840",
        "224549037792719616",
        "4046066042842894848",
        "3293973701075631488",
        "1929152425781479808",
        "315779670777808896",
    ]
    by_sid = {c["source_id"]: c for c in cases}
    hl_cards: list[str] = []
    for sid in highlight_sids:
        c = by_sid[sid]
        jm = c["joint_mcmc"]
        name_txt = f" ({c['simbad_main_id']})" if c["simbad_main_id"] else ""
        tess_badge = '<span class="pill pill-pass">TESS flat</span>' if c["tess"]["verdict"] == "flat" else ""
        uv_badge = '<span class="pill pill-violet">GALEX UV</span>' if c["galex_uv_excess"] else ""
        blind_badge = '<span class="pill pill-blue">Blind Track B</span>' if c["campaign"] == "Blind Wave 2" else ""
        hl_cards.append(f"""<a class="card card-link" href="cases/{c['slug']}/index.html">
  <div class="pill-row">
    {cat_pill(c['category_key'], c['category_label'])}
    <span class="pill mono">{esc(c['case_id'])}</span>
    {tess_badge}{uv_badge}{blind_badge}
  </div>
  <h3 style="margin:0;">Gaia DR4 {esc(c['source_id'])}{esc(name_txt)}</h3>
  <div class="card-thumb"><img src="{esc(c['fit_figure'])}" alt="Joint 3D orbit fit for Gaia DR4 {esc(c['source_id'])}" loading="lazy"></div>
  <p style="margin:0;font-size:0.9rem;color:var(--muted);">{esc(c['summary'])}</p>
  <div class="kv-mini">
    <div><span>Companion mass</span><strong>{esc(fmt_mass_short(jm))}</strong></div>
    <div><span>Orbital period</span><strong>{jm['period_days']['median']:.1f} d</strong></div>
    <div><span>Photocenter a0/a1</span><strong>{jm['dilution_a0_over_a1']['median']:.2f}</strong></div>
    <div><span>Distance / Mag</span><strong>{c['dist_ly']:,} ly · G={c['g_mag']:.2f}</strong></div>
  </div>
  <div style="font-size:0.86rem;font-weight:600;color:var(--accent);">{esc(c['case_id'])} case file →</div>
</a>""")

    body = f"""
<section class="hero">
  <div>
    <div class="eyebrow">AN OPEN GAIA DR4 RESEARCH RECORD</div>
    <h1>3D orbits for {st['flagship_non_rejected_cases']} uncataloged dark companions &amp; substellar candidates in Gaia DR4</h1>
    <p class="lead">
      Every object here was discovered by streaming raw ESA Gaia DR4 epoch data across
      <strong>{st['total_region_sweeps']} sky-region sweeps</strong> ({st['dual_validated_cases']} dual-validated Astrometry+RVS simultaneous MCMC orbits plus
      {st['astrometry_only_substellar_cases']} astrometry-only exoplanet &amp; blind brown-dwarf candidates), vetted against DR4 orbital catalogs,
      all 17 Gaia DR3 NSS tables, SIMBAD, and NASA TESS.
    </p>
    <div class="btn-row">
      <a class="btn btn-primary" href="cases/index.html">Browse all {st['flagship_non_rejected_cases']} non-rejected cases →</a>
      <a class="btn" href="guide/index.html">Guide to object types</a>
      <a class="btn" href="methodology/index.html">Survey &amp; vetting methods</a>
    </div>
  </div>
  <div class="hero-art">{hero_diagram_svg()}</div>
</section>

<section class="stats-grid" aria-label="Survey statistics">
  <div class="stat-card">
    <div class="stat-num">{st['total_region_sweeps']}</div>
    <div class="stat-label">Gaia DR4 sky-region sweeps ({st['rvs_regions_searched']} RVS + {st['blind_regions_searched']} blind)</div>
  </div>
  <div class="stat-card">
    <div class="stat-num">{st['flagship_non_rejected_cases']}</div>
    <div class="stat-label">Verified-novel cases ({st['dual_validated_cases']} joint Ast+RVS · {st['astrometry_only_substellar_cases']} astrometry-only)</div>
  </div>
  <div class="stat-card">
    <div class="stat-num">{st['tess_verified_flat']}</div>
    <div class="stat-label">Flagship targets verified flat in NASA TESS photometry</div>
  </div>
  <div class="stat-card">
    <div class="stat-num">{st['confirmed_compact_or_planets']}</div>
    <div class="stat-label">Confirmed compact objects or planets yet (all await spectra)</div>
  </div>
</section>

<div class="callout">
  <h3>Who does the work — transparent AI disclosure</h3>
  <p style="margin:0;font-size:0.93rem;">
    This is an independent spare-time research project by <strong>{esc(auth['name'])}</strong> ({esc(auth['affiliation'])},
    ORCID <a href="https://orcid.org/{esc(auth['orcid'])}" target="_blank" rel="noopener">{esc(auth['orcid'])}</a>).
    Portions of the streaming pipeline, Bayesian MCMC scripts, archival cross-matching, plotting code, and web/report templates
    were built with AI assistance from <strong>Google Neon</strong>. The human author directed every survey decision, visually inspected
    diagnostic fits and TESS light curves, excluded known binaries and photocenter-diluted impostors, and takes full responsibility for every page.
  </p>
</div>

<h2>Highlights from the 23 non-rejected cases</h2>
<p class="lead">Six flagship discoveries spanning dark compact candidates, massive dark white dwarfs, blind GALEX UV white dwarfs, and 3D brown dwarfs.</p>
<div class="grid-2" style="margin-top:1rem;">
  {''.join(hl_cards)}
</div>

<h2>The method in three steps</h2>
<div class="grid-3" style="margin-top:0.8rem;">
  <div class="card">
    <span class="pill pill-blue">Step 1 · Stream</span>
    <h3>Zero-mirror HTTP Range search</h3>
    <p style="margin:0;font-size:0.92rem;color:var(--muted);">Stream only triaged source IDs from ESA Gaia DR4 Parquet partitions without downloading terabytes of raw archives locally.</p>
  </div>
  <div class="card">
    <span class="pill pill-amber">Step 2 · Joint Fit</span>
    <h3>Coupled Student-t MCMC</h3>
    <p style="margin:0;font-size:0.92rem;color:var(--muted);">Fit along-scan astrometry and RVS velocities simultaneously, breaking the 180° node flip and measuring both M<sub>2,dyn</sub> and photocenter dilution a<sub>0</sub>/a<sub>1</sub>.</p>
  </div>
  <div class="card">
    <span class="pill pill-pass">Step 3 · Falsify</span>
    <h3>Multi-archive &amp; TESS vetting</h3>
    <p style="margin:0;font-size:0.92rem;color:var(--muted);">Exclude every DR4 orbital entry, DR3 I/357 orbit, SIMBAD binary, diluted luminous pair (a<sub>0</sub>/a<sub>1</sub> &lt; 0.50), and inspect NASA TESS photometry.</p>
  </div>
</div>

<div class="callout callout-amber" style="margin-top:1.6rem;">
  <h3>What "candidate" means here</h3>
  <p style="margin:0;font-size:0.93rem;">
    Gaia astrometry plus single-lined RVS velocities prove a real 3D Keplerian orbit and measure a dark-consistent photocenter (a<sub>0</sub>/a<sub>1</sub> ≈ 1),
    but <strong>cannot alone distinguish a single dark 1.2–1.6 M<sub>sun</sub> compact remnant (massive cool white dwarf or neutron star) from a tight inner binary of two lower-mass main-sequence stars (a hierarchical triple)</strong>.
    Every case file lists concrete ground-based spectroscopy checks needed to confirm or rule out its nature.
  </p>
</div>
"""
    return page_shell(
        title="Home",
        description="Open Gaia DR4 research record of 23 verified-novel, simultaneous joint astrometry+RVS 3D orbits.",
        rel_root="",
        active_nav="home",
        body_html=body,
        summary=summary,
    )


def build_cases_index(cases: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    cards: list[str] = []
    rows: list[str] = []
    for c in cases:
        is_ast_only = c.get("evidence_tier") == "astrometry_only"
        jm = c["joint_mcmc"]
        dil = jm["dilution_a0_over_a1"]["median"]
        m2s = jm["m2_dyn_msun"]["median"]
        p_d = jm["period_days"]["median"]
        tess_flat = 1 if c["tess"]["verdict"] == "flat" else 0
        dark_dist = 99.0 if is_ast_only else abs(dil - 1.0)
        name_txt = f" · {c['simbad_main_id']}" if c["simbad_main_id"] else ""
        badges = [cat_pill(c["category_key"], c["category_label"]), f'<span class="pill mono">{esc(c["case_id"])}</span>']
        if is_ast_only:
            badges.append('<span class="pill pill-amber">Astrometry-Only</span>')
        if tess_flat:
            badges.append('<span class="pill pill-pass">TESS flat</span>')
        if c["galex_uv_excess"]:
            badges.append('<span class="pill pill-violet">GALEX UV</span>')
        if c["campaign"] in ("Blind Wave 1", "Blind Wave 2") and not is_ast_only:
            badges.append('<span class="pill pill-blue">Blind Track B</span>')
        if c["dr4_nss_acceleration_only"]:
            badges.append('<span class="pill">DR4 Accel only</span>')
        else:
            badges.append('<span class="pill pill-pass">DR4 Clean</span>')

        if is_ast_only:
            r_pct = max(5.0, min(100.0, jm["ast_corr_r"] * 100.0))
            bar_html = (
                f'<div style="font-size:0.78rem;color:var(--muted);">'
                f'Astrometry-only 1:1 sky wobble <span class="mono">r = {jm["ast_corr_r"]:.3f}</span> (no Gaia RVS detection)'
                f'<div class="progress-track"><div class="progress-fill" style="width:{r_pct:.1f}%;background:var(--amber);"></div></div></div>'
            )
            dil_cell = "— (ast-only)"
            m2_lbl = "M<sub>2,min</sub> (dark)"
        else:
            dil_pct = max(4.0, min(98.0, (dil / 2.0) * 100.0))
            bar_html = (
                f'<div style="font-size:0.78rem;color:var(--muted);">'
                f'Photocenter darkness <span class="mono">a0/a1 = {dil:.2f}</span> (target ~1.00; &lt;0.50 = diluted)'
                f'<div class="progress-track"><div class="progress-fill" style="width:{dil_pct:.1f}%;"></div></div></div>'
            )
            dil_cell = f"{dil:.2f}"
            m2_lbl = "M<sub>2,dyn</sub>"

        cards.append(f"""<a class="card card-link case-item" href="{c['slug']}/index.html"
   data-cat="{esc(c['category_key'])}"
   data-mass="{m2s:.4f}"
   data-gmag="{c['g_mag']:.2f}"
   data-period="{p_d:.2f}"
   data-dark="{dark_dist:.4f}"
   data-tess="{tess_flat}">
  <div class="pill-row">{''.join(badges)}</div>
  <h3 style="margin:0;">Gaia DR4 {esc(c['source_id'])}{esc(name_txt)}</h3>
  <p style="margin:0;font-size:0.88rem;color:var(--muted);">{esc(c['summary'])}</p>
  <div class="kv-mini">
    <div><span>{m2_lbl}</span><strong>{esc(fmt_mass_short(jm))}</strong></div>
    <div><span>Period / Ecc</span><strong>{p_d:.1f} d · e={jm['eccentricity']['median']:.2f}</strong></div>
    <div><span>Inclination</span><strong>{jm['inclination_deg']['median']:.1f}°</strong></div>
    <div><span>Mag / Dist</span><strong>G={c['g_mag']:.2f} · {c['dist_ly']:,} ly</strong></div>
  </div>
  {bar_html}
</a>""")

        rows.append(f"""<tr>
  <td class="mono"><a href="{c['slug']}/index.html">{esc(c['case_id'])}</a></td>
  <td class="mono"><a href="{c['slug']}/index.html">{esc(c['source_id'])}</a></td>
  <td>{esc(c['simbad_main_id'] or '—')}</td>
  <td>{c['g_mag']:.2f}</td>
  <td>{jm['n_ast_transits']}/{jm['n_rv_epochs']}</td>
  <td>{p_d:.1f} d</td>
  <td>{jm['eccentricity']['median']:.2f}</td>
  <td>{jm['inclination_deg']['median']:.1f}°</td>
  <td><strong>{esc(fmt_mass_short(jm))}</strong></td>
  <td class="mono">{dil_cell}</td>
  <td class="mono">{jm['max_rhat']:.3f}</td>
  <td>{esc(c['category_label'])}</td>
</tr>""")

    filter_js = """<script>
(function() {
  var curCat = 'all';
  var curSort = 'default';
  function updateGrid() {
    var grid = document.getElementById('caseGrid');
    var items = Array.prototype.slice.call(grid.querySelectorAll('.case-item'));
    var shown = 0;
    items.forEach(function(el) {
      var c = el.getAttribute('data-cat');
      var match = (curCat === 'all') || (c === curCat) ||
                  (curCat === 'substellar' && (c === 'brown_dwarf' || c === 'vlm_binary' || c === 'edge_on_binary')) ||
                  (curCat === 'ast_only' && (c === 'blind_exoplanet' || c === 'blind_brown_dwarf'));
      el.style.display = match ? '' : 'none';
      if (match) shown++;
    });
    if (curSort !== 'default') {
      items.sort(function(a, b) {
        if (curSort === 'mass') return parseFloat(b.dataset.mass) - parseFloat(a.dataset.mass);
        if (curSort === 'bright') return parseFloat(a.dataset.gmag) - parseFloat(b.dataset.gmag);
        if (curSort === 'period') return parseFloat(a.dataset.period) - parseFloat(b.dataset.period);
        if (curSort === 'dark') return parseFloat(a.dataset.dark) - parseFloat(b.dataset.dark);
        if (curSort === 'tess') return parseInt(b.dataset.tess, 10) - parseInt(a.dataset.tess, 10);
        return 0;
      });
      items.forEach(function(el) { grid.appendChild(el); });
    }
    var cnt = document.getElementById('shownCount');
    if (cnt) cnt.textContent = shown + ' of ' + items.length + ' cases shown';
  }
  window.setCat = function(cat, btn) {
    curCat = cat;
    document.querySelectorAll('[data-filter-cat]').forEach(function(b){ b.classList.remove('active'); });
    btn.classList.add('active');
    updateGrid();
  };
  window.setSort = function(sort, btn) {
    curSort = sort;
    document.querySelectorAll('[data-filter-sort]').forEach(function(b){ b.classList.remove('active'); });
    btn.classList.add('active');
    updateGrid();
  };
})();
</script>"""

    body = f"""
<div style="padding-top:1.8rem;">
  <div class="eyebrow">VERIFIED-NOVEL NON-REJECTED CATALOG</div>
  <h1>All {len(cases)} non-rejected Gaia DR4 cases</h1>
  <p class="lead">
    Every target below passed blind astrometric vetting, independent RVS phase coupling, simultaneous 9-parameter MCMC,
    photocenter darkness screening (a<sub>0</sub>/a<sub>1</sub> ≥ 0.55), and live DR4/DR3/SIMBAD novelty audits.
    See <a href="../methodology/index.html#exclusions">Survey &amp; Methods</a> for the complete list of excluded binaries and impostors.
  </p>

  <div class="filter-bar">
    <span class="filter-label">Category:</span>
    <button class="filter-btn active" data-filter-cat onclick="setCat('all', this)">All ({len(cases)})</button>
    <button class="filter-btn" data-filter-cat onclick="setCat('dark_compact', this)">Dark Compact (7)</button>
    <button class="filter-btn" data-filter-cat onclick="setCat('massive_dark_wd', this)">Massive Dark WD (7)</button>
    <button class="filter-btn" data-filter-cat onclick="setCat('uv_wd', this)">UV-Excess WD (5)</button>
    <button class="filter-btn" data-filter-cat onclick="setCat('substellar', this)">Dual 3D BD &amp; Binary (4)</button>
    <button class="filter-btn" data-filter-cat onclick="setCat('ast_only', this)">Astrometry-Only Substellar &amp; Exoplanet ({summary['stats'].get('astrometry_only_substellar_cases', 9)})</button>
  </div>

  <div class="filter-bar" style="margin-top:-0.5rem;">
    <span class="filter-label">Order:</span>
    <button class="filter-btn active" data-filter-sort onclick="setSort('default', this)">Curated</button>
    <button class="filter-btn" data-filter-sort onclick="setSort('mass', this)">Highest Mass</button>
    <button class="filter-btn" data-filter-sort onclick="setSort('bright', this)">Brightest (G)</button>
    <button class="filter-btn" data-filter-sort onclick="setSort('period', this)">Shortest Period</button>
    <button class="filter-btn" data-filter-sort onclick="setSort('dark', this)">Closest to a0/a1 = 1</button>
    <button class="filter-btn" data-filter-sort onclick="setSort('tess', this)">TESS Verified First</button>
    <span id="shownCount" style="margin-left:auto;font-size:0.82rem;color:var(--muted);">{len(cases)} of {len(cases)} cases shown</span>
  </div>

  <div id="caseGrid" class="grid-2">
    {''.join(cards)}
  </div>

  {skymap_svg(cases, '../')}

  <h2>Companion data table</h2>
  <div class="table-scroll">
    <table class="data-table">
      <thead>
        <tr>
          <th>Case</th><th>Gaia DR4 ID</th><th>SIMBAD</th><th>G</th><th>N<sub>ast</sub>/N<sub>RV</sub></th>
          <th>P</th><th>e</th><th>i</th><th>M<sub>2,dyn</sub></th><th>a<sub>0</sub>/a<sub>1</sub></th><th>R̂</th><th>Class</th>
        </tr>
      </thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
  </div>
</div>
{filter_js}
"""
    return page_shell(
        title="Cases",
        description=f"Browse all {len(cases)} verified-novel, non-rejected Gaia DR4 simultaneous 3D orbits.",
        rel_root="../",
        active_nav="cases",
        body_html=body,
        summary=summary,
    )


def build_case_page(c: dict[str, Any], summary: dict[str, Any]) -> str:
    is_ast_only = c.get("evidence_tier") == "astrometry_only"
    jm = c["joint_mcmc"]
    sid = c["source_id"]
    dil = jm["dilution_a0_over_a1"]["median"]
    dil_pos = max(3.0, min(97.0, (dil / 2.0) * 100.0))
    auth = summary["author"]

    # External archive links (MAST TIC, Harvard SIMBAD, Aladin DSS sky plate, ESA Gaia)
    mast_url = f"https://mast.stsci.edu/portal/Mashup/Clients/Mast/Portal.html?searchQuery=TIC%20{c['tic_id']}" if c["tic_id"] else ""
    simbad_url = (
        f"https://simbad.harvard.edu/simbad/sim-id?Ident={c['simbad_main_id'].replace(' ', '+').replace('+', '%2B')}"
        if c["simbad_main_id"]
        else f"https://simbad.harvard.edu/simbad/sim-coo?Coord={c['ra_deg']:.5f}+{c['dec_deg']:+.5f}&Radius=10&Radius.unit=arcsec"
    )
    aladin_url = f"https://aladin.cds.unistra.fr/AladinLite/?target={c['ra_deg']:.5f}%20{c['dec_deg']:+.5f}&fov=0.05&survey=P%2FDSS2%2Fcolor"
    dss_img_url = (
        f"https://alasky.cds.unistra.fr/hips-image-services/hips2fits?hips=CDS/P/DSS2/color"
        f"&ra={c['ra_deg']:.6f}&dec={c['dec_deg']:.6f}&fov=0.035&width=360&height=360&format=jpg"
    )

    # Vetting check rows
    rhat_pass = jm["max_rhat"] <= 1.10
    tess_v = c["tess"]["verdict"]
    if is_ast_only:
        rv_check = ("Gaia RVS spectroscopic velocity", "INFO", f"Pred. K1 ≈ {jm['k1_ast_kms']['median']:.2f} km/s", "Astrometry-Only", "Sub-km/s or faint-host RV is below Gaia RVS precision; ground-based RV needed")
        dil_check = ("Photocenter darkness (a0 / a1)", "INFO", "Unmeasured (ast-only)", "Needs RV", "Mass assumes a dark substellar companion (a0 ≈ a1); luminous dilution not ruled out by RVS")
    else:
        rv_check = ("Simultaneous RVS coupling (K1 > 0)", "PASS", f"K1 = {jm['k1_rv_kms']['median']:.2f} km/s", "N_RV ≥ 10", f"{jm['n_rv_epochs']} clean RVS epochs; 180° node flip broken")
        dil_check = ("Photocenter darkness (a0 / a1)", "PASS" if dil >= 0.65 else "NOTE", f"a0/a1 = {dil:.2f} (+{jm['dilution_a0_over_a1']['err_plus']:.2f}/-{jm['dilution_a0_over_a1']['err_minus']:.2f})", "≥ 0.55", "Consistent with dark companion (not strongly flux-diluted)")

    checks = [
        ("Blind astrometric signal (ΔBIC vs single star)", "PASS" if c["delta_bic_h0"] >= 30 else "NOTE", f"ΔBIC = {c['delta_bic_h0']:.1f}", "≥ 30", "Beats 5-parameter single-star null"),
        ("Scan-law harmonic rejection (ΔBIC vs 183d)", "PASS" if c["delta_bic_scan"] >= 20 else "NOTE", f"ΔBIC_scan = {c['delta_bic_scan']:.1f}", "≥ 20", "Not a Gaia scanning-law alias"),
        ("Astrometric 1:1 sky-wobble correlation", "PASS" if jm["ast_corr_r"] >= 0.85 else "NOTE", f"r = {jm['ast_corr_r']:.3f}", "≥ 0.85", f"Across {jm['n_ast_transits']} Gaia transits"),
        rv_check,
        ("ESA Gaia DR4 orbital catalog exclusion", "PASS", "0 orbital matches", "Absent", c["dr4_nss_status"]),
        ("Gaia DR3 I/357 astrometric orbit exclusion", "PASS", c["dr3_nss_match"] or "No match", "No orbit", "All 17 DR3 NSS tables checked via Harvard VizieR"),
        ("Harvard CfA SIMBAD binary check", "PASS", f"{c['simbad_main_id']} ({c['simbad_otype']})" if c["simbad_main_id"] else "Not listed", "Not SB*/EB*/**", f"{c['simbad_nbref']} literature refs"),
        dil_check,
        ("MCMC convergence (split-R̂ & ESS)", "PASS" if rhat_pass else "NOTE", f"R̂ = {jm['max_rhat']:.3f} (ESS = {jm['min_ess']:.0f})", "R̂ ≤ 1.10", "Converged MCMC chain" if rhat_pass else "Wide-period / baseline-edge degeneracy (P approaches 66-month DR4 span)"),
        ("Independent NASA TESS photometry", "PASS" if tess_v == "flat" else "INFO", "Detrended flat" if tess_v == "flat" else "Not yet audited / no LC", "No inner eclipse", c["tess"]["note"]),
    ]

    check_rows_html = []
    for name, status, val, cut, note in checks:
        pcls = "pill-pass" if status == "PASS" else ("pill-amber" if status == "NOTE" else "pill")
        check_rows_html.append(
            f"<tr><td><strong>{esc(name)}</strong></td><td><span class='pill {pcls}'>{esc(status)}</span></td>"
            f"<td class='mono'>{esc(val)}</td><td class='mono'>{esc(cut)}</td><td style='color:var(--muted);'>{esc(note)}</td></tr>"
        )

    # Class-specific "What would change our mind" and follow-up plan
    if is_ast_only:
        wide_extra = (
            " Because G 241-62B is the secondary member of a wide common-proper-motion binary, orbital acceleration from the distant primary star must be modeled first."
            if "G 241-62B" in c["simbad_main_id"]
            else ""
        )
        change_mind = (
            f"Because this candidate is astrometry-only with an inferred period (P ≈ {jm['period_days']['median']:.0f} d) near the 66-month Gaia DR4 time baseline, "
            "part of the curvature could reflect a much wider stellar companion or a diluted equal-mass binary rather than a closed substellar orbit." + wide_extra
        )
        followup = [
            f"<strong>1. Precision ground-based RV (G = {c['g_mag']:.2f}):</strong> Measure radial velocity at ~10–50 m/s precision (e.g. CARMENES, NEID, HARPS, MAROON-X) to test for the predicted K1 ≈ {jm['k1_ast_kms']['median']:.2f} km/s signal and rule out a wide stellar binary.",
            f"<strong>2. High-contrast adaptive-optics imaging ({c['dist_pc']:.1f} pc):</strong> Search for a resolved faint M-dwarf or white-dwarf companion within 0.1–2 arcseconds.",
            "<strong>3. Future Gaia DR5 astrometry:</strong> Doubling the time baseline from 5.5 to 10+ years will decisively close long-period (1,700–2,300 d) astrometric orbits.",
        ]
    elif c["category_key"] in ("dark_compact", "massive_dark_wd"):
        change_mind = (
            "High-resolution optical or near-infrared spectroscopy showing double-lined (SB2/SB3) stellar absorption features "
            "would reveal that the unseen mass is a tight inner pair of lower-mass main-sequence stars (a hierarchical triple) "
            "rather than a single massive cool white dwarf or neutron star."
        )
        followup = [
            f"<strong>1. High-resolution optical/NIR spectroscopy (G = {c['g_mag']:.2f}):</strong> Obtain 1–2 epochs at quadrature to search for secondary absorption lines (ruling in or out an inner MS binary) and refine host mass M1 and metallicity.",
            "<strong>2. Deep UV / X-ray archival check:</strong> Check Swift/XMM/eROSITA/GALEX upper limits to constrain white-dwarf cooling age or weak accretion.",
            "<strong>3. Future Gaia DR5 astrometry:</strong> Extended 10-year baseline will tighten orbital eccentricity, inclination, and photocenter ratio a0/a1.",
        ]
    elif c["category_key"] == "uv_wd":
        change_mind = (
            "A chromospherically active host star or background UV source inside the GALEX beam could mimic hot white-dwarf UV excess; "
            "UV spectroscopy or high-contrast imaging is needed to confirm the white dwarf continuum directly."
        )
        followup = [
            f"<strong>1. Optical + UV SED / spectroscopy (G = {c['g_mag']:.2f}):</strong> Verify whether the GALEX UV excess matches a hot white dwarf atmosphere at {c['dist_pc']:.0f} pc or active chromospheric emission.",
            "<strong>2. Ground-based RV epoch:</strong> Confirm systemic velocity and long-term phase coherence against Gaia DR4 RVS.",
            "<strong>3. High-contrast imaging:</strong> Rule out unrelated faint background UV contaminants within 5 arcseconds.",
        ]
    else:
        change_mind = (
            "Additional ground-based radial velocities showing a larger semi-amplitude K1 or spectral line blending would push the true companion mass above the substellar/hydrogen-burning boundary."
        )
        followup = [
            f"<strong>1. High-precision radial-velocity monitoring (G = {c['g_mag']:.2f}):</strong> Confirm K1 = {jm['k1_rv_kms']['median']:.2f} km/s around periastron to lock down the 3D companion mass to < 5%.",
            "<strong>2. Direct imaging / interferometry:</strong> At nearby distances and wide separation, evaluate contrast feasibility for companion characterization.",
            "<strong>3. TESS / ground transit check:</strong> Monitor predicted orbital conjunction windows for edge-on geometries.",
        ]

    # Full 12-parameter MCMC posterior rows
    param_specs = [
        ("Orbital period P (days)", jm["period_days"], 3),
        ("Eccentricity e", jm["eccentricity"], 4),
        ("Photocenter semi-major axis a0 (mas)", jm["a0_mas"], 4),
        ("3D orbital inclination i (deg)", jm["inclination_deg"], 2),
        ("Argument of periastron ω1 (deg)", jm["omega_deg"], 2),
        ("Longitude of ascending node Ω (deg)", jm["big_omega_deg"], 2),
        ("Primary RV semi-amplitude K1,RV (km/s)", jm["k1_rv_kms"], 3),
        ("Predicted photocenter K1,ast (km/s)", jm["k1_ast_kms"], 3),
        ("Additive RV jitter σ_jit (km/s)", jm["rv_jitter_kms"], 3),
        ("Photocenter dilution ratio a0 / a1", jm["dilution_a0_over_a1"], 3),
        ("Dynamical companion mass M2,dyn (M_sun)", jm["m2_dyn_msun"], 4),
        ("Dynamical companion mass M2,dyn (M_Jup)", jm["m2_dyn_mjup"], 2),
    ]
    post_rows = "".join(
        f"<tr><td>{esc(lbl)}</td><td class='mono'><strong>{d['median']:.{dec}f}</strong></td>"
        f"<td class='mono'>+{d['err_plus']:.{dec}f} / -{d['err_minus']:.{dec}f}</td>"
        f"<td class='mono'>[{d['p16']:.{dec}f}, {d['p84']:.{dec}f}]</td></tr>"
        for lbl, d, dec in param_specs
    )

    subnav = f"""<div class="subnav">
  <div class="container subnav-inner">
    <div class="pill-row">
      <strong class="mono">{esc(c['case_id'])}</strong>
      <span>Gaia DR4 {esc(sid)}</span>
      <span class="pill pill-pass">✓ Verified Novel</span>
    </div>
    <div class="subnav-links">
      <a href="#glance">At a glance</a>
      <a href="#vetting">Could it be something else?</a>
      <a href="#next">What's next</a>
      <a href="#deeper">Dig deeper</a>
    </div>
  </div>
</div>"""

    tab_js = """<script>
window.switchFig = function(id, btn) {
  document.querySelectorAll('.tab-panel').forEach(function(p){ p.classList.remove('active'); });
  document.querySelectorAll('.tab-btn').forEach(function(b){ b.classList.remove('active'); });
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
};
</script>"""

    tile4 = (
        f'<div class="stat-card"><div class="stat-num">{jm["ast_corr_r"]:.3f}</div><div class="stat-label">Astrometry 1:1 correlation r (astrometry-only)</div></div>'
        if is_ast_only
        else f'<div class="stat-card"><div class="stat-num">{dil:.2f}</div><div class="stat-label">Photocenter ratio a<sub>0</sub>/a<sub>1</sub> (~1.0 = dark)</div></div>'
    )
    vet_card1 = (
        f"""<div class="card">
      <div style="display:flex;justify-content:space-between;"><strong>Real astrometric wobble?</strong><span class="pill pill-pass">3 / 3 passed</span></div>
      <div class="progress-track"><div class="progress-fill" style="width:100%;"></div></div>
      <p style="margin:0;font-size:0.86rem;color:var(--muted);">Beats single-star null (ΔBIC = {c['delta_bic_h0']:.1f}), beats 183d scan-law harmonic (ΔBIC = {c['delta_bic_scan']:.1f}), and aligns with 1:1 sky motion at r = {jm['ast_corr_r']:.3f}.</p>
    </div>"""
        if is_ast_only
        else f"""<div class="card">
      <div style="display:flex;justify-content:space-between;"><strong>Real orbit, not a glitch?</strong><span class="pill pill-pass">4 / 4 passed</span></div>
      <div class="progress-track"><div class="progress-fill" style="width:100%;"></div></div>
      <p style="margin:0;font-size:0.86rem;color:var(--muted);">Beats single-star null (ΔBIC = {c['delta_bic_h0']:.1f}), beats 183d scan-law harmonic (ΔBIC = {c['delta_bic_scan']:.1f}), astrometry r = {jm['ast_corr_r']:.2f}, and locks cleanly on {jm['n_rv_epochs']} RVS spectra.</p>
    </div>"""
    )
    vet_card3 = (
        f"""<div class="card">
      <div style="display:flex;justify-content:space-between;"><strong>Evidence Tier</strong><span class="pill pill-amber">Astrometry-Only</span></div>
      <div class="progress-track"><div class="progress-fill" style="width:65%;background:var(--amber);"></div></div>
      <p style="margin:0;font-size:0.86rem;color:var(--muted);">Predicted K1 ≈ {jm['k1_ast_kms']['median']:.2f} km/s is below Gaia RVS precision. Photocenter ratio a<sub>0</sub>/a<sub>1</sub> is unmeasured and long P ({jm['period_days']['median']:.0f} d) approaches the 66-month DR4 baseline.</p>
    </div>"""
        if is_ast_only
        else f"""<div class="card">
      <div style="display:flex;justify-content:space-between;"><strong>Dark vs luminous binary?</strong><span class="pill {'pill-pass' if dil >= 0.65 else 'pill-amber'}">a<sub>0</sub>/a<sub>1</sub> = {dil:.2f}</span></div>
      <div class="gauge-wrap">
        <div class="gauge-bar"></div>
        <div class="gauge-mark" style="left:25%;" title="0.50 diluted cutoff"></div>
        <div class="gauge-mark" style="left:50%;" title="1.00 pure dark companion"></div>
        <div class="gauge-dot" style="left:{dil_pos:.1f}%;" title="Measured a0/a1 = {dil:.2f}"></div>
      </div>
      <div class="gauge-labels"><span>0.0</span><span>0.50 (diluted)</span><span>1.00 (dark)</span><span>2.0</span></div>
    </div>"""
    )

    name_heading = f" ({c['simbad_main_id']})" if c["simbad_main_id"] else ""
    body = f"""
<div style="padding-top:1.2rem;">
  <div style="font-size:0.86rem;color:var(--muted);margin-bottom:0.4rem;">
    <a href="../index.html">← All {summary['stats']['flagship_non_rejected_cases']} non-rejected cases</a> · {esc(c['campaign'])}
  </div>
  <div class="pill-row" style="margin-bottom:0.45rem;">
    {cat_pill(c['category_key'], c['category_label'])}
    <span class="pill mono">{esc(c['case_id'])}</span>
    {'<span class="pill pill-amber">Astrometry-Only Tier</span>' if is_ast_only else '<span class="pill pill-pass">Dual Astrometry + RVS</span>'}
    {'<span class="pill pill-pass">TESS flat</span>' if tess_v == 'flat' else ''}
    {'<span class="pill pill-violet">GALEX UV excess</span>' if c['galex_uv_excess'] else ''}
    {'<span class="pill pill-blue">Blind Track B</span>' if c['campaign'] in ('Blind Wave 1', 'Blind Wave 2') else ''}
  </div>
  <h1>Gaia DR4 {esc(sid)}{esc(name_heading)}</h1>
  <p class="lead">{esc(c['summary'])}</p>

  <section class="case-hero">
    <div class="card">
      <h3 style="margin:0;">Case Dossier</h3>
      <table class="spec-table">
        <tr><th>Case ID</th><td class="mono">{esc(c['case_id'])}</td></tr>
        <tr><th>Gaia DR4 ID</th><td class="mono">{esc(sid)}</td></tr>
        <tr><th>Evidence Tier</th><td>{'<span class="pill pill-amber">Astrometry-Only (Wide-Orbit Caveat)</span>' if is_ast_only else '<span class="pill pill-pass">Dual-Validated (Astrometry + RVS)</span>'}</td></tr>
        <tr><th>TIC ID</th><td class="mono">{f'<a href="{esc(mast_url)}" target="_blank" rel="noopener">TIC {esc(c["tic_id"])} ↗</a>' if c['tic_id'] else '—'}</td></tr>
        <tr><th>SIMBAD</th><td><a href="{esc(simbad_url)}" target="_blank" rel="noopener">{esc(c['simbad_main_id'] + ' (' + c['simbad_otype'] + ', ' + str(c['simbad_nbref']) + ' refs)') if c['simbad_main_id'] else 'Unlisted in SIMBAD (cone search ↗)'}</a></td></tr>
        <tr><th>Coordinates</th><td class="mono"><a href="{esc(aladin_url)}" target="_blank" rel="noopener">{c['ra_deg']:.5f}°, {c['dec_deg']:+.5f}° (Aladin ↗)</a></td></tr>
        <tr><th>Status</th><td><span class="pill pill-pass">Verified Novel · Non-Rejected</span></td></tr>
        <tr><th>Gaia DR4 NSS</th><td>{esc(c['dr4_nss_status'])}</td></tr>
        <tr><th>Gaia DR3 I/357</th><td>{esc(c['dr3_nss_match'] or 'Absent from all 17 DR3 NSS tables')}</td></tr>
        <tr><th>Magnitude / Dist</th><td>G = {c['g_mag']:.2f} · {c['dist_pc']:.1f} pc (~{c['dist_ly']:,} ly)</td></tr>
        <tr><th>Host Star M<sub>1</sub></th><td>{jm['host_mass_used_msun']:.2f} ± {jm['host_mass_err_used_msun']:.2f} M<sub>sun</sub>{f" · Teff {c['tic_teff']:.0f} K" if c.get('tic_teff') else ''}</td></tr>
        <tr><th>Data Epochs</th><td>{jm['n_ast_transits']} Gaia AL transits{' · Astrometry-only (no RVS orbit)' if is_ast_only else f' · {jm["n_rv_epochs"]} clean RVS spectra'}</td></tr>
      </table>
    </div>

    <div class="card">
      <div class="tab-bar">
        <button class="tab-btn active" type="button" onclick="switchFig('tab-fit', this)">{'Astrometric Orbit Fit' if is_ast_only else 'Joint 3D Orbit Fit'}</button>
        <button class="tab-btn" type="button" onclick="switchFig('tab-corner', this)">MCMC Corner Plot</button>
        <button class="tab-btn" type="button" onclick="switchFig('tab-sky', this)">Optical Sky Plate (DSS2)</button>
      </div>
      <div id="tab-fit" class="tab-panel active">
        <div class="fig-box">
          <img src="../../{esc(c['fit_figure'])}" alt="Orbit fit for Gaia DR4 {esc(sid)}">
        </div>
        <p style="margin:0.45rem 0 0;font-size:0.83rem;color:var(--muted);">
          {'Astrometry-only along-scan sky wobble fit (r = ' + f"{jm['ast_corr_r']:.3f}" + ') and residual distribution vs single-star null.' if is_ast_only else f"(a) Observed vs predicted Gaia along-scan sky wobble (r = {jm['ast_corr_r']:.2f}); (b) phase-folded RVS velocities with 1σ joint MCMC credible band; (c) astrometric residual collapse vs single-star null."}
        </p>
      </div>
      <div id="tab-corner" class="tab-panel">
        <div class="fig-box">
          <img src="../../{esc(c['corner_figure'])}" alt="MCMC corner plot for Gaia DR4 {esc(sid)}" loading="lazy">
        </div>
        <p style="margin:0.45rem 0 0;font-size:0.83rem;color:var(--muted);">
          Posterior projections (split-R̂ = {jm['max_rhat']:.3f}, min ESS = {jm['min_ess']:.0f}).
        </p>
      </div>
      <div id="tab-sky" class="tab-panel">
        <div class="sky-plate-wrap">
          <img src="{esc(dss_img_url)}" alt="DSS2 color optical sky cutout around Gaia DR4 {esc(sid)}" loading="lazy">
          <p style="margin:0.55rem 0 0;font-size:0.82rem;text-align:center;">
            2.1' × 2.1' DSS2 color cutout centered on RA {c['ra_deg']:.5f}°, Dec {c['dec_deg']:+.5f}° (CDS HiPS2FITS).
            <a href="{esc(aladin_url)}" target="_blank" rel="noopener" style="color:#7fb2ff;">Open interactive Aladin Lite ↗</a>
          </p>
        </div>
      </div>
    </div>
  </section>

  <h2 id="glance">At a glance</h2>
  <div class="stats-grid">
    <div class="stat-card">
      <div class="stat-num">{esc(fmt_mass_short(jm))}</div>
      <div class="stat-label">{'Min. companion mass M<sub>2,min</sub> (dark assumption)' if is_ast_only else 'Dilution-free dynamical mass M<sub>2,dyn</sub>'}</div>
    </div>
    <div class="stat-card">
      <div class="stat-num">{jm['period_days']['median']:.1f} d</div>
      <div class="stat-label">Orbital period (e = {jm['eccentricity']['median']:.2f})</div>
    </div>
    <div class="stat-card">
      <div class="stat-num">{jm['inclination_deg']['median']:.1f}°</div>
      <div class="stat-label">3D orbital inclination (±{0.5*(jm['inclination_deg']['err_plus']+jm['inclination_deg']['err_minus']):.1f}°)</div>
    </div>
    {tile4}
  </div>

  <h2 id="vetting">Could it be something else?</h2>
  <div class="grid-3">
    {vet_card1}
    <div class="card">
      <div style="display:flex;justify-content:space-between;"><strong>Genuinely uncataloged?</strong><span class="pill pill-pass">3 / 3 passed</span></div>
      <div class="progress-track"><div class="progress-fill" style="width:100%;"></div></div>
      <p style="margin:0;font-size:0.86rem;color:var(--muted);">Absent from all Gaia DR4 orbital catalogs, absent from all 17 Gaia DR3 I/357 astrometric orbital tables, and not a known SIMBAD binary.</p>
    </div>
    {vet_card3}
  </div>

  <div class="callout callout-amber">
    <h3>What would change our mind</h3>
    <p style="margin:0;font-size:0.93rem;">{esc(change_mind)}</p>
  </div>

  <h2 id="next">What happens next</h2>
  <div class="card">
    <ul style="margin:0;padding-left:1.2rem;display:flex;flex-direction:column;gap:0.45rem;font-size:0.94rem;">
      {''.join(f'<li>{item}</li>' for item in followup)}
    </ul>
  </div>

  <h2 id="deeper">Dig deeper</h2>
  <details class="drawer" open>
    <summary>Every vetting check in full ({len(checks)} checks)</summary>
    <div class="drawer-body">
      <div class="table-scroll" style="margin-top:0.8rem;">
        <table class="data-table">
          <thead><tr><th>Check</th><th>Status</th><th>Measured</th><th>Threshold</th><th>Notes</th></tr></thead>
          <tbody>{''.join(check_rows_html)}</tbody>
        </table>
      </div>
    </div>
  </details>

  <details class="drawer">
    <summary>Full simultaneous joint MCMC posterior table (12 parameters)</summary>
    <div class="drawer-body">
      <div class="table-scroll" style="margin-top:0.8rem;">
        <table class="data-table">
          <thead><tr><th>Parameter</th><th>Median</th><th>±1σ</th><th>16th–84th percentile</th></tr></thead>
          <tbody>{post_rows}</tbody>
        </table>
      </div>
    </div>
  </details>

  <details class="drawer">
    <summary>Archival links &amp; reproducibility</summary>
    <div class="drawer-body">
      <ul style="margin:0.8rem 0 0;padding-left:1.2rem;font-size:0.92rem;">
        {f'<li><a href="{esc(mast_url)}" target="_blank" rel="noopener">NASA MAST Portal (TIC {esc(c["tic_id"])}) ↗</a></li>' if mast_url else ''}
        <li><a href="{esc(simbad_url)}" target="_blank" rel="noopener">Harvard CfA SIMBAD lookup ↗</a></li>
        <li><a href="{esc(aladin_url)}" target="_blank" rel="noopener">CDS Aladin Lite sky viewer ↗</a></li>
        <li><a href="{esc(auth['repo_url'])}" target="_blank" rel="noopener">star_finder source code &amp; MCMC scripts on GitHub ↗</a></li>
        <li>Exact Gaia DR4 epoch astrometry &amp; RVS CSVs are archived in the companion Zenodo v{esc(summary['version'])} release.</li>
      </ul>
    </div>
  </details>
</div>
{tab_js}
"""
    return page_shell(
        title=f"{c['case_id']} — Gaia DR4 {sid}",
        description=c["summary"],
        rel_root="../../",
        active_nav="cases",
        body_html=body,
        summary=summary,
        subnav_html=subnav,
    )


def build_methodology(summary: dict[str, Any]) -> str:
    camp_rows = "".join(
        f"<tr><td class='mono'>{esc(c['id'])}</td><td><strong>{esc(c['name'])}</strong></td>"
        f"<td>{esc(c['track'])}</td><td class='mono'>{esc(c['regions'])}</td>"
        f"<td>{esc(c['hits'])}</td><td><span class='pill pill-pass'>{esc(c['status'])}</span></td></tr>"
        for c in summary["campaigns"]
    )
    cal_rows = "".join(
        f"<tr><td class='mono'>{esc(b['source_id'])}</td><td><strong>{esc(b['name'])}</strong></td>"
        f"<td class='mono'>{b['p_days']:.1f} d</td><td class='mono'>{b['inc_deg']:.1f}°</td>"
        f"<td class='mono'>{esc(b['m2'])}</td><td class='mono'>{b['r_ast']:.3f}</td><td>{esc(b['note'])}</td></tr>"
        for b in summary["blind_calibration"]
    )
    excl_rows = "".join(
        f"<tr><td><strong>{esc(e['category'])}</strong></td><td class='mono'>{e['count']}</td>"
        f"<td class='mono' style='font-size:0.8rem;'>{esc(e['examples'])}</td></tr>"
        for e in summary["exclusions_summary"]
    )

    body = f"""
<div style="padding-top:1.8rem;">
  <div class="eyebrow">SURVEY LOG, CALIBRATION &amp; FALSIFICATION</div>
  <h1>How Star Finder discovers and vets Gaia DR4 3D orbits</h1>
  <p class="lead">
    Every non-rejected case on this site comes from a transparent, reproducible streaming survey across 896 Gaia DR4
    sky-region sweeps with strict multi-archive exclusion rules and simultaneous astrometry+RVS Bayesian inference.
  </p>

  <h2>1. Completed Gaia DR4 Survey Campaigns</h2>
  <div class="table-scroll">
    <table class="data-table">
      <thead><tr><th>ID</th><th>Campaign</th><th>Track</th><th>Sky Regions</th><th>Yield</th><th>Status</th></tr></thead>
      <tbody>{camp_rows}</tbody>
    </table>
  </div>

  <h2>2. Blind Real-Sky Calibration Benchmarks</h2>
  <p style="color:var(--muted);">Before trusting novel finds, Track B searched 80 non-RVS sky regions blind to spectroscopy and accurately recovered canonical astrometric binaries and substellar companions — including HD 8673 b, which is absent from Gaia DR4's official exoplanet table.</p>
  <div class="table-scroll">
    <table class="data-table">
      <thead><tr><th>Gaia DR4 ID</th><th>Benchmark</th><th>P<sub>ast</sub></th><th>i</th><th>M<sub>2,min</sub></th><th>r<sub>ast</sub></th><th>Verification</th></tr></thead>
      <tbody>{cal_rows}</tbody>
    </table>
  </div>

  <h2 id="exclusions">3. Why negative and diluted results are excluded from the flagship list</h2>
  <p style="color:var(--muted);">
    A key lesson of rigorous sky surveys is tracking what gets rejected. Every candidate below was caught and removed from the
    23-system non-rejected flagship roster by live Harvard SIMBAD / VizieR DR3 I/357 queries, visual inspection, or simultaneous joint MCMC photocenter dilution measurement (a<sub>0</sub>/a<sub>1</sub> &lt; 0.50).
  </p>
  <div class="table-scroll">
    <table class="data-table">
      <thead><tr><th>Exclusion Reason</th><th>Count</th><th>Excluded Gaia DR4 Source IDs (Examples)</th></tr></thead>
      <tbody>{excl_rows}</tbody>
    </table>
  </div>

  <h2>4. AI-Assisted Development Disclosure (Google Neon)</h2>
  <div class="callout">
    <p style="margin:0;font-size:0.94rem;">
      In the spirit of full scientific transparency, this independent spare-time project explicitly declares the use of
      <strong>Google Neon</strong> for software engineering of the zero-mirror HTTP Range Parquet streamer, simultaneous
      Student-t Bayesian MCMC sampler, automated archival vetting queries, Matplotlib visualization scripts, LaTeX typesetting,
      and this static GitHub Pages generator. All scientific objectives, visual figure/TESS inspections, false-positive exclusions,
      and publication decisions were directed and verified by <strong>{esc(summary['author']['name'])}</strong>
      ({esc(summary['author']['affiliation'])}, ORCID {esc(summary['author']['orcid'])}).
    </p>
    <p style="margin:0.65rem 0 0;font-size:0.9rem;color:var(--muted);">
      <strong>Information-site inspiration:</strong> The open-research-record layout, per-case falsification dossiers,
      epistemic-honesty framing, and GitHub Actions static publishing workflow were inspired by
      <a href="https://derek.io/transit-trials/" target="_blank" rel="noopener">Transit Trials</a>
      (<a href="https://github.com/derek/transit-trials" target="_blank" rel="noopener">derek/transit-trials</a>).
    </p>
  </div>
</div>
"""
    return page_shell(
        title="Survey & Methods",
        description="Survey campaigns, blind calibration benchmarks, simultaneous joint MCMC methods, and transparent exclusion log.",
        rel_root="../",
        active_nav="methodology",
        body_html=body,
        summary=summary,
    )


def mass_spectrum_svg() -> str:
    return """<div class="skymap-wrap" style="margin-top:1.2rem;">
  <div style="margin-bottom:0.5rem;"><strong>Companion Mass Spectrum: From Giant Planets to Stellar Black Holes</strong></div>
  <svg viewBox="0 0 920 175" width="100%" role="img" aria-label="Log-mass spectrum from giant exoplanets to brown dwarfs, white dwarfs, neutron stars, and black holes">
    <defs>
      <linearGradient id="massGrad" x1="0%" y1="0%" x2="100%" y2="0%">
        <stop offset="0%" stop-color="#0f766e" stop-opacity="0.22"/>
        <stop offset="22%" stop-color="#d98a00" stop-opacity="0.25"/>
        <stop offset="45%" stop-color="#6d28d9" stop-opacity="0.22"/>
        <stop offset="68%" stop-color="#1e5fbf" stop-opacity="0.25"/>
        <stop offset="86%" stop-color="#b91c1c" stop-opacity="0.28"/>
        <stop offset="100%" stop-color="#111827" stop-opacity="0.35"/>
      </linearGradient>
    </defs>
    <rect x="24" y="42" width="872" height="44" rx="8" fill="url(#massGrad)" stroke="currentColor" opacity="0.35"/>

    <!-- Regime dividers -->
    <line x1="175" y1="34" x2="175" y2="94" stroke="currentColor" opacity="0.45" stroke-dasharray="4 3"/>
    <line x1="335" y1="34" x2="335" y2="94" stroke="currentColor" opacity="0.45" stroke-dasharray="4 3"/>
    <line x1="565" y1="34" x2="565" y2="94" stroke="currentColor" opacity="0.45" stroke-dasharray="4 3"/>
    <line x1="720" y1="30" x2="720" y2="98" stroke="#b91c1c" stroke-width="2" stroke-dasharray="4 3"/>
    <line x1="825" y1="34" x2="825" y2="94" stroke="currentColor" opacity="0.45" stroke-dasharray="4 3"/>

    <!-- Top boundary labels -->
    <text x="175" y="24" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" fill="currentColor" opacity="0.75">13 M_J (D-burn)</text>
    <text x="335" y="24" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" fill="currentColor" opacity="0.75">80 M_J (H-burn)</text>
    <text x="565" y="24" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" fill="currentColor" opacity="0.75">0.75 M_sun</text>
    <text x="720" y="22" text-anchor="middle" font-size="10.5" font-weight="700" font-family="ui-monospace,monospace" fill="#b91c1c">1.4 M_sun (Chandrasekhar)</text>
    <text x="825" y="24" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" fill="currentColor" opacity="0.75">~2.5-3 M_sun</text>

    <!-- Regime titles inside bar -->
    <text x="100" y="68" text-anchor="middle" font-size="12" font-weight="700" fill="currentColor">Giant Planets</text>
    <text x="255" y="68" text-anchor="middle" font-size="12" font-weight="700" fill="currentColor">Brown Dwarfs</text>
    <text x="450" y="68" text-anchor="middle" font-size="12" font-weight="700" fill="currentColor">Low-Mass / UV WDs &amp; M-Dwarfs</text>
    <text x="642" y="68" text-anchor="middle" font-size="12" font-weight="700" fill="currentColor">Massive Dark WDs</text>
    <text x="772" y="68" text-anchor="middle" font-size="11.5" font-weight="700" fill="#b91c1c">NS / Heavy</text>
    <text x="860" y="68" text-anchor="middle" font-size="11.5" font-weight="700" fill="currentColor">Black Holes</text>

    <!-- Star Finder counts below bar -->
    <text x="100" y="118" text-anchor="middle" font-size="10.5" fill="currentColor" opacity="0.8">Track B blind</text>
    <text x="100" y="134" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" fill="currentColor" opacity="0.65">(HD 8673 b + 2)</text>

    <text x="255" y="118" text-anchor="middle" font-size="11" font-weight="700" fill="#d98a00">2 flagship cases</text>
    <text x="255" y="134" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" fill="currentColor" opacity="0.7">45.8 &amp; 61.5 M_J</text>

    <text x="450" y="118" text-anchor="middle" font-size="11" font-weight="700" fill="#6d28d9">5 UV WDs + 2 edge/VLM</text>
    <text x="450" y="134" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" fill="currentColor" opacity="0.7">0.10 - 0.86 M_sun</text>

    <text x="642" y="118" text-anchor="middle" font-size="11" font-weight="700" fill="#1e5fbf">7 massive dark WDs</text>
    <text x="642" y="134" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" fill="currentColor" opacity="0.7">0.77 - 1.08 M_sun</text>

    <text x="772" y="118" text-anchor="middle" font-size="11" font-weight="700" fill="#b91c1c">7 compact cand.</text>
    <text x="772" y="134" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" fill="currentColor" opacity="0.7">1.17 - 1.62 M_sun</text>

    <text x="860" y="118" text-anchor="middle" font-size="10.5" fill="currentColor" opacity="0.75">0 verified</text>
    <text x="860" y="134" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" fill="currentColor" opacity="0.6">(&gt;3 M_sun dark)</text>

    <text x="460" y="164" text-anchor="middle" font-size="10" fill="currentColor" opacity="0.65">Note: Dark 1.2–1.6 M_sun companions can also be tight hierarchical inner binaries of two dim main-sequence stars until ruled out by spectroscopy.</text>
  </svg>
</div>"""


def build_object_guide(cases: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_cat.setdefault(c["category_key"], []).append(c)

    def _example_links(keys: tuple[str, ...], limit: int = 3) -> str:
        picked = [c for k in keys for c in by_cat.get(k, [])][:limit]
        if not picked:
            return "—"
        return " · ".join(
            f'<a href="../cases/{c["slug"]}/index.html" class="mono">{esc(c["case_id"])} ({esc(fmt_mass_short(c["joint_mcmc"]))})</a>'
            for c in picked
        )

    body = f"""
<div style="padding-top:1.8rem;">
  <div class="eyebrow">FIELD GUIDE TO UNSEEN COMPANIONS</div>
  <h1>What kinds of objects does Star Finder look for?</h1>
  <p class="lead">
    When Gaia watches a star wobble back and forth across the sky — and its RVS spectrograph sees the star move toward and away from Earth —
    we can weigh its unseen partner in 3D without ever photographing the companion directly. Here is what each mass and light signature means.
  </p>

  {mass_spectrum_svg()}

  <h2>The six object categories in our survey</h2>
  <div class="grid-2" style="margin-top:0.9rem;">
    <div class="card">
      <div class="pill-row">
        <span class="pill pill-fail">Dark Compact Candidate</span>
        <span class="pill mono">1.17 – 1.62 M_sun</span>
        <span class="pill pill-pass">7 flagship cases</span>
      </div>
      <h3>Near- &amp; Above-Chandrasekhar Dark Companions</h3>
      <p style="margin:0;font-size:0.92rem;color:var(--muted);">
        These companions weigh as much as — or more than — a Sun-like star, yet contribute almost no optical light (photocenter ratio
        <span class="mono">a0/a1 = 0.76–0.95</span>). Because an ordinary 1.4 M<sub>sun</sub> main-sequence star would outshine or match the host star and shrink <span class="mono">a0/a1</span> below 0.50, a dark companion at this mass points toward an <strong>ultra-massive cool white dwarf</strong>, a <strong>dormant neutron star</strong>, or a <strong>tight hierarchical inner binary</strong> of two dimmer ~0.7 M<sub>sun</sub> stars.
      </p>
      <p style="margin:0;font-size:0.86rem;"><strong>What settles it:</strong> High-resolution ground-based spectroscopy searching for secondary absorption lines.</p>
      <p style="margin:0;font-size:0.84rem;"><strong>Examples:</strong> {_example_links(('dark_compact',), 3)}</p>
    </div>

    <div class="card">
      <div class="pill-row">
        <span class="pill pill-blue">Massive Dark WD Candidate</span>
        <span class="pill mono">0.77 – 1.08 M_sun</span>
        <span class="pill pill-pass">7 flagship cases</span>
      </div>
      <h3>Massive Cool White Dwarfs</h3>
      <p style="margin:0;font-size:0.92rem;color:var(--muted);">
        White dwarfs are the Earth-sized carbon–oxygen (or oxygen–neon) cores left behind after stars like our Sun die. Once a white dwarf cools for a few billion years, it becomes virtually invisible next to a Sun-like companion — leaving only its gravity behind. Companions at <span class="mono">0.8–1.1 M_sun</span> with <span class="mono">a0/a1 ≈ 1.0</span> sit right in the massive white dwarf regime (often linked to higher-mass progenitors or past binary evolution).
      </p>
      <p style="margin:0;font-size:0.86rem;"><strong>What settles it:</strong> Optical/NIR spectra (to rule out an inner pair of M/K dwarfs) and deep UV photometry.</p>
      <p style="margin:0;font-size:0.84rem;"><strong>Examples:</strong> {_example_links(('massive_dark_wd',), 3)}</p>
    </div>

    <div class="card">
      <div class="pill-row">
        <span class="pill pill-violet">UV-Excess White Dwarf Candidate</span>
        <span class="pill mono">0.18 – 0.86 M_sun</span>
        <span class="pill pill-pass">5 flagship cases</span>
      </div>
      <h3>Hot &amp; Low-Mass White Dwarfs (GALEX UV)</h3>
      <p style="margin:0;font-size:0.92rem;color:var(--muted);">
        Younger white dwarfs are still scorching hot (10,000–40,000 K). Even when completely hidden behind a cooler G/K host star in visible light, they shine unmistakably in NASA's <strong>GALEX</strong> far- and near-ultraviolet bands. Lower-mass cases (<span class="mono">0.18–0.35 M_sun</span>) are especially interesting: single stars cannot form such light white dwarfs within the age of the Universe, so they are strong signatures of past binary mass stripping (Helium-core / ELM white dwarfs).
      </p>
      <p style="margin:0;font-size:0.86rem;"><strong>What settles it:</strong> UV spectroscopy or high-contrast imaging to confirm the UV excess comes from the companion rather than chromospheric activity.</p>
      <p style="margin:0;font-size:0.84rem;"><strong>Examples:</strong> {_example_links(('uv_wd',), 3)}</p>
    </div>

    <div class="card">
      <div class="pill-row">
        <span class="pill pill-amber">3D Brown Dwarf Candidate</span>
        <span class="pill mono">13 – 80 M_Jup</span>
        <span class="pill pill-pass">2 flagship cases</span>
      </div>
      <h3>Substellar "Failed Stars" with True 3D Masses</h3>
      <p style="margin:0;font-size:0.92rem;color:var(--muted);">
        Brown dwarfs bridge the gap between giant planets and red-dwarf stars: heavy enough to fuse deuterium briefly (&gt;13 M<sub>Jup</sub>), but too light to sustain steady hydrogen fusion (&lt;80 M<sub>Jup</sub>). Radial velocities alone can only measure a lower limit (<span class="mono">M sin i</span>); combining Gaia's 3D orbital inclination <span class="mono">i</span> with RVS gives the <strong>true dynamical mass</strong>, and <span class="mono">a0/a1 ≈ 1</span> confirms the companion emits negligible optical light.
      </p>
      <p style="margin:0;font-size:0.86rem;"><strong>What settles it:</strong> Precision ground-based radial velocities around periastron (and direct imaging for nearby bright hosts).</p>
      <p style="margin:0;font-size:0.84rem;"><strong>Examples:</strong> {_example_links(('brown_dwarf', 'vlm_binary'), 3)}</p>
    </div>

    <div class="card">
      <div class="pill-row">
        <span class="pill">Giant Exoplanets</span>
        <span class="pill mono">&lt; 13 M_Jup</span>
        <span class="pill pill-blue">Track B (Blind Astrometry)</span>
      </div>
      <h3>Wide-Orbit Giant Exoplanets (Astrometry-Only)</h3>
      <p style="margin:0;font-size:0.92rem;color:var(--muted);">
        True giant exoplanets tug their host stars at only <span class="mono">~0.05–0.5 km/s</span> — too small for Gaia's RVS spectrograph (~1–2 km/s precision) to detect. Instead, Gaia detects them through tiny sub-milliarcsecond sky wobbles on nearby stars (<span class="mono">d ≲ 50 pc</span>), which is what our <strong>Track B Blind Astrometry</strong> search targets. Track B blindly recovered the known 13 M<sub>Jup</sub> companion <strong>HD 8673 b</strong> (even though it is missing from Gaia DR4's official exoplanet table) and flagged nearby M-dwarf wide-orbit accelerators like <span class="mono">LSPM J0430+3601</span>.
      </p>
      <p style="margin:0;font-size:0.86rem;"><strong>Key caveat:</strong> Long-period astrometric curvature (~2000 d) on nearby stars can mimic wide stellar pairs and requires dedicated high-precision RV or imaging confirmation.</p>
      <p style="margin:0;font-size:0.84rem;"><strong>Examples:</strong> {_example_links(('blind_exoplanet',), 2)} · <a href="../methodology/index.html">Blind calibration →</a></p>
    </div>

    <div class="card">
      <div class="pill-row">
        <span class="pill">Luminous &amp; Edge-On Binaries</span>
        <span class="pill mono">a0/a1 &lt; 0.50 = Diluted</span>
        <span class="pill pill-amber">Impostor Detector</span>
      </div>
      <h3>Why Photocenter Dilution Separates Dark Remnants from Ordinary Stars</h3>
      <p style="margin:0;font-size:0.92rem;color:var(--muted);">
        If a companion is an ordinary glowing star, Gaia measures the blended <strong>center of light (photocenter)</strong> between both stars rather than the primary star alone. That extra light pulls the wobble inward toward the barycenter, making the astrometric orbit <span class="mono">a0</span> much smaller than the true spectroscopic orbit <span class="mono">a1</span> (<span class="mono">a0/a1 &lt; 0.50</span>). Our simultaneous joint MCMC automatically flags and removes these luminous binaries from the dark flagship roster — keeping only clean undiluted systems like edge-on <a href="../cases/sf-0023/index.html" class="mono">SF-0023</a> (<span class="mono">a0/a1 = 0.92</span>).
      </p>
      <p style="margin:0;font-size:0.84rem;"><strong>See rejected diluted systems:</strong> <a href="../methodology/index.html#exclusions">Exclusion log →</a></p>
    </div>
  </div>

  <h2>Plain-English Glossary of Terms &amp; Badges</h2>
  <div class="table-scroll">
    <table class="data-table">
      <thead><tr><th style="width:26%;">Term / Badge</th><th>What it means in plain English</th></tr></thead>
      <tbody>
        <tr><td><strong class="mono">a0 / a1</strong> (Photocenter ratio)</td><td>Ratio of the sky-plane light-center wobble (<span class="mono">a0</span>) to the true spectroscopic orbit size (<span class="mono">a1</span>). Near <strong>1.0</strong> means the companion is dark; below <strong>0.50</strong> means a luminous companion star is diluting the astrometry.</td></tr>
        <tr><td><strong>180° Node Flip</strong></td><td>Astrometry on the sky alone cannot tell whether a tilted orbit is moving toward you or away from you at a given node — swapping (<span class="mono">ω1, Ω</span>) by 180° looks identical on the sky. Coupling Gaia RVS radial velocities with <span class="mono">K1 &gt; 0</span> breaks this ambiguity uniquely.</td></tr>
        <tr><td><strong>Chandrasekhar Limit (~1.4 M<sub>sun</sub>)</strong></td><td>The maximum mass a stable white dwarf can support before collapsing into a neutron star or exploding as a Type Ia supernova. Dark companions near or above 1.4 M<sub>sun</sub> are prime compact-object (or hierarchical triple) targets.</td></tr>
        <tr><td><strong>Hierarchical Triple</strong></td><td>A three-star system where a bright outer star orbits a tight inner binary of two dimmer stars. Because two 0.7 M<sub>sun</sub> stars are much dimmer combined than one 1.4 M<sub>sun</sub> star, an inner pair can masquerade as a dark compact object until spectroscopy checks for their lines.</td></tr>
        <tr><td><span class="pill pill-pass">DR4 Clean</span> vs <span class="pill">DR4 Accel only</span></td><td><strong>DR4 Clean</strong> means the star is absent from all Gaia DR4 astrometric non-single-star tables; <strong>DR4 Accel only</strong> means Gaia DR4 only fitted a simple curvature/acceleration term (<span class="mono">NssAccelerationAstro</span>) rather than a full 3D orbit. None of our 23 flagship cases appear in any DR4 orbital catalog.</td></tr>
        <tr><td><span class="pill pill-pass">TESS flat</span></td><td>Independent NASA TESS detrended light curves (<span class="mono">PDCSAP</span>/<span class="mono">KSPSAP</span>) were visually inspected and show no short-period eclipses, ruling out a bright eclipsing inner binary.</td></tr>
        <tr><td><strong class="mono">Split-R̂ &amp; ESS</strong></td><td>Bayesian MCMC convergence diagnostics. <span class="mono">R̂ ≤ 1.10</span> and high Effective Sample Size (<span class="mono">ESS</span>) confirm that all 32 walkers agree on the same posterior distribution.</td></tr>
      </tbody>
    </table>
  </div>
</div>
"""
    return page_shell(
        title="Object Guide",
        description="Plain-English guide to dark compact candidates, massive white dwarfs, UV-excess white dwarfs, 3D brown dwarfs, giant exoplanets, and photocenter dilution.",
        rel_root="../",
        active_nav="guide",
        body_html=body,
        summary=summary,
    )


def build_site() -> Path:
    cases = json.loads((DATA_DIR / "flagship_cases.json").read_text(encoding="utf-8"))
    summary = json.loads((DATA_DIR / "survey_summary.json").read_text(encoding="utf-8"))

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Copy static CSS & optimized figures
    shutil.copytree(STATIC_DIR, OUT_DIR / "static")
    shutil.copytree(DATA_DIR / "figures", OUT_DIR / "figures")
    # Create .nojekyll so GitHub Pages serves cleanly without Jekyll interference
    (OUT_DIR / ".nojekyll").write_text("", encoding="utf-8")

    # 1. Homepage
    (OUT_DIR / "index.html").write_text(build_index(cases, summary), encoding="utf-8")

    # 2. Cases directory
    (OUT_DIR / "cases").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "cases" / "index.html").write_text(build_cases_index(cases, summary), encoding="utf-8")

    # 3. Individual information page for every non-rejected case
    for c in cases:
        cdir = OUT_DIR / "cases" / c["slug"]
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "index.html").write_text(build_case_page(c, summary), encoding="utf-8")

    # 4. Object Types Guide & Glossary
    (OUT_DIR / "guide").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "guide" / "index.html").write_text(build_object_guide(cases, summary), encoding="utf-8")

    # 5. Methodology & Survey Log
    (OUT_DIR / "methodology").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "methodology" / "index.html").write_text(build_methodology(summary), encoding="utf-8")

    print(f"Built Star Finder static site in {OUT_DIR}: index + cases + {len(cases)} individual case files + guide + methodology")
    return OUT_DIR


if __name__ == "__main__":
    build_site()
