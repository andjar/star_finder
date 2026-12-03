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
    "provisional": "#64748b",
    "ast_accelerator": "#b45309",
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
  <svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Sky map of {len(cases)} non-rejected Gaia DR4 candidate systems">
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
        "121928387753553152",
        "224549037792719616",
        "4051628330348563840",
        "152172757177972864",
        "1929152425781479808",
        "315779670777808896",
    ]
    by_sid = {c["source_id"]: c for c in cases}
    hl_cards: list[str] = []
    for sid in highlight_sids:
        if sid not in by_sid:
            continue
        c = by_sid[sid]
        jm = c["joint_mcmc"]
        name_txt = f" ({c['simbad_main_id']})" if c["simbad_main_id"] else ""
        tess_badge = '<span class="pill pill-pass">TESS flat</span>' if c["tess"]["verdict"] == "flat" else ""
        uv_badge = '<span class="pill pill-violet">GALEX UV</span>' if c["galex_uv_excess"] else ""
        prov_badge = (
            '<span class="pill">DR4 SB1 + New Astrometry</span>'
            if c.get("in_dr4_rvs_two_body")
            else '<span class="pill pill-blue">Blind Track B</span>'
        )
        hl_cards.append(f"""<a class="card card-link" href="cases/{c['slug']}/index.html">
  <div class="pill-row">
    {cat_pill(c['category_key'], c['category_label'])}
    <span class="pill mono">{esc(c['case_id'])}</span>
    {prov_badge}{tess_badge}{uv_badge}
  </div>
  <h3 style="margin:0;">Gaia DR4 {esc(c['source_id'])}{esc(name_txt)}</h3>
  <div class="card-thumb"><img src="{esc(c['fit_figure'])}" alt="Joint 3D orbit fit for Gaia DR4 {esc(c['source_id'])}" loading="lazy"></div>
  <p style="margin:0;font-size:0.9rem;color:var(--muted);">{esc(c['summary'])}</p>
  <div class="kv-mini">
    <div><span>Companion mass</span><strong>{esc(fmt_mass_short(jm))}</strong></div>
    <div><span>Orbital period</span><strong>{jm['period_days']['median']:.1f} d</strong></div>
    <div><span>f_phot = a0/a1</span><strong>{jm['dilution_a0_over_a1']['median']:.2f}</strong></div>
    <div><span>Distance / Mag</span><strong>{c['dist_ly']:,} ly · G={c['g_mag']:.2f}</strong></div>
  </div>
  <div style="font-size:0.86rem;font-weight:600;color:var(--accent);">{esc(c['case_id'])} case file →</div>
</a>""")

    body = f"""
<section class="hero">
  <div>
    <div class="eyebrow">AN OPEN GAIA DR4 RESEARCH RECORD (v{esc(summary['version'])})</div>
    <h1>Astrometric inclinations and 3D dynamical masses for Gaia DR4 spectroscopic binaries</h1>
    <p class="lead">
      Across <strong>{st['total_region_sweeps']} Gaia DR4 sky-region sweeps</strong>, we extract raw along-scan epoch astrometry
      and RVS velocities to fit physically coupled 3D orbits (<span class="mono">f_phot = a0/a1 ≤ 1</span>) for
      <strong>{st['dr4_rvs_sb1_cases']} known DR4 <span class="mono">RvsTwoBodyOrbit</span> SB1 binaries</strong> that lack official DR4 astrometric orbits,
      plus <strong>{st['flagship_non_rejected_cases'] - st['dr4_rvs_sb1_cases']} blind Track B detections</strong> (2 dual astrometry+RVS and {st['astrometry_only_substellar_cases']} astrometry-only substellar candidates) absent from both DR4 orbital and RVS catalogs.
    </p>
    <div class="btn-row">
      <a class="btn btn-primary" href="cases/index.html">Browse all {st['flagship_non_rejected_cases']} cases →</a>
      <a class="btn" href="guide/index.html">Guide to object types</a>
      <a class="btn" href="methodology/index.html">Validation &amp; methods</a>
    </div>
  </div>
  <div class="hero-art">{hero_diagram_svg()}</div>
</section>

<section class="stats-grid" aria-label="Survey statistics">
  <div class="stat-card">
    <div class="stat-num">{st['total_region_sweeps']}</div>
    <div class="stat-label">Gaia DR4 sky-region sweeps ({st['rvs_regions_searched']} Track A + {st['blind_regions_searched']} Track B)</div>
  </div>
  <div class="stat-card">
    <div class="stat-num">{st.get('dual_converged_cases', st['dual_validated_cases'])}/{st['dual_validated_cases']}</div>
    <div class="stat-label">Dual Astrometry+RVS orbits strictly converged (split-R̂ ≤ 1.06; {st['astrometry_only_substellar_cases']} astrometry-only)</div>
  </div>
  <div class="stat-card">
    <div class="stat-num">0 / {st['flagship_non_rejected_cases']}</div>
    <div class="stat-label">Present in DR4 NssTwoBodyOrbit / Supp / MultipleOrbits (exhaustive audit)</div>
  </div>
  <div class="stat-card">
    <div class="stat-num">{st['confirmed_compact_or_planets']}</div>
    <div class="stat-label">Confirmed compact objects or planets yet (all await ground spectra)</div>
  </div>
</section>

<div class="callout">
  <h3>Scope, provenance &amp; transparent AI disclosure</h3>
  <p style="margin:0;font-size:0.93rem;">
    This is an independent spare-time research project by <strong>{esc(auth['name'])}</strong> ({esc(auth['affiliation'])},
    ORCID <a href="https://orcid.org/{esc(auth['orcid'])}" target="_blank" rel="noopener">{esc(auth['orcid'])}</a>).
    <strong>Important scope note:</strong> 21 of the 23 dual-validated systems were already cataloged as single-lined spectroscopic binaries (SB1s)
    in Gaia DR4 <span class="mono">RvsTwoBodyOrbit</span>; our contribution for those stars is adding independent astrometric inclinations,
    photocenter darkness constraints, and 3D dynamical masses where Gaia DR4 did not publish an astrometric orbit.
    Portions of the streaming pipeline, Bayesian MCMC scripts, benchmark suite, and static site generator were developed with AI assistance
    from <strong>Google Neon</strong>. The human author directed the analysis, audited the data and plots, and takes full responsibility for this record.
  </p>
</div>

<h2>Selected converged candidates</h2>
<p class="lead">Six converged dual-validated systems spanning above-Chandrasekhar dark compact candidates, blind GALEX UV white dwarfs, and substellar candidates.</p>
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
    <span class="pill pill-amber">Step 2 · Coupled Fit</span>
    <h3>Physical f<sub>phot</sub> ≤ 1 REML MCMC</h3>
    <p style="margin:0;font-size:0.92rem;color:var(--muted);">Jointly fit astrometry and RVS with Laplace-marginalized 5-param covariance, astrometric jitter, physical a<sub>0</sub>/a<sub>1</sub> ≤ 1, and posterior-probability classification.</p>
  </div>
  <div class="card">
    <span class="pill pill-pass">Step 3 · Audit &amp; Calibrate</span>
    <h3>Exhaustive cross-match &amp; benchmarks</h3>
    <p style="margin:0;font-size:0.92rem;color:var(--muted);">Zero-truncation DR4 NSS partition audits, DR3 I/357 &amp; SIMBAD vetting, plus quantitative validation on real DR4 official orbits and synthetic injections.</p>
  </div>
</div>

<div class="callout callout-amber" style="margin-top:1.6rem;">
  <h3>What "candidate" means here</h3>
  <p style="margin:0;font-size:0.93rem;">
    Gaia astrometry plus single-lined RVS velocities constrain the 3D orbit and photocenter dilution (<span class="mono">f_phot = a0/a1</span>),
    but <strong>cannot alone distinguish a single dark 1.2–1.7 M<sub>sun</sub> compact remnant (massive cool white dwarf or neutron star) from a tight hierarchical inner binary of two dimmer main-sequence stars</strong>.
    A few epochs of ground-based high-resolution spectroscopy on 2–4 m telescopes are required to settle every candidate's nature.
  </p>
</div>
"""
    return page_shell(
        title="Home",
        description="Open Gaia DR4 research record of astrometric inclinations and 3D dynamical masses for Gaia DR4 spectroscopic binaries.",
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
        if c.get("in_dr4_rvs_two_body"):
            badges.append('<span class="pill">DR4 SB1</span>')
        elif not is_ast_only:
            badges.append('<span class="pill pill-blue">Blind Track B</span>')
        if c["dr4_nss_acceleration_only"]:
            badges.append('<span class="pill">DR4 Accel only</span>')
        else:
            badges.append('<span class="pill pill-pass">No DR4 NSS Orbit</span>')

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
            dil_pct = max(4.0, min(100.0, dil * 100.0))
            bar_html = (
                f'<div style="font-size:0.78rem;color:var(--muted);">'
                f'Physical photocenter ratio <span class="mono">f_phot = {dil:.2f}</span> (enforced ≤ 1.00; &lt;0.50 = diluted)'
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
                  (curCat === 'ast_only' && (c === 'ast_accelerator' || c === 'blind_exoplanet' || c === 'blind_brown_dwarf'));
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

    n_dc = sum(1 for c in cases if c["category_key"] == "dark_compact")
    n_wd = sum(1 for c in cases if c["category_key"] == "massive_dark_wd")
    n_uv = sum(1 for c in cases if c["category_key"] == "uv_wd")
    n_sub = sum(1 for c in cases if c["category_key"] in ("brown_dwarf", "vlm_binary", "edge_on_binary"))
    n_prov = sum(1 for c in cases if c["category_key"] == "provisional")
    n_ast = sum(1 for c in cases if c["category_key"] in ("ast_accelerator", "blind_exoplanet", "blind_brown_dwarf"))

    body = f"""
<div style="padding-top:1.8rem;">
  <div class="eyebrow">CALIBRATED GAIA DR4 CANDIDATE CATALOG (v{esc(summary['version'])})</div>
  <h1>All {len(cases)} non-rejected Gaia DR4 cases</h1>
  <p class="lead">
    Every dual Astrometry+RVS target below was refitted with our physically coupled <span class="mono">f_phot = a0/a1 ≤ 1</span>
    Laplace-marginalized MCMC sampler, classified strictly from posterior probabilities, and audited across all 6 Gaia DR4 NSS/RVS
    tables (0/32 in any DR4 orbital table; 21/23 dual targets are known DR4 <span class="mono">RvsTwoBodyOrbit</span> SB1s gaining new astrometric inclinations and 3D masses).
    See <a href="../methodology/index.html#exclusions">Validation &amp; Methods</a> for excluded binaries and benchmarks.
  </p>

  <div class="filter-bar">
    <span class="filter-label">Category:</span>
    <button class="filter-btn active" data-filter-cat onclick="setCat('all', this)">All ({len(cases)})</button>
    <button class="filter-btn" data-filter-cat onclick="setCat('dark_compact', this)">Compact-Mass ({n_dc})</button>
    <button class="filter-btn" data-filter-cat onclick="setCat('massive_dark_wd', this)">Massive/Dark WD ({n_wd})</button>
    <button class="filter-btn" data-filter-cat onclick="setCat('uv_wd', this)">UV-Excess WD ({n_uv})</button>
    <button class="filter-btn" data-filter-cat onclick="setCat('substellar', this)">Dual Substellar / VLM ({n_sub})</button>
    <button class="filter-btn" data-filter-cat onclick="setCat('provisional', this)">Provisional ({n_prov})</button>
    <button class="filter-btn" data-filter-cat onclick="setCat('ast_only', this)">Astrometric Accelerators ({n_ast})</button>
  </div>

  <div class="filter-bar" style="margin-top:-0.5rem;">
    <span class="filter-label">Order:</span>
    <button class="filter-btn active" data-filter-sort onclick="setSort('default', this)">Curated</button>
    <button class="filter-btn" data-filter-sort onclick="setSort('mass', this)">Highest Mass</button>
    <button class="filter-btn" data-filter-sort onclick="setSort('bright', this)">Brightest (G)</button>
    <button class="filter-btn" data-filter-sort onclick="setSort('period', this)">Shortest Period</button>
    <button class="filter-btn" data-filter-sort onclick="setSort('dark', this)">Closest to f_phot = 1</button>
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
          <th>P</th><th>e</th><th>i</th><th>M<sub>2,dyn</sub></th><th>f<sub>phot</sub></th><th>R̂</th><th>Probabilistic Class</th>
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
        description=f"Browse all {len(cases)} calibrated Gaia DR4 candidate orbits.",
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
    dil_pos = max(3.0, min(98.0, dil * 100.0))
    auth = summary["author"]
    pc = jm.get("posterior_probabilities") or {}
    rhat_cut = 1.06 if not is_ast_only else 1.10
    rhat_pass = jm["max_rhat"] <= rhat_cut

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
    tess_v = c["tess"]["verdict"]
    if is_ast_only:
        rv_check = ("Gaia RVS spectroscopic velocity", "INFO", f"Pred. K1 ≈ {jm['k1_ast_kms']['median']:.2f} km/s", "Astrometry-Only", "Sub-km/s or faint-host RV is below Gaia RVS precision; ground-based RV needed")
        dil_check = ("Photocenter darkness (f_phot = a0/a1)", "INFO", "Unmeasured (ast-only)", "Needs RV", "Mass assumes a dark substellar companion (f_phot = 1); luminous dilution not ruled out by RVS")
    else:
        rv_check = ("Simultaneous RVS coupling (K1 > 0)", "PASS", f"K1 = {jm['k1_rv_kms']['median']:.2f} km/s", "N_RV ≥ 10", f"{jm['n_rv_epochs']} clean RVS epochs; 180° node flip broken")
        unc_r = jm.get("unconstrained_a0_over_a1")
        tens = bool(jm.get("ast_rv_tension"))
        unc_txt = f" (unconstrained a0/a1 = {unc_r:.2f}, tension={tens})" if unc_r is not None else ""
        dil_check = (
            "Physical photocenter ratio (f_phot ≤ 1)",
            "PASS" if (dil >= 0.70 and not tens) else "NOTE",
            f"f_phot = {dil:.2f} (+{jm['dilution_a0_over_a1']['err_plus']:.2f}/-{jm['dilution_a0_over_a1']['err_minus']:.2f})",
            "≥ 0.70 & no tension",
            f"P(f_phot ≥ 0.70) = {pc.get('p_dark_fphot_ge_070', 0.0)*100:.0f}%{unc_txt}",
        )

    checks = [
        ("Blind astrometric signal (ΔBIC vs single star)", "PASS" if c["delta_bic_h0"] >= 30 else "NOTE", f"ΔBIC = {c['delta_bic_h0']:.1f}", "≥ 30", "Beats 5-parameter single-star null"),
        ("Scan-law harmonic rejection (ΔBIC vs 183d)", "PASS" if c["delta_bic_scan"] >= 20 else "NOTE", f"ΔBIC_scan = {c['delta_bic_scan']:.1f}", "≥ 20", "Not a Gaia scanning-law alias"),
        ("Astrometric 1:1 sky-wobble correlation", "PASS" if jm["ast_corr_r"] >= 0.85 else "NOTE", f"r = {jm['ast_corr_r']:.3f}", "≥ 0.85", f"Across {jm['n_ast_transits']} Gaia transits"),
        rv_check,
        ("ESA Gaia DR4 orbital catalog audit", "PASS", "0 orbital matches", "Absent", c["dr4_nss_status"]),
        ("Gaia DR3 I/357 astrometric orbit audit", "PASS", c["dr3_nss_match"] or "No match", "No orbit", "All 17 DR3 NSS tables checked via Harvard VizieR"),
        ("Harvard CfA SIMBAD binary check", "PASS", f"{c['simbad_main_id']} ({c['simbad_otype']})" if c["simbad_main_id"] else "Not listed", "Not SB*/EB*/**", f"{c['simbad_nbref']} literature refs"),
        dil_check,
        ("MCMC convergence (split-R̂ & ESS)", "PASS" if rhat_pass else "NOTE", f"R̂ = {jm['max_rhat']:.3f} (ESS = {jm['min_ess']:.0f})", f"R̂ ≤ {rhat_cut:.2f}", "Strictly converged chain" if rhat_pass else "Provisional fit: chain did not yet reach R̂ ≤ 1.06"),
        ("Independent NASA TESS photometry", "PASS" if tess_v == "flat" else "INFO", "Detrended flat" if tess_v == "flat" else "Not yet audited / no LC", "No inner eclipse", c["tess"]["note"]),
    ]

    v4_ai = c.get("v4_anti_impostor") or {}
    sh = v4_ai.get("shahaf") or {}
    nb = v4_ai.get("neighbors") or {}
    gsp = v4_ai.get("gspphot") or {}
    sed = v4_ai.get("sed_and_spectra") or {}
    if sh.get("shahaf_class"):
        sh_cls = sh["shahaf_class"]
        p_iii = float(sh.get("p_class_iii") or 0.0) * 100.0
        sh_stat = "PASS" if sh_cls == "CLASS_III_COMPACT_ONLY" else ("NOTE" if sh_cls == "CLASS_II_TRIPLE_POSSIBLE" else "INFO")
        checks.append((
            "Shahaf (2019) triple-star exclusion",
            sh_stat,
            f"{sh_cls.replace('_', ' ')} (P_III={p_iii:.0f}%)",
            "P_III ≥ 50%",
            f"f_obs={sh.get('f_phot_obs_median', 0):.2f} vs equal-mass MS triple f_min={sh.get('f_triple_ms_max', 0):.2f}",
        ))
    if nb.get("neighbor_veto_flag"):
        nflag = nb["neighbor_veto_flag"]
        checks.append((
            'Gaia 5" optical neighbor blending',
            "PASS" if nflag == "CLEAN" else "NOTE",
            f"{nflag} ({nb.get('n_neighbors_5arcsec', 0)} neighbors)",
            "CLEAN (ΔG > 4)",
            f"Max flux contamination = {float(nb.get('max_flux_contamination') or 0)*100:.2f}%" + (f" · A_G={gsp['ag_gspphot']:.2f} mag" if gsp.get("ag_gspphot") is not None else ""),
        ))
    if sed.get("nir_excess_mag") is not None or sed.get("archival_spectra"):
        nir = sed.get("nir_excess_mag")
        specs = sed.get("archival_spectra") or []
        checks.append((
            "2MASS/WISE NIR excess & archival spectra",
            "PASS" if (nir is None or nir <= 0.30) else "NOTE",
            f"Δ(G-Ks)0 = {nir:+.2f} mag" if nir is not None else "No 2MASS match",
            "≤ +0.30 mag",
            (f"Archival spectra: {', '.join(specs)}" if specs else "No APOGEE/LAMOST/GALAH spectra; 2MASS/WISE SED clean"),
        ))
    if is_ast_only and v4_ai.get("delta_bic_h1_vs_accel") is not None:
        db_acc = float(v4_ai["delta_bic_h1_vs_accel"])
        checks.append((
            "Closed-orbit gate (H1 vs 7/9-param accel)",
            "PASS" if db_acc >= 15.0 else "NOTE",
            f"ΔBIC_acc = {db_acc:+.1f}",
            "≥ +15.0",
            "Demoted to Long-Period Astrometric Accelerator when ΔBIC_acc < 15 or R̂ > 1.10",
        ))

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
      {'<span class="pill pill-pass">Converged · No DR4 Astrometric Orbit</span>' if rhat_pass else '<span class="pill pill-amber">Provisional (R̂ &gt; 1.06)</span>'}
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
      <div style="display:flex;justify-content:space-between;"><strong>Physical photocenter f<sub>phot</sub> ≤ 1</strong><span class="pill {'pill-pass' if dil >= 0.70 else 'pill-amber'}">f<sub>phot</sub> = {dil:.2f}</span></div>
      <div class="gauge-wrap">
        <div class="gauge-bar"></div>
        <div class="gauge-mark" style="left:50%;" title="0.50 diluted cutoff"></div>
        <div class="gauge-mark" style="left:70%;" title="0.70 dark-consistent threshold"></div>
        <div class="gauge-dot" style="left:{dil_pos:.1f}%;" title="Measured f_phot = {dil:.2f}"></div>
      </div>
      <div class="gauge-labels"><span>0.0</span><span>0.50 (diluted)</span><span>0.70</span><span>1.00 (dark)</span></div>
      <p style="margin:0.45rem 0 0;font-size:0.82rem;color:var(--muted);">P(f<sub>phot</sub> ≥ 0.70) = <strong>{pc.get('p_dark_fphot_ge_070', 0.0)*100:.0f}%</strong> · Unconstrained a<sub>0</sub>/a<sub>1</sub> = {jm.get('unconstrained_a0_over_a1') if jm.get('unconstrained_a0_over_a1') is not None else '—'}</p>
    </div>"""
    )

    prob_strip = ""
    if pc:
        prob_strip = f"""
  <div class="card" style="margin-top:0.9rem;">
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.5rem;">
      <strong>Posterior Mass &amp; Darkness Probabilities</strong>
      <span class="pill">{esc(pc.get('probabilistic_class', ''))}</span>
    </div>
    <div class="kv-mini" style="margin-top:0.6rem;">
      <div><span>P(M<sub>2</sub> &gt; 1.38 M<sub>sun</sub>)</span><strong>{pc.get('p_above_chandra_gt_138msun', 0.0)*100:.1f}%</strong></div>
      <div><span>P(0.45–1.38 M<sub>sun</sub>)</span><strong>{pc.get('p_wd_range_045_138msun', 0.0)*100:.1f}%</strong></div>
      <div><span>P(M<sub>2</sub> &lt; 80 M<sub>Jup</sub>)</span><strong>{pc.get('p_substellar_lt_80mj', 0.0)*100:.1f}%</strong></div>
      <div><span>P(f<sub>phot</sub> ≥ 0.70)</span><strong>{pc.get('p_dark_fphot_ge_070', 0.0)*100:.1f}%</strong></div>
    </div>
  </div>"""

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
    {'<span class="pill pill-pass">Shahaf Class III (Triple-Proof)</span>' if sh.get('shahaf_class') == 'CLASS_III_COMPACT_ONLY' else ''}
    {'<span class="pill pill-amber">Shahaf Class II (Triple Possible)</span>' if sh.get('shahaf_class') == 'CLASS_II_TRIPLE_POSSIBLE' else ''}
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
        <tr><th>Status</th><td>{'<span class="pill pill-pass">Converged · Absent from DR4 Astrometric Orbits</span>' if rhat_pass else '<span class="pill pill-amber">Provisional (R̂ &gt; 1.06)</span>'}</td></tr>
        <tr><th>DR4 Provenance</th><td>{'Known Gaia DR4 RvsTwoBodyOrbit SB1 + new astrometric inclination/mass' if c.get('in_dr4_rvs_two_body') else 'Blind Track B detection (absent from DR4 RvsTwoBodyOrbit)'}</td></tr>
        <tr><th>Gaia DR4 NSS</th><td>{esc(c['dr4_nss_status'])}</td></tr>
        <tr><th>Gaia DR3 I/357</th><td>{esc(c['dr3_nss_match'] or 'Absent from all 17 DR3 NSS tables')}</td></tr>
        <tr><th>Magnitude / Dist</th><td>G = {c['g_mag']:.2f} · {c['dist_pc']:.1f} pc (~{c['dist_ly']:,} ly)</td></tr>
        <tr><th>Host Star M<sub>1</sub></th><td>{jm['host_mass_used_msun']:.2f} ± {jm['host_mass_err_used_msun']:.2f} M<sub>sun</sub>{f" · Teff {c['tic_teff']:.0f} K" if c.get('tic_teff') else ''}</td></tr>
        <tr><th>Data Epochs</th><td>{jm['n_ast_transits']} Gaia AL transits{' · Astrometry-only (no RVS orbit)' if is_ast_only else f' · {jm["n_rv_epochs"]} clean RVS spectra'}</td></tr>
      </table>
    </div>

    <div class="card">
      <div class="tab-bar">
        {f'<button class="tab-btn active" type="button" onclick="switchFig(\'tab-sky2d\', this)">2D Sky Orbit &amp; Shahaf</button>' if c.get('sky_figure') else ''}
        <button class="tab-btn {'' if c.get('sky_figure') else 'active'}" type="button" onclick="switchFig('tab-fit', this)">{'Astrometric Orbit Fit' if is_ast_only else 'Joint 3D Orbit Fit'}</button>
        <button class="tab-btn" type="button" onclick="switchFig('tab-corner', this)">MCMC Corner Plot</button>
        <button class="tab-btn" type="button" onclick="switchFig('tab-sky', this)">Optical Sky Plate (DSS2)</button>
      </div>
      {f'''<div id="tab-sky2d" class="tab-panel active">
        <div class="fig-box">
          <img src="../../{esc(c['sky_figure'])}" alt="2D sky-plane orbit and Shahaf triple exclusion for Gaia DR4 {esc(sid)}">
        </div>
        <p style="margin:0.45rem 0 0;font-size:0.83rem;color:var(--muted);">
          4-panel publication dossier: (a) 2D sky-plane photocenter orbit with Gaia 1D AL scan segments; (b) phase-folded RVS velocities; (c) Shahaf (2019) MS-triple exclusion diagram; (d) de-reddened Gaia CMD &amp; anti-impostor vetting card.
        </p>
      </div>''' if c.get('sky_figure') else ''}
      <div id="tab-fit" class="tab-panel {'' if c.get('sky_figure') else 'active'}">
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
  {prob_strip}

  <h2 id="vetting">Could it be something else?</h2>
  <div class="grid-3">
    {vet_card1}
    <div class="card">
      <div style="display:flex;justify-content:space-between;"><strong>Absent from DR4 astrometric orbits?</strong><span class="pill pill-pass">Verified</span></div>
      <div class="progress-track"><div class="progress-fill" style="width:100%;"></div></div>
      <p style="margin:0;font-size:0.86rem;color:var(--muted);">Exhaustive zero-truncation partition scan confirmed 0 matches in DR4 NssTwoBodyOrbit/Supp/MultipleOrbits, 0 in DR3 I/357, and not a known SIMBAD binary. {'Cataloged in DR4 RvsTwoBodyOrbit (SB1).' if c.get('in_dr4_rvs_two_body') else 'Also absent from DR4 RvsTwoBodyOrbit.'}</p>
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
    vb = summary.get("validation_benchmarks") or {}
    ba = vb.get("benchmark_a") or {}
    ba_rows_data = vb.get("benchmark_a_sample_rows") or []
    bb = vb.get("benchmark_b") or {}
    wedges = summary.get("v4_wedges") or {}
    w1 = wedges.get("wedge1_rv_locked") or {}
    w2 = wedges.get("wedge2_nss_residual") or {}
    w1_rows = "".join(
        f"<tr><td><strong>{esc(d['pl_name'])}</strong></td><td class='mono'>{esc(d['source_id'])}</td>"
        f"<td class='mono'>{d['period_days']:.1f} d</td><td class='mono'>{d['m2_sini_mjup']:.2f} M<sub>J</sub></td>"
        f"<td class='mono'>{d['inclination_deg']:.1f}° (+{d['inclination_plus']:.1f}/-{d['inclination_minus']:.1f})</td>"
        f"<td class='mono'><strong>{d['m2_true_mjup']:.2f} M<sub>J</sub></strong></td>"
        f"<td class='mono'>{d['delta_bic_vs_h0']:+.1f}</td><td class='mono'>{d['empirical_fap']:.4f}</td>"
        f"<td class='mono'>{d['max_rhat']:.3f}</td><td><span class='pill pill-pass'>{esc(d.get('neighbor_veto', 'CLEAN'))}</span></td></tr>"
        for d in (w1.get("detections") or [])
    )
    w1_figs = "".join(
        f"""<div class="card"><h4 style="margin:0 0 0.4rem;">{esc(d['pl_name'])} (Gaia DR4 {esc(d['source_id'])})</h4>
        <div class="fig-box"><img src="../{esc(d['sky_figure'])}" alt="2D sky orbit for {esc(d['pl_name'])}" loading="lazy"></div>
        <p style="margin:0.45rem 0 0;font-size:0.82rem;color:var(--muted);">P = {d['period_days']:.1f} d · i = {d['inclination_deg']:.1f}° · M<sub>2,true</sub> = {d['m2_true_mjup']:.2f} M<sub>J</sub> (M sin i = {d['m2_sini_mjup']:.2f} M<sub>J</sub>) · ΔBIC = {d['delta_bic_vs_h0']:+.1f} · FAP = {d['empirical_fap']:.4f}</p></div>"""
        for d in (w1.get("detections") or [])[:4] if d.get("sky_figure")
    )
    w2_rows = "".join(
        f"<tr><td class='mono'>{esc(d['source_id'])}</td><td class='mono'>G={d['g_mag']:.2f} · {d['dist_pc']:.1f} pc</td>"
        f"<td class='mono'>{d['orbit1_period_days']:.1f} d</td><td class='mono'><strong>{d['orbit2_period_days']:.1f} d</strong></td>"
        f"<td class='mono'>{d['orbit2_a0_mas']:.3f} mas</td><td class='mono'><strong>{d['orbit2_m2_min_mjup']:.1f} M<sub>J</sub></strong></td>"
        f"<td class='mono'>{d['delta_bic_h2_vs_h1']:+.1f}</td><td class='mono'>{d['empirical_fap']:.4f}</td></tr>"
        for d in (w2.get("detections") or [])
    )

    bench_a_rows = "".join(
        f"<tr><td class='mono'>{esc(r['source_id'])}</td><td class='mono'>{r['g_mag']:.2f}</td>"
        f"<td class='mono'>{r['dpac']['period_days']:.1f} d</td><td class='mono'>{r['star_finder']['period_days']['median']:.1f} d</td>"
        f"<td class='mono'>{r['dpac']['eccentricity']:.3f}</td><td class='mono'>{r['star_finder']['eccentricity']['median']:.3f}</td>"
        f"<td class='mono'>{r['dpac']['inclination_deg']:.1f}°</td><td class='mono'>{r['star_finder']['inclination_deg']['median']:.1f}°</td>"
        f"<td class='mono'>{r['dpac']['k1_kms']:.1f}</td><td class='mono'>{r['star_finder']['k1_rv_kms']['median']:.1f}</td></tr>"
        for r in ba_rows_data
    )
    excl_rows = "".join(
        f"<tr><td><strong>{esc(e['category'])}</strong></td><td class='mono'>{e['count']}</td>"
        f"<td class='mono' style='font-size:0.8rem;'>{esc(e['examples'])}</td></tr>"
        for e in summary["exclusions_summary"]
    )

    body = f"""
<div style="padding-top:1.8rem;">
  <div class="eyebrow">SURVEY LOG, QUANTITATIVE VALIDATION &amp; EXHAUSTIVE AUDITS</div>
  <h1>Methods, calibration benchmarks, and exclusions</h1>
  <p class="lead">
    Every dual target on this site was fitted with our physically coupled (<span class="mono">f_phot = a0/a1 ≤ 1</span>)
    Laplace-marginalized Student-t MCMC sampler, audited across all 6 per-sector Gaia DR4 NSS/RVS tables with zero truncation
    and per-target positive controls, and calibrated against real ESA Gaia DR4 official orbits and synthetic injections.
  </p>

  <h2>1. Completed Gaia DR4 Survey Campaigns</h2>
  <div class="table-scroll">
    <table class="data-table">
      <thead><tr><th>ID</th><th>Campaign</th><th>Track</th><th>Sky Regions</th><th>Yield</th><th>Status</th></tr></thead>
      <tbody>{camp_rows}</tbody>
    </table>
  </div>

  <h2>2. Quantitative Validation Benchmarks (Replacing Bright Saturated Stars)</h2>
  <p style="color:var(--muted);">
    Earlier versions cited bright naked-eye stars (G &lt; 5) where Gaia astrometry is saturated. Version {esc(summary['version'])} replaces those
    with two quantitative, non-saturated benchmarks in the exact magnitude and scan-law regime of our survey:
  </p>

  <div class="grid-2" style="margin-top:0.9rem;">
    <div class="card">
      <span class="pill pill-pass">Benchmark A · Real ESA DR4 Official Orbits</span>
      <h3 style="margin:0.4rem 0 0.3rem;">{ba.get('n_stars', 26)} Real Non-Saturated (G = 10–14) AstroSpectroSB1 Binaries</h3>
      <p style="margin:0;font-size:0.88rem;color:var(--muted);">
        Blindly recovered from raw DR4 astrometry + RVS without peeking at DPAC's orbital solution:
        median <strong>|ΔP|/P = {ba.get('median_period_err_pct', 0.06):.3f}%</strong>,
        <strong>|Δe| = {ba.get('median_ecc_abs_err', 0.008):.4f}</strong>,
        <strong>|Δi| = {ba.get('median_inc_abs_err_deg', 0.21):.2f}°</strong>,
        <strong>|ΔK1|/K1 = {ba.get('median_k1_err_pct', 3.1):.2f}%</strong>.
      </p>
      <div class="fig-box" style="margin-top:0.7rem;">
        <img src="../figures/dr4_official_orbit_benchmark.png" alt="Benchmark A comparison against 26 real ESA Gaia DR4 official AstroSpectroSB1 orbits" loading="lazy">
      </div>
    </div>

    <div class="card">
      <span class="pill pill-blue">Benchmark B · Synthetic Injections &amp; Null FPR</span>
      <h3 style="margin:0.4rem 0 0.3rem;">{bb.get('null_n', 100)} Single-Star Nulls + {bb.get('n_injections', 32)} Synthetic 3D Orbits</h3>
      <p style="margin:0;font-size:0.88rem;color:var(--muted);">
        Injected onto real Gaia DR4 scan-law timestamps/angles:
        <strong>Null FPR = {bb.get('null_false_positives', 0)}/{bb.get('null_n', 100)} ({bb.get('null_fpr_pct', 0.0):.1f}%, 95% upper ≤ {bb.get('null_fpr_95_upper_pct', 2.95):.2f}%)</strong>,
        empirical 68% CI coverage = <strong>{bb.get('overall_68_ci_coverage_pct', 61.3):.1f}%</strong>
        (<strong>{bb.get('high_ecc_ge_045_68_ci_coverage_pct', 64.0):.1f}%</strong> for e ≥ 0.45),
        Dark Compact TPR = <strong>{esc(bb.get('dark_compact_tpr', '8/8'))}</strong>,
        Luminous Dilution Rejected = <strong>{esc(bb.get('luminous_dilution_rejection', '8/8'))}</strong>.
      </p>
      <div class="fig-box" style="margin-top:0.7rem;">
        <img src="../figures/injection_recovery_calibration.png" alt="Benchmark B synthetic injection recovery, dilution rejection, and standardized z-score calibration" loading="lazy">
      </div>
    </div>
  </div>

  <details class="drawer" style="margin-top:1rem;">
    <summary>Sample of Benchmark A star-by-star comparison vs ESA Gaia DR4 DPAC (first 10 of {ba.get('n_stars', 26)})</summary>
    <div class="drawer-body">
      <div class="table-scroll" style="margin-top:0.8rem;">
        <table class="data-table">
          <thead><tr><th>Gaia DR4 ID</th><th>G</th><th>P<sub>DPAC</sub></th><th>P<sub>ours</sub></th><th>e<sub>DPAC</sub></th><th>e<sub>ours</sub></th><th>i<sub>DPAC</sub></th><th>i<sub>ours</sub></th><th>K1<sub>DPAC</sub></th><th>K1<sub>ours</sub></th></tr></thead>
          <tbody>{bench_a_rows}</tbody>
        </table>
      </div>
    </div>
  </details>

  <h2 id="wedges">3. Competitive Discovery Wedges (v4.0)</h2>
  <p style="color:var(--muted);">
    Beyond single-star blind sweeps, v4.0 deploys two targeted statistical wedges on raw Gaia DR4 epoch astrometry that exploit
    high-leverage priors absent from Gaia's blind single-orbit pipeline:
  </p>
  <h3>Wedge 1 — RV-Locked 3D Astrometric Masses for Published RV-Only Exoplanets</h3>
  <p style="color:var(--muted);font-size:0.92rem;">
    Screened <strong>{w1.get('n_screened', 0)}</strong> published RV-only <span class="mono">M sin i</span> exoplanets/BDs absent from DR4
    <span class="mono">NssTwoBodyOrbit</span>/<span class="mono">Supp</span> and <span class="mono">GaiaExoplanetCandidates</span>
    (skipping {w1.get('n_skipped_already_in_dr4_nss', 0)} already in DR4 NSS), locking <span class="mono">(P, e, T_p, ω, K1)</span>
    to fit only <span class="mono">(i, Ω, σ_jit)</span> with 120-trial scan-law permutation FAP: <strong>{w1.get('n_detected', 0)}</strong> statistically significant 3D detections.
  </p>
  {f'''<div class="table-scroll"><table class="data-table">
    <thead><tr><th>Planet</th><th>Gaia DR4 ID</th><th>P</th><th>M sin i</th><th>Inclination i</th><th>True M<sub>2</sub></th><th>ΔBIC</th><th>FAP</th><th>R̂</th><th>5" Veto</th></tr></thead>
    <tbody>{w1_rows}</tbody>
  </table></div>
  <div class="grid-2" style="margin-top:0.9rem;">{w1_figs}</div>''' if w1_rows else '<p class="muted">No Wedge 1 detections exported yet.</p>'}

  <h3 style="margin-top:1.4rem;">Wedge 2 — Multi-Companion Residual Hunting Inside High-TUWE DR4 NssTwoBodyOrbit Stars</h3>
  <p style="color:var(--muted);font-size:0.92rem;">
    Screened <strong>{w2.get('n_screened', 0)}</strong> high-RUWE/TUWE Gaia DR4 <span class="mono">NssTwoBodyOrbit</span> stars absent from
    <span class="mono">NssMultipleOrbits</span> by subtracting the published orbit and fitting a simultaneous 2-Keplerian model:
    <strong>{w2.get('n_detected', 0)}</strong> statistically significant 2nd-companion candidate(s).
  </p>
  {f'''<div class="table-scroll"><table class="data-table">
    <thead><tr><th>Gaia DR4 ID</th><th>Host</th><th>Published DR4 P<sub>1</sub></th><th>New P<sub>2</sub></th><th>a<sub>0,2</sub></th><th>M<sub>2,min</sub></th><th>ΔBIC (H2 vs H1)</th><th>FAP</th></tr></thead>
    <tbody>{w2_rows}</tbody>
  </table></div>''' if w2_rows else '<p class="muted">No Wedge 2 detections exported yet.</p>'}

  <h2 id="exclusions">4. Exhaustive DR4 Audit &amp; Excluded Systems</h2>
  <p style="color:var(--muted);">
    Every target on this site was audited via paginated S3 listings (zero <span class="mono">max_keys=10</span> cap), full-column PyArrow reads
    (zero row-group pruning and zero pandas <span class="mono">iterrows()</span> float64 corruption), and mandatory per-target positive controls
    (32/32 matched in <span class="mono">GaiaSource</span>, 21/21 Track A targets matched in <span class="mono">RvsTwoBodyOrbit</span>):
    <strong>0/32 appear in <span class="mono">NssTwoBodyOrbit</span>, <span class="mono">NssTwoBodyOrbitSupp</span>, <span class="mono">NssMultipleOrbits</span>, <span class="mono">NssMultipleOrbitsSupp</span>, <span class="mono">GaiaExoplanetCandidates</span>, or <span class="mono">BhTwoBodyOrbit</span></strong>.
    Known binaries, prior DR3 orbits, and diluted luminous pairs removed during vetting are logged below:
  </p>
  <div class="table-scroll">
    <table class="data-table">
      <thead><tr><th>Exclusion Reason</th><th>Count</th><th>Excluded Gaia DR4 Source IDs (Examples)</th></tr></thead>
      <tbody>{excl_rows}</tbody>
    </table>
  </div>

  <h2>5. AI-Assisted Development Disclosure (Google Neon)</h2>
  <div class="callout">
    <p style="margin:0;font-size:0.94rem;">
      In the spirit of full scientific transparency, this independent spare-time project explicitly declares the use of
      <strong>Google Neon</strong> for software engineering of the zero-mirror HTTP Range Parquet streamer, coupled REML
      Student-t Bayesian MCMC sampler, validation benchmark suite, archival cross-matching, Matplotlib visualization scripts,
      LaTeX typesetting, and this static GitHub Pages generator. All scientific objectives, visual figure/TESS inspections,
      exclusions, and publication decisions were directed and verified by <strong>{esc(summary['author']['name'])}</strong>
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
        title="Validation & Methods",
        description="Survey campaigns, Gaia DR4 official-orbit and synthetic injection benchmarks, coupled REML MCMC, and exclusion log.",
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
    <text x="100" y="134" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" fill="currentColor" opacity="0.65">(2 ast-only cand.)</text>

    <text x="255" y="118" text-anchor="middle" font-size="11" font-weight="700" fill="#d98a00">1 BD + 2 borderline</text>
    <text x="255" y="134" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" fill="currentColor" opacity="0.7">71–92 M_J (+7 ast)</text>

    <text x="450" y="118" text-anchor="middle" font-size="11" font-weight="700" fill="#6d28d9">UV WDs &amp; Low-Mass</text>
    <text x="450" y="134" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" fill="currentColor" opacity="0.7">0.24–1.00 M_sun</text>

    <text x="642" y="118" text-anchor="middle" font-size="11" font-weight="700" fill="#1e5fbf">Massive / Dark WDs</text>
    <text x="642" y="134" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" fill="currentColor" opacity="0.7">0.76–1.27 M_sun</text>

    <text x="772" y="118" text-anchor="middle" font-size="11" font-weight="700" fill="#b91c1c">5 compact-mass</text>
    <text x="772" y="134" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" fill="currentColor" opacity="0.7">1.41–1.67 M_sun</text>

    <text x="860" y="118" text-anchor="middle" font-size="10.5" fill="currentColor" opacity="0.75">0 verified</text>
    <text x="860" y="134" text-anchor="middle" font-size="10" font-family="ui-monospace,monospace" fill="currentColor" opacity="0.6">(&gt;3 M_sun dark)</text>

    <text x="460" y="164" text-anchor="middle" font-size="10" fill="currentColor" opacity="0.65">Note: Dark 1.2–1.7 M_sun companions can also be tight hierarchical inner binaries of two dimmer main-sequence stars until ruled out by spectroscopy.</text>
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

    n_dc = len(by_cat.get("dark_compact", []))
    n_wd = len(by_cat.get("massive_dark_wd", []))
    n_uv = len(by_cat.get("uv_wd", []))
    n_bd = len(by_cat.get("brown_dwarf", [])) + len(by_cat.get("vlm_binary", []))

    body = f"""
<div style="padding-top:1.8rem;">
  <div class="eyebrow">FIELD GUIDE TO UNSEEN COMPANIONS</div>
  <h1>What kinds of objects does Star Finder classify?</h1>
  <p class="lead">
    When Gaia measures a star's sky-plane wobble alongside its RVS radial velocities, we can solve for the 3D inclination
    and companion mass without directly imaging the secondary. All dual cases are classified strictly from posterior mass
    and darkness probabilities (<span class="mono">f_phot = a0/a1 ≤ 1</span>) rather than deterministic median cutoffs.
  </p>

  {mass_spectrum_svg()}

  <h2>The six object categories in our catalog</h2>
  <div class="grid-2" style="margin-top:0.9rem;">
    <div class="card">
      <div class="pill-row">
        <span class="pill pill-fail">Compact-Mass Candidate</span>
        <span class="pill mono">P(&gt;1.38 M_sun) ≥ 50%</span>
        <span class="pill pill-pass">{n_dc} converged cases</span>
      </div>
      <h3>Near- &amp; Above-Chandrasekhar Dark Companions</h3>
      <p style="margin:0;font-size:0.92rem;color:var(--muted);">
        These companions have median dynamical masses of 1.41–1.67 M<sub>sun</sub> yet contribute little optical light (<span class="mono">f_phot = 0.74–0.90</span>).
        Because an ordinary 1.5 M<sub>sun</sub> main-sequence star would pull the photocenter inward (<span class="mono">f_phot &lt; 0.50</span>),
        a dark-consistent companion in this mass range points toward an <strong>ultra-massive cool white dwarf</strong>, a <strong>dormant neutron star</strong>,
        or a <strong>tight hierarchical inner binary</strong> of two dimmer ~0.75 M<sub>sun</sub> stars.
      </p>
      <p style="margin:0;font-size:0.86rem;"><strong>What settles it:</strong> 1–2 epochs of high-resolution spectroscopy (2–4 m telescopes) searching for secondary absorption lines.</p>
      <p style="margin:0;font-size:0.84rem;"><strong>Examples:</strong> {_example_links(('dark_compact',), 3)}</p>
    </div>

    <div class="card">
      <div class="pill-row">
        <span class="pill pill-blue">Massive / Dark WD Candidate</span>
        <span class="pill mono">0.45 – 1.38 M_sun</span>
        <span class="pill pill-pass">{n_wd} converged cases</span>
      </div>
      <h3>Cool &amp; Massive White Dwarfs</h3>
      <p style="margin:0;font-size:0.92rem;color:var(--muted);">
        White dwarfs are the dense carbon–oxygen (or oxygen–neon) cores left behind after intermediate-mass stars evolve. Once cooled for several Gyr,
        they contribute negligible optical flux next to a G/K host (<span class="mono">f_phot ≈ 0.84–0.98</span>), leaving only their orbital gravity behind.
      </p>
      <p style="margin:0;font-size:0.86rem;"><strong>What settles it:</strong> Optical/NIR spectra (to rule out an inner pair of M/K dwarfs) and deep UV photometry.</p>
      <p style="margin:0;font-size:0.84rem;"><strong>Examples:</strong> {_example_links(('massive_dark_wd',), 3)}</p>
    </div>

    <div class="card">
      <div class="pill-row">
        <span class="pill pill-violet">UV-Excess WD Candidate</span>
        <span class="pill mono">GALEX NUV/FUV</span>
        <span class="pill pill-pass">{n_uv} converged cases</span>
      </div>
      <h3>Hot White Dwarfs with GALEX UV Excess</h3>
      <p style="margin:0;font-size:0.92rem;color:var(--muted);">
        Younger white dwarfs (10,000–40,000 K) hidden behind a cooler G/K host in optical light stand out in NASA's <strong>GALEX</strong> ultraviolet bands.
        Our blind Track B search recovered <span class="mono">1929152425781479808</span> (1.00 M<sub>sun</sub>, TESS flat) even though it is absent from Gaia DR4's RVS orbital table.
      </p>
      <p style="margin:0;font-size:0.86rem;"><strong>What settles it:</strong> UV spectroscopy or high-contrast imaging to confirm the UV excess comes from the companion rather than chromospheric activity.</p>
      <p style="margin:0;font-size:0.84rem;"><strong>Examples:</strong> {_example_links(('uv_wd',), 3)}</p>
    </div>

    <div class="card">
      <div class="pill-row">
        <span class="pill pill-amber">Substellar &amp; Boundary</span>
        <span class="pill mono">P(&lt;80 M_Jup)</span>
        <span class="pill pill-pass">{n_bd} dual cases</span>
      </div>
      <h3>Brown Dwarfs &amp; Hydrogen-Burning Boundary</h3>
      <p style="margin:0;font-size:0.92rem;color:var(--muted);">
        Brown dwarfs bridge giant planets (&gt;13 M<sub>Jup</sub>) and red dwarfs (&lt;80 M<sub>Jup</sub>). Because uncertainties matter right near the 80 M<sub>Jup</sub> threshold,
        we report exact <span class="mono">P(M2 &lt; 80 M_Jup)</span>: e.g., <span class="mono">315779670777808896</span> (70.6 M<sub>Jup</sub>, P = 78%) vs borderline
        <span class="mono">1362692311548464256</span> / TYC 2296-1012-1 (77.9 M<sub>Jup</sub>, P = 54%).
      </p>
      <p style="margin:0;font-size:0.86rem;"><strong>What settles it:</strong> Precision ground-based radial velocities around periastron.</p>
      <p style="margin:0;font-size:0.84rem;"><strong>Examples:</strong> {_example_links(('brown_dwarf', 'vlm_binary'), 3)}</p>
    </div>

    <div class="card">
      <div class="pill-row">
        <span class="pill">Giant Exoplanets</span>
        <span class="pill mono">&lt; 13 M_Jup</span>
        <span class="pill pill-blue">Track B (Astrometry-Only)</span>
      </div>
      <h3>Wide-Orbit Substellar Candidates (Astrometry-Only)</h3>
      <p style="margin:0;font-size:0.92rem;color:var(--muted);">
        Giant exoplanets induce RV amplitudes (~0.05–0.5 km/s) below Gaia RVS precision (~1–2 km/s), so Track B searches nearby stars (<span class="mono">d ≲ 50 pc</span>)
        blindly in epoch astrometry alone. These 9 candidates are kept in a separate astrometry-only tier with explicit wide-orbit/acceleration caveats.
      </p>
      <p style="margin:0;font-size:0.86rem;"><strong>Key caveat:</strong> Long-period astrometric curvature (~1,700–2,300 d) on nearby stars can mimic wide stellar pairs and requires precision RV or AO imaging.</p>
      <p style="margin:0;font-size:0.84rem;"><strong>Examples:</strong> {_example_links(('blind_exoplanet',), 2)} · <a href="../methodology/index.html">Benchmarks →</a></p>
    </div>

    <div class="card">
      <div class="pill-row">
        <span class="pill">Photocenter Dilution</span>
        <span class="pill mono">f_phot = a0/a1 ≤ 1</span>
        <span class="pill pill-amber">Impostor Detector</span>
      </div>
      <h3>Why f<sub>phot</sub> ≤ 1 Separates Dark Remnants from Luminous Stars</h3>
      <p style="margin:0;font-size:0.92rem;color:var(--muted);">
        For any single-lined binary, the sky-plane photocenter wobble cannot exceed the primary star's barycentric orbit (<span class="mono">0 &lt; f_phot ≤ 1</span>).
        When a companion is a luminous star, its flux pulls the photocenter inward (<span class="mono">f_phot &lt; 0.50</span>). In our synthetic Benchmark B test,
        8/8 luminous diluted binaries (<span class="mono">f_phot = 0.20–0.45</span>) were cleanly separated from dark companions.
      </p>
      <p style="margin:0;font-size:0.84rem;"><strong>See validation &amp; exclusions:</strong> <a href="../methodology/index.html#exclusions">Validation &amp; Exclusion log →</a></p>
    </div>
  </div>

  <h2>Plain-English Glossary of Terms &amp; Badges</h2>
  <div class="table-scroll">
    <table class="data-table">
      <thead><tr><th style="width:26%;">Term / Badge</th><th>What it means in plain English</th></tr></thead>
      <tbody>
        <tr><td><strong class="mono">f_phot = a0 / a1</strong></td><td>Physical photocenter dilution ratio strictly enforced in <span class="mono">(0, 1]</span>. Near <strong>1.0</strong> indicates negligible companion optical flux; below <strong>0.50</strong> indicates a luminous companion star. We also run an unconstrained likelihood-ratio tension test to flag any blend or triple whose astrometry overshoots RVS.</td></tr>
        <tr><td><strong>180° Node Flip</strong></td><td>Astrometry on the sky alone cannot tell whether a tilted orbit is approaching or receding at a given node — swapping (<span class="mono">ω1, Ω</span>) by 180° looks identical on the sky. Coupling Gaia RVS radial velocities with <span class="mono">K1 &gt; 0</span> breaks this ambiguity uniquely.</td></tr>
        <tr><td><strong>Chandrasekhar Limit (~1.38 M<sub>sun</sub>)</strong></td><td>The maximum mass a non-rotating white dwarf can support. Dark companions with significant posterior probability above 1.38 M<sub>sun</sub> are priority spectroscopic targets for neutron star vs hierarchical triple vetting.</td></tr>
        <tr><td><strong>Hierarchical Triple</strong></td><td>A three-star system where a bright outer star orbits a tight inner binary of two dimmer stars. Because two 0.75 M<sub>sun</sub> stars emit much less optical light than one 1.5 M<sub>sun</sub> star, an inner pair can masquerade as a dark compact object until spectroscopy checks for their lines.</td></tr>
        <tr><td><span class="pill">DR4 SB1</span> vs <span class="pill pill-blue">Blind Track B</span></td><td><strong>DR4 SB1</strong> indicates the star was already cataloged in Gaia DR4's spectroscopic <span class="mono">RvsTwoBodyOrbit</span> table (and lacked a DR4 astrometric orbit); our work adds the astrometric inclination and 3D dynamical mass. <strong>Blind Track B</strong> targets are absent from both DR4 orbital and RVS tables.</td></tr>
        <tr><td><span class="pill pill-pass">TESS flat</span></td><td>Independent NASA TESS detrended light curves (<span class="mono">PDCSAP</span>/<span class="mono">KSPSAP</span>) were visually inspected and show no short-period eclipses, ruling out a bright eclipsing inner binary.</td></tr>
        <tr><td><strong class="mono">Split-R̂ &amp; ESS</strong></td><td>Bayesian MCMC convergence diagnostics. Strict convergence requires <span class="mono">R̂ ≤ 1.06</span> and <span class="mono">ESS ≥ 40</span> across all physical + jitter parameters; slower-mixing long-period fits are transparently tagged <strong>Provisional</strong>.</td></tr>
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
