# `star_finder` — Gaia DR4 Astrometric Discovery & Empirical Falsification Pipeline

`star_finder` is an automated, literature-backed scientific discovery pipeline targeting **ESA Gaia Data Release 4 (DR4)** (launching **December 2, 2026**). It hunts two of the highest-leverage blind spots in Gaia's first release of raw epoch astrometry (~130 billion per-crossing transits):

1. **Multi-planet, resonant, and sub-threshold astrometric exoplanets** around nearby quiet M and K dwarfs ($d < 50\text{ pc}$).
2. **Dormant compact objects (black holes and neutron stars)** in wide astrometric binaries following the El-Badry et al. (Gaia BH1/BH2/BH3/NS1) vetting framework.

Because observational astronomy has no formal proof checker like Lean, `star_finder` treats **empirical falsification as a first-class invariant**: every candidate must survive four deterministic physics and statistical rejection gates before it is ever promoted to a human-readable dossier.

---

## Scientific Basis (2024–2026 Literature)

- **Joint 5-Parameter + Thiele-Innes Linear Marginalization:** Following the Gaia AGIS / Lindegren astrometric model and `ExoPlanetLab` (arXiv:2611.13770), every candidate Keplerian orbit is fit *jointly* with the 5-parameter single-star model $(\Delta\alpha^*, \Delta\delta, \varpi, \mu_{\alpha^*}, \mu_\delta)$. This automatically accounts for the $(I - H)$ hat-matrix absorption of orbital motion into proper motion and parallax.
- **Heavy-Tailed Outlier Resistance:** Both Gaussian and Student-$t$ ($\nu = 4$) likelihoods are evaluated, paired with leave-worst-transit-out jackknife testing so single CCD glitches or crowding spikes cannot fabricate orbits.
- **Multi-Hypothesis Model Competition:** Every star is tested against six explicit physical/nuisance models:
  - `H0`: 5-parameter single star
  - `H_acc7` / `H_acc9`: 7- and 9-parameter polynomial acceleration/jerk (captures long-period companions beyond the 66-month baseline, where the `epochalypse` benchmark showed detection decouples from period localization)
  - `H_scan`: 5-parameter + scan-angle harmonics $\cos(k\psi), \sin(k\psi)$ ($k = 1, 2$) to catch Gaia scanning-law and unresolved double-star artifacts (`spurious_signal`)
  - `H1`: 1-companion Keplerian (12 parameters)
  - `H2`: 2-companion simultaneous Keplerian (19 parameters, targeting 2:1 / 3:2 near-resonant pairs missed by single-companion pipelines)
- **Empirical Falsification Harness (4 Gates):**
  1. **Robustness Gate:** Student-$t$ $\Delta\ln\mathcal{L}$ + jackknife stability when dropping the top-3 highest-leverage epochs.
  2. **Null & Holdout Gate:** Residual-permutation False Alarm Probability (FAP) under the star's exact scanning law + out-of-sample 70/30 temporal holdout validation + Gaia scanning-law alias guard ($63\text{ d}, 182.6\text{ d}, 365.25\text{ d}$).
  3. **Spurious-Signal Gate:** `H1` must decisively beat `H_scan` ($\Delta\text{BIC}$), plus catalog metadata checks (`spurious_signal`, `ipd_frac_multi_peak`, `ipd_gof_harmonic_amplitude`, visibility periods).
  4. **Astrophysical Binary-Impostor Gate:** Astrometric mass function $f_{\text{ast}}$, minimum dark mass $M_{2,\min}$, empirical main-sequence CMD photometric excess (catches equal-mass twin binaries up to $0.75\text{ mag}$ overluminous), and `all_source_rvs` radial-velocity semi-amplitude consistency ($K_{1,\text{pred}}$ vs. observed RV scatter / SB2 broadening).

---

## Architecture

```text
star_finder/
├── pyproject.toml
├── README.md
├── src/star_finder/
│   ├── schemas.py              # Pydantic data contracts (EpochTable, SourceMetadata, VettingDossier)
│   ├── physics/
│   │   ├── kepler.py           # Vectorized Halley/Newton Kepler solver + Thiele-Innes <-> Campbell transforms
│   │   └── astrometry.py       # Exact 1D Gaia along-scan design matrices & mass-function solver
│   ├── models/
│   │   ├── likelihood.py       # Gaussian & Student-t (IRLS / exact) log-likelihood, BIC, AICc
│   │   └── fitter.py           # H0, H_acc7, H_acc9, H_scan, H1 periodogram+refit, H2 joint 2-planet fitter
│   ├── vetting/
│   │   ├── robustness.py       # Gate 1: Student-t & leave-worst-transit-out jackknife
│   │   ├── null_tests.py       # Gate 2: Permutation FAP, 70/30 temporal holdout, alias guard
│   │   ├── spurious.py         # Gate 3: Scan-angle harmonic & Gaia DR4 catalog flag vetoes
│   │   ├── astrophysics.py     # Gate 4: Mass function, CMD binary excess, RVS/SB2 consistency & classification
│   │   └── harness.py          # Unified deterministic 4-gate VettingHarness
│   ├── sim/
│   │   └── gaia_sim.py         # Realistic 66-month Gaia DR4 synthetic benchmark (0p, 1p, 2p, NS/BH, impostors)
│   ├── io/
│   │   ├── gaia_dr4.py         # Gaia DR4 ADQL query templates, CSV/Parquet/VOTable loaders, ExoPlanetLab exporter
│   │   └── epochalypse.py      # Adapter for dyahalomi/epochalypse benchmark files
│   ├── reporting/
│   │   └── dossier.py          # Diagnostic 4-panel PNG plots + RNAAS-ready Markdown & JSON dossiers
│   ├── pipeline.py             # Multiprocessing batch runner across CPU cores
│   └── cli.py                  # CLI: benchmark | screen | adql
└── tests/
    ├── test_physics.py         # Exact Kepler + Thiele-Innes round-trip & mass-function unit tests
    ├── test_models.py          # Model recovery (H0, H1, H2, H_acc, H_scan) unit tests
    └── test_harness_e2e.py     # Blind recovery + impostor rejection benchmark suite
```

---

## Quickstart

```powershell
# 1. Run the full unit, MCMC, novelty & RNAAS linter test suite (18 tests)
python -m pytest -v

# 2. Run a blind synthetic benchmark (nulls, CCD glitches, scan harmonics, twin binaries, planets, NS/BH)
$env:PYTHONPATH="src"; python -m star_finder.cli benchmark --output-dir runs/benchmark_demo

# 3. Calibrate Gate 1-3 thresholds on epochalypse Parquet shards (or expanded synthetic suite)
$env:PYTHONPATH="src"; python -m star_finder.cli calibrate --output-dir runs/calibration --target-fpr 0.005

# 4. Print or execute Gaia DR4 TAP ADQL queries & download cached EPOCH_ASTROMETRY (Dec 2, 2026+)
$env:PYTHONPATH="src"; python -m star_finder.cli adql --niche nearby-mdwarfs
$env:PYTHONPATH="src"; python -m star_finder.cli fetch --niche nearby-mdwarfs --limit 1000 --output-dir data/dr4_batch

# 5. Screen downloaded Gaia DR4 epoch_astrometry files across CPU cores
$env:PYTHONPATH="src"; python -m star_finder.cli screen --data-dir data/dr4_batch/epochs --metadata-csv data/dr4_batch/gaia_dr4_nearby-mdwarfs.csv --output-dir runs/dr4_screen --workers 16

# 6. Confirm surviving finalists (Gate 5 archival novelty + emcee MCMC + RNAAS LaTeX + outreach + Zenodo zip)
$env:PYTHONPATH="src"; python -m star_finder.cli confirm --run-dir runs/benchmark_demo --offline-mock

# 7. Rebuild triage dashboard and run automated RNAAS policy linter on all findings
$env:PYTHONPATH="src"; python -m star_finder.cli report --run-dir runs/benchmark_demo

# 8. Low-disk (--stream-prune) highest-odds Gaia DR4 hunter (keeps disk < 20 MB across thousands of stars)
$env:PYTHONPATH="src"; python -m star_finder.cli hunt --niche mdwarf-multiplanet-sweetspot --limit 1000 --workers 16 --stream-prune

# 9. Launch the interactive Mission Control Web Dashboard (live progress, disk meter, finalist inspector & 1-click RNAAS pack)
$env:PYTHONPATH="src"; python -m star_finder.cli dashboard --port 8765
```

Copy [author_config.example.toml](author_config.example.toml) to `author_config.toml` and fill in your name, affiliation, email, and ORCID to personalize generated RNAAS manuscripts, `CITATION.cff` files, and astronomer outreach briefs.

---

## Dec 2, 2026 Launch Playbook

1. **Pre-Launch (Nov 30 – Dec 1):** Verify `pytest` passes 100%, run `benchmark` to inspect completeness & false-positive rate (<1% on nulls and impostors), and optionally install `astroquery`, `astropy`, and `ExoPlanetLab` (`github.com/hobbsSe/ExoPlanetLab`).
2. **Release Day (Dec 2):** Use `star-finder adql` to query ESA Gaia Archive (`gaiadr4`) for targeted nearby quiet M/K dwarfs ($d < 50\text{ pc}$) and high-RUWE non-NSS targets, then fetch their `epoch_astrometry` DataLink files.
3. **Batch Screening:** Run `star-finder screen --workers 16` across your 22 CPU cores. Only candidates clearing all 4 deterministic gates are promoted to `dossiers/`.
4. **Finalist Confirmation & Credit:** Export surviving finalists to `ExoPlanetLab` for full nested-sampling / parallel-tempered MCMC posteriors, cross-check archival RVs and TESS light curves, and package the cleanest discovery into a 1,500-word **Research Notes of the AAS (RNAAS)** note ($0 APC, DOI-indexed).
