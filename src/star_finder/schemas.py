"""Pydantic data contracts for Gaia DR4 observations, orbit fits, and vetting dossiers."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class CandidateClass(str, Enum):
    """Physical classification of a screened target."""

    REJECTED = "REJECTED"
    SINGLE_STAR_NULL = "SINGLE_STAR_NULL"
    EXOPLANET_CANDIDATE = "EXOPLANET_CANDIDATE"
    MULTI_PLANET_SYSTEM = "MULTI_PLANET_SYSTEM"
    BROWN_DWARF_CANDIDATE = "BROWN_DWARF_CANDIDATE"
    LONG_PERIOD_ACCELERATOR = "LONG_PERIOD_ACCELERATOR"
    COMPACT_OBJECT_NS_CANDIDATE = "COMPACT_OBJECT_NS_CANDIDATE"
    COMPACT_OBJECT_BH_CANDIDATE = "COMPACT_OBJECT_BH_CANDIDATE"
    STELLAR_BINARY = "STELLAR_BINARY"


class SourceMetadata(BaseModel):
    """Catalog metadata from Gaia DR4 (gaia_source + spurious_signal + all_source_rvs)."""

    source_id: str
    ra_deg: float = 0.0
    dec_deg: float = 0.0
    parallax_mas: float = Field(..., gt=0.0, description="Catalog parallax in mas")
    parallax_error_mas: float = Field(0.05, gt=0.0)
    phot_g_mean_mag: float = 12.0
    bp_rp: float = 1.5
    host_mass_msun: float = Field(0.6, gt=0.05, le=20.0, description="Estimated primary mass (M_sun)")
    host_mass_err_msun: float = Field(0.06, ge=0.0)
    ruwe: float = 1.0
    visibility_periods_used: int = 20
    ipd_frac_multi_peak: float = 0.0
    ipd_gof_harmonic_amplitude: float = 0.0
    spurious_signal_score: float = Field(
        0.0, ge=0.0, description="Gaia DR4 spurious_signal table metric (higher = worse)"
    )
    rv_amplitude_robust_kms: float | None = Field(
        None, description="Observed RVS peak-to-peak / robust RV amplitude (km/s)"
    )
    rvs_nb_transits: int = 0
    rvs_vbroad_kms: float | None = None
    rvs_sb2_flag: bool = False
    nss_solution_type: str | None = None
    ground_truth_label: str | None = Field(
        None, description="Optional label for synthetic benchmarks (never read by pipeline)"
    )


class EpochData(BaseModel):
    """Gaia DR4 along-scan epoch astrometry time series (standardized units)."""

    source_id: str
    obs_time_tcb_yr: list[float] = Field(..., description="Barycentric time relative to ref epoch (Julian yr)")
    centroid_pos_al_mas: list[float] = Field(..., description="Along-scan residual/offset position (mas)")
    centroid_pos_error_al_mas: list[float] = Field(..., description="Along-scan centroid uncertainty (mas)")
    scan_pos_angle_rad: list[float] = Field(..., description="Along-scan position angle East of North (rad)")
    parallax_factor_al: list[float] = Field(..., description="Along-scan parallax factor")
    fov: list[int] | None = Field(None, description="Field of view indicator (1 or 2)")

    @property
    def n_epochs(self) -> int:
        return len(self.obs_time_tcb_yr)


class KeplerianComponent(BaseModel):
    """Fitted orbital parameters for one astrometric companion."""

    period_days: float
    eccentricity: float
    tp_yr: float
    thiele_innes_a_mas: float
    thiele_innes_b_mas: float
    thiele_innes_f_mas: float
    thiele_innes_g_mas: float
    a0_mas: float
    inclination_deg: float
    omega_deg: float
    big_omega_deg: float
    mass_function_msun: float | None = None
    m2_min_msun: float | None = None
    m2_min_mjup: float | None = None
    predicted_rv_k1_kms: float | None = None


class ModelSummary(BaseModel):
    """Fit statistics for a single candidate hypothesis."""

    name: str
    n_params: int
    n_obs: int
    chi2: float
    reduced_chi2: float
    log_like_gauss: float
    log_like_student_t: float
    bic_gauss: float
    aicc_gauss: float
    bic_student_t: float
    astrometric_params_5: list[float] = Field(default_factory=list)
    components: list[KeplerianComponent] = Field(default_factory=list)


class ModelComparison(BaseModel):
    """All competing physical and nuisance models evaluated on one source."""

    source_id: str
    h0_single: ModelSummary
    h_acc7: ModelSummary
    h_acc9: ModelSummary
    h_scan: ModelSummary
    h1_kepler: ModelSummary
    h2_kepler: ModelSummary | None = None
    best_model_name: str
    delta_bic_h1_vs_h0: float
    delta_bic_h1_vs_h_scan: float
    delta_bic_h2_vs_h1: float | None = None
    delta_ll_student_h1_vs_h0: float


class GateResult(BaseModel):
    """Outcome of a single deterministic falsification gate."""

    gate_name: str
    passed: bool
    severity: str = "HARD"  # HARD or ADVISORY
    metrics: dict[str, Any] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)


class NoveltyStatus(str, Enum):
    """Outcome of external archival novelty & binary cross-match (Gate 5)."""

    UNCHECKED = "UNCHECKED"
    NOVEL_CANDIDATE = "NOVEL_CANDIDATE"
    NEW_COMPANION_IN_KNOWN_SYSTEM = "NEW_COMPANION_IN_KNOWN_SYSTEM"
    RECENT_PREPRINT_FOUND = "RECENT_PREPRINT_FOUND"
    KNOWN_PLANET_RECOVERY = "KNOWN_PLANET_RECOVERY"
    KNOWN_BINARY_VETO = "KNOWN_BINARY_VETO"


class ArchivalCrossMatch(BaseModel):
    """External archival vetting summary from NASA Exoplanet Archive, SIMBAD, VizieR, and arXiv."""

    source_id: str
    novelty_status: NoveltyStatus = NoveltyStatus.UNCHECKED
    simbad_main_id: str | None = None
    simbad_otype: str | None = None
    simbad_aliases: list[str] = Field(default_factory=list)
    simbad_bibcode_count: int = 0
    known_planets: list[dict[str, Any]] = Field(default_factory=list)
    tess_tois: list[dict[str, Any]] = Field(default_factory=list)
    known_binary_catalogs: list[str] = Field(default_factory=list)
    prior_accelerations: list[str] = Field(default_factory=list)
    arxiv_hits: list[dict[str, Any]] = Field(default_factory=list)
    manual_check_links: dict[str, str] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class PosteriorParameter(BaseModel):
    """Marginalized Bayesian posterior summary for a single scalar parameter."""

    median: float
    minus_1sigma: float
    plus_1sigma: float
    p05: float
    p95: float


class PosteriorSummary(BaseModel):
    """Full MCMC posterior confirmation results and follow-up quadrature ephemeris."""

    source_id: str
    sampler: str = "emcee_student_t"
    n_walkers: int
    n_steps: int
    n_burn: int
    max_rhat: float
    min_ess: float
    converged: bool
    period_days: PosteriorParameter
    eccentricity: PosteriorParameter
    a0_mas: PosteriorParameter
    inclination_deg: PosteriorParameter
    m2_min_msun: PosteriorParameter
    m2_min_mjup: PosteriorParameter
    predicted_rv_k1_kms: PosteriorParameter
    next_rv_quadrature_utc: list[str] = Field(default_factory=list)
    next_rv_quadrature_mjd: list[float] = Field(default_factory=list)


class AuthorProfile(BaseModel):
    """Configurable author metadata for RNAAS manuscripts, CITATION.cff, and outreach packets."""

    name: str = "Independent Researcher"
    affiliation: str = "Independent"
    email: str = "researcher@example.org"
    orcid: str = "0000-0000-0000-0000"
    repo_url: str = "https://github.com/example/star_finder"


class VettingDossier(BaseModel):
    """Complete reproducible evidence package for one screened source."""

    source_id: str
    classification: CandidateClass
    passed_all_gates: bool
    confidence_tier: str  # GOLD, SILVER, CANDIDATE, REJECTED
    metadata: SourceMetadata
    model_comparison: ModelComparison
    gates: list[GateResult]
    rejection_reasons: list[str] = Field(default_factory=list)
    summary_note: str = ""
    archival_novelty: ArchivalCrossMatch | None = None
    posterior: PosteriorSummary | None = None
