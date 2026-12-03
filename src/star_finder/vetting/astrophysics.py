"""Gate 4: Astrophysical binary-star impostor veto (CMD overluminosity, RVS/SB2) & target classification."""

from __future__ import annotations

import math
import numpy as np

from star_finder.schemas import CandidateClass, GateResult, ModelComparison, SourceMetadata

# Empirical Gaia single-star main-sequence ridge line (BP-RP -> M_G)
# Anchored to Pecaut & Mamajek / Gaia EDR3 nearby 100 pc clean single-star locus
_MS_BP_RP = np.array([0.0, 0.3, 0.6, 0.82, 1.0, 1.25, 1.5, 1.85, 2.2, 2.6, 3.0, 3.5, 4.0], dtype=np.float64)
_MS_MG = np.array([0.8, 2.4, 3.8, 4.75, 5.55, 6.45, 7.35, 8.65, 9.85, 11.15, 12.35, 13.85, 15.2], dtype=np.float64)


def expected_main_sequence_mg(bp_rp: float) -> float:
    """Interpolate expected absolute Gaia G magnitude M_G on the single-star main sequence."""
    return float(np.interp(bp_rp, _MS_BP_RP, _MS_MG))


def absolute_g_mag(phot_g_mean_mag: float, parallax_mas: float) -> float:
    """Compute M_G = G + 5*log10(parallax_mas) - 10."""
    return float(phot_g_mean_mag + 5.0 * math.log10(max(parallax_mas, 1e-6)) - 10.0)


def evaluate_astrophysics_gate(
    metadata: SourceMetadata,
    comparison: ModelComparison,
    max_cmd_overluminosity_mag: float = 0.45,
) -> tuple[GateResult, CandidateClass]:
    """Veto luminous twin binary impostors (CMD + RVS/SB2) and classify surviving astrophysical companions."""
    reasons: list[str] = []

    mg_obs = absolute_g_mag(metadata.phot_g_mean_mag, metadata.parallax_mas)
    mg_ms = expected_main_sequence_mg(metadata.bp_rp)
    # Positive delta_mg means the star is BRIGHTER than a single MS star (equal-mass binary ~ +0.75 mag!)
    cmd_overlum_mag = mg_ms - mg_obs
    is_ms_color = 0.45 <= metadata.bp_rp <= 3.8

    # Determine primary orbital component (H2 or H1)
    use_h2 = (
        comparison.h2_kepler is not None
        and comparison.delta_bic_h2_vs_h1 is not None
        and comparison.delta_bic_h2_vs_h1 >= 15.0
    )
    active_model = comparison.h2_kepler if use_h2 else comparison.h1_kepler
    assert active_model is not None and len(active_model.components) >= 1
    primary_comp = active_model.components[0]
    m2_msun = primary_comp.m2_min_msun or 0.0
    m2_mjup = primary_comp.m2_min_mjup or 0.0
    k1_pred = primary_comp.predicted_rv_k1_kms or 0.0
    inc_deg = primary_comp.inclination_deg
    sin_i = abs(math.sin(math.radians(inc_deg)))

    # 1. Double-lined spectroscopic binary (SB2) hard veto
    if metadata.rvs_sb2_flag:
        reasons.append("all_source_rvs SB2 flag set: luminous double-lined stellar binary impostor")

    # 2. CMD overluminosity veto (catches blended equal-mass main-sequence twin binaries)
    if is_ms_color and cmd_overlum_mag > max_cmd_overluminosity_mag:
        # Note: giants (M_G < 2.0, BP-RP > 1.0) are off the MS and allowed for giant-host compact objects
        is_red_giant = mg_obs < 2.2 and metadata.bp_rp > 0.95
        if not is_red_giant:
            reasons.append(
                f"CMD photometric binary excess: star is {cmd_overlum_mag:.2f} mag brighter than single-star MS "
                f"(M_G={mg_obs:.2f} vs MS {mg_ms:.2f}; twin binary impostor risk)"
            )

    # 3. RVS radial-velocity amplitude consistency check (El-Badry strategy)
    rv_ratio: float | None = None
    if metadata.rv_amplitude_robust_kms is not None and metadata.rvs_nb_transits >= 5:
        rv_obs = metadata.rv_amplitude_robust_kms
        expected_p2p = 2.0 * k1_pred
        # Case A: Planet / brown dwarf candidate showing huge stellar-binary RV swing
        if m2_mjup < 80.0 and rv_obs > max(12.0, 5.0 * expected_p2p):
            reasons.append(
                f"RVS binary impostor: observed RV amplitude {rv_obs:.1f} km/s vastly exceeds "
                f"substellar prediction {expected_p2p:.2f} km/s (photocenter-diluted stellar binary)"
            )
        # Case B: Compact object candidate with high predicted RV swing but flat observed RVs
        if m2_msun >= 1.1 and expected_p2p >= 20.0 and sin_i > 0.35:
            rv_ratio = rv_obs / expected_p2p
            if rv_ratio < 0.15:
                reasons.append(
                    f"RVS dynamical mismatch: compact-object orbit predicts 2*K1={expected_p2p:.1f} km/s "
                    f"but observed RV amplitude is only {rv_obs:.1f} km/s (spurious orbit or wrong inclination)"
                )

    # 4. Physical classification (if not vetoed)
    if reasons:
        classification = CandidateClass.REJECTED
    elif comparison.best_model_name in ("H_acc7", "H_acc9"):
        classification = CandidateClass.LONG_PERIOD_ACCELERATOR
    elif use_h2 and all((c.m2_min_mjup or 0.0) < 13.0 for c in active_model.components):
        classification = CandidateClass.MULTI_PLANET_SYSTEM
    elif m2_mjup < 13.0:
        classification = CandidateClass.EXOPLANET_CANDIDATE
    elif m2_mjup < 80.0:
        classification = CandidateClass.BROWN_DWARF_CANDIDATE
    elif m2_msun >= 3.0:
        classification = CandidateClass.COMPACT_OBJECT_BH_CANDIDATE
    elif m2_msun >= 1.1:
        classification = CandidateClass.COMPACT_OBJECT_NS_CANDIDATE
    else:
        classification = CandidateClass.STELLAR_BINARY

    gate = GateResult(
        gate_name="Gate4_Astrophysics_BinaryImpostor",
        passed=(len(reasons) == 0),
        severity="HARD",
        metrics={
            "m_g_obs": round(mg_obs, 3),
            "m_g_ms_expected": round(mg_ms, 3),
            "cmd_overluminosity_mag": round(cmd_overlum_mag, 3),
            "m2_min_msun": round(m2_msun, 5),
            "m2_min_mjup": round(m2_mjup, 2),
            "predicted_rv_k1_kms": round(k1_pred, 3),
            "observed_rv_amp_kms": metadata.rv_amplitude_robust_kms,
            "rv_obs_to_pred_ratio": None if rv_ratio is None else round(rv_ratio, 3),
            "rvs_sb2_flag": metadata.rvs_sb2_flag,
        },
        reasons=reasons,
    )
    return gate, classification
