"""Gate 3: Scan-angle harmonic (H_scan) & Gaia DR4 spurious_signal / IPD catalog vetoes."""

from __future__ import annotations

from star_finder.schemas import GateResult, ModelComparison, SourceMetadata


def evaluate_spurious_signal_gate(
    metadata: SourceMetadata,
    comparison: ModelComparison,
    min_delta_bic_vs_scan: float = 15.0,
    min_visibility_periods: int = 12,
    max_spurious_score: float = 0.5,
    max_ipd_multi_peak: float = 15.0,
    max_ipd_harmonic_amp: float = 0.15,
    min_parallax_snr: float = 10.0,
) -> GateResult:
    """Reject Gaia scan-angle artifacts, blended visual doubles, and low-quality astrometric solutions."""
    reasons: list[str] = []

    if comparison.delta_bic_h1_vs_h_scan < min_delta_bic_vs_scan:
        reasons.append(
            f"Keplerian H1 fails to beat scan-angle harmonic nuisance model H_scan: "
            f"delta_BIC(H_scan - H1) = {comparison.delta_bic_h1_vs_h_scan:.1f} < {min_delta_bic_vs_scan:.1f}"
        )

    if metadata.visibility_periods_used < min_visibility_periods:
        reasons.append(
            f"visibility_periods_used = {metadata.visibility_periods_used} < {min_visibility_periods}"
        )

    if metadata.spurious_signal_score >= max_spurious_score:
        reasons.append(
            f"Gaia DR4 spurious_signal_score = {metadata.spurious_signal_score:.2f} >= {max_spurious_score:.2f}"
        )

    if metadata.ipd_frac_multi_peak >= max_ipd_multi_peak:
        reasons.append(
            f"ipd_frac_multi_peak = {metadata.ipd_frac_multi_peak:.1f}% >= {max_ipd_multi_peak:.1f}% "
            f"(partially resolved visual double)"
        )

    if metadata.ipd_gof_harmonic_amplitude >= max_ipd_harmonic_amp:
        reasons.append(
            f"ipd_gof_harmonic_amplitude = {metadata.ipd_gof_harmonic_amplitude:.3f} >= {max_ipd_harmonic_amp:.3f} "
            f"(elongated PSF / blended binary)"
        )

    parallax_snr = metadata.parallax_mas / metadata.parallax_error_mas
    if parallax_snr < min_parallax_snr:
        reasons.append(f"parallax_over_error = {parallax_snr:.1f} < {min_parallax_snr:.1f}")

    return GateResult(
        gate_name="Gate3_SpuriousSignal_ScanHarmonics",
        passed=(len(reasons) == 0),
        severity="HARD",
        metrics={
            "delta_bic_h1_vs_h_scan": round(comparison.delta_bic_h1_vs_h_scan, 2),
            "spurious_signal_score": metadata.spurious_signal_score,
            "ipd_frac_multi_peak": metadata.ipd_frac_multi_peak,
            "ipd_gof_harmonic_amplitude": metadata.ipd_gof_harmonic_amplitude,
            "visibility_periods_used": metadata.visibility_periods_used,
            "parallax_over_error": round(parallax_snr, 2),
        },
        reasons=reasons,
    )
