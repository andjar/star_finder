"""End-to-end blind benchmark tests verifying 0% FPR on nulls/impostors and recovery of planets & BH/NS."""

from __future__ import annotations

from pathlib import Path

from star_finder.io.gaia_dr4 import get_adql_query, load_epoch_csv
from star_finder.pipeline import run_benchmark
from star_finder.schemas import CandidateClass


def test_end_to_end_blind_falsification_benchmark(tmp_path: Path) -> None:
    metrics, dossiers = run_benchmark(output_dir=tmp_path, seed=20261202, write_dossiers=True)

    # Zero false positives across all clean nulls, CCD outliers, scan-angle harmonics, and twin binaries!
    assert metrics.false_positives == 0, (
        f"False positive leaked through harness: "
        f"{[r for r in metrics.per_target_rows if (not r['truth_is_discovery']) and r['passed_all_gates']]}"
    )

    # 100% blind recovery across 1-planet, 2-planet, dormant NS, and dormant BH targets
    assert metrics.recall == 1.0, (
        f"Missed real discovery: "
        f"{[r for r in metrics.per_target_rows if r['truth_is_discovery'] and (not r['passed_all_gates'])]}"
    )

    by_id = {d.source_id: d for d in dossiers}
    # Verify exact astrophysical classifications
    bh_dossiers = [d for sid, d in by_id.items() if "DORMANT_BH" in sid]
    ns_dossiers = [d for sid, d in by_id.items() if "DORMANT_NS" in sid]
    two_p_dossiers = [d for sid, d in by_id.items() if "EXOPLANET_2P" in sid]
    one_p_dossiers = [d for sid, d in by_id.items() if "EXOPLANET_1P" in sid]

    assert all(d.classification == CandidateClass.COMPACT_OBJECT_BH_CANDIDATE for d in bh_dossiers)
    assert all(d.classification == CandidateClass.COMPACT_OBJECT_NS_CANDIDATE for d in ns_dossiers)
    assert all(d.classification == CandidateClass.MULTI_PLANET_SYSTEM for d in two_p_dossiers)
    assert all(d.classification == CandidateClass.EXOPLANET_CANDIDATE for d in one_p_dossiers)

    # Verify exported dossiers, diagnostic PNGs, and ExoPlanetLab CSVs round-trip cleanly
    export_csvs = list((tmp_path / "exoplanetlab_exports").glob("*_epoch_astrometry.csv"))
    assert len(export_csvs) == metrics.true_positives
    loaded = load_epoch_csv(export_csvs[0])
    assert loaded.n_epochs > 40

    pngs = list((tmp_path / "dossiers").glob("*_diagnostic.png"))
    assert len(pngs) == metrics.true_positives


def test_adql_templates_available() -> None:
    q1 = get_adql_query("nearby-mdwarfs")
    q2 = get_adql_query("compact-objects")
    assert "gaiadr4.gaia_source" in q1
    assert "gaiadr4.all_source_rvs" in q2
