from __future__ import annotations

from pathlib import Path

from star_finder.joint_hunt import write_rnaas_catalog_manuscript


def test_write_rnaas_catalog_manuscript_passes_linter(tmp_path: Path) -> None:
    sample_records = [
        {
            "source_id": 5533159123491456,
            "mast": {"tic_id": "347021893", "galex_uv_excess": False},
            "science_tag": "DARK_OR_FAINT_COMPANION_3D",
            "p_ast_days": 960.79,
            "p_rv_days": 953.68,
            "inc_deg": 51.5,
            "m2_min_msun": 0.554,
            "k1_ast_kms": 6.65,
            "k1_rv_kms": 4.32,
            "pos_corr_r": 0.98,
            "delta_bic_h0": 240.5,
            "blind_period_match": True,
            "is_dark_consistent": True,
        },
        {
            "source_id": 6906483506368512,
            "mast": {"tic_id": "328252574", "galex_uv_excess": True},
            "science_tag": "WHITE_DWARF_UV_CANDIDATE",
            "p_ast_days": 343.22,
            "p_rv_days": 343.06,
            "inc_deg": 89.4,
            "m2_min_msun": 0.520,
            "k1_ast_kms": 14.75,
            "k1_rv_kms": 17.14,
            "pos_corr_r": 0.96,
            "delta_bic_h0": 185.0,
            "blind_period_match": True,
            "is_dark_consistent": True,
        },
    ]
    tex_path, bib_path, lint = write_rnaas_catalog_manuscript(sample_records, tmp_path)
    assert tex_path.exists()
    assert bib_path.exists()
    assert lint["passed"], f"RNAAS catalog lint failed: {lint}"
    assert lint["n_tables"] == 1
    assert lint["n_figures"] == 0
    assert lint["abstract_words"] <= 150
    assert lint["total_words"] <= 1500
