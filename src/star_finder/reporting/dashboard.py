"""Run-level screening funnel & ranked triage dashboard generator."""

from __future__ import annotations

import json
from pathlib import Path

from star_finder.schemas import VettingDossier

_TIER_ORDER = {"GOLD": 0, "SILVER": 1, "CANDIDATE": 2, "REJECTED": 3}


def build_triage_dashboard(
    dossiers: list[VettingDossier],
    output_dir: str | Path,
    findings_subdir: str = "findings",
) -> tuple[Path, Path]:
    """Build triage_dashboard.md and triage_funnel.json summarizing an entire screening run."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    total = len(dossiers)
    gate_pass_counts: dict[str, int] = {}
    gate_fail_counts: dict[str, int] = {}
    for d in dossiers:
        for g in d.gates:
            gate_pass_counts[g.gate_name] = gate_pass_counts.get(g.gate_name, 0) + (1 if g.passed else 0)
            gate_fail_counts[g.gate_name] = gate_fail_counts.get(g.gate_name, 0) + (0 if g.passed else 1)

    survivors = [d for d in dossiers if d.passed_all_gates]
    survivors.sort(
        key=lambda d: (
            _TIER_ORDER.get(d.confidence_tier, 9),
            -d.model_comparison.delta_bic_h1_vs_h0,
        )
    )

    funnel = {
        "total_screened": total,
        "total_passed_all_gates": len(survivors),
        "total_rejected": total - len(survivors),
        "gate_pass_counts": gate_pass_counts,
        "gate_fail_counts": gate_fail_counts,
        "class_breakdown": {},
    }
    for d in survivors:
        cls = d.classification.value
        funnel["class_breakdown"][cls] = funnel["class_breakdown"].get(cls, 0) + 1

    funnel_path = out / "triage_funnel.json"
    funnel_path.write_text(json.dumps(funnel, indent=2), encoding="utf-8")

    funnel_rows = [
        f"| `{gname}` | {gate_pass_counts[gname]} | {gate_fail_counts[gname]} |"
        for gname in sorted(gate_pass_counts)
    ]

    finalist_rows: list[str] = []
    for d in survivors:
        c0 = d.model_comparison.h1_kepler.components[0]
        nov = d.archival_novelty.novelty_status.value if d.archival_novelty else "UNCHECKED"
        rel_dir = f"{findings_subdir}/{d.source_id}"
        has_pack = (out / findings_subdir / d.source_id / "rnaas_manuscript.tex").exists()
        links = (
            f"[RNAAS]({rel_dir}/rnaas_manuscript.tex) / [Outreach]({rel_dir}/outreach_packet.md)"
            if has_pack
            else f"[Dossier](dossiers/{d.source_id}_dossier.md)"
        )
        finalist_rows.append(
            f"| `{d.source_id}` | **{d.confidence_tier}** | `{d.classification.value}` | `{nov}` | "
            f"{c0.period_days:.1f} | {c0.m2_min_mjup:.2f} | {d.model_comparison.delta_bic_h1_vs_h0:.1f} | {links} |"
        )

    md = "\n".join(
        [
            "# `star_finder` Screening Triage Dashboard",
            "",
            f"- **Total Sources Screened:** {total}",
            f"- **Surviving Finalists (All Gates Passed):** {len(survivors)}",
            f"- **Rejected / Single-Star Nulls:** {total - len(survivors)}",
            "",
            "## Deterministic Gate Funnel",
            "",
            "| Gate | Passed | Vetoed |",
            "|---|---:|---:|",
            *(funnel_rows or ["| *(none)* | 0 | 0 |"]),
            "",
            "## Ranked Surviving Finalists",
            "",
            "| Source ID | Tier | Classification | Novelty | Period (d) | $M_{2,\\min}$ ($M_{\\rm Jup}$) | $\\Delta\\mathrm{BIC}_{H0}$ | Artifacts |",
            "|---|---|---|---|---:|---:|---:|---|",
            *(finalist_rows or ["| *(no surviving finalists)* | - | - | - | - | - | - | - |"]),
            "",
        ]
    )

    dash_path = out / "triage_dashboard.md"
    dash_path.write_text(md, encoding="utf-8")
    return dash_path, funnel_path
