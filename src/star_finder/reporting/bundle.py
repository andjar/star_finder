"""Zenodo-ready reproducibility bundle packer with CITATION.cff and SHA-256 manifest verification."""

from __future__ import annotations

import datetime
import hashlib
import json
import zipfile
from pathlib import Path

from star_finder import __version__
from star_finder.reporting.rnaas import load_author_profile
from star_finder.schemas import AuthorProfile, VettingDossier


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_citation_cff(
    dossier: VettingDossier,
    output_path: str | Path,
    author: AuthorProfile | None = None,
) -> Path:
    """Write a valid CITATION.cff metadata file for one-click Zenodo DOI minting."""
    auth = author or load_author_profile()
    parts = auth.name.strip().split()
    given = " ".join(parts[:-1]) if len(parts) > 1 else auth.name
    family = parts[-1] if len(parts) > 1 else auth.name
    today = datetime.date.today().isoformat()

    cff = "\n".join(
        [
            'cff-version: 1.2.0',
            f'title: "Gaia DR4 Astrometric Discovery Reproducibility Package: {dossier.source_id}"',
            'message: "If you use this data or analysis package, please cite this Zenodo deposit and ESA Gaia DR4."',
            'type: dataset',
            f'version: "{__version__}"',
            f'date-released: "{today}"',
            f'repository-code: "{auth.repo_url}"',
            'license: CC-BY-4.0',
            'authors:',
            f'  - family-names: "{family}"',
            f'    given-names: "{given}"',
            f'    affiliation: "{auth.affiliation}"',
            f'    orcid: "https://orcid.org/{auth.orcid}"',
            "",
        ]
    )
    out = Path(output_path)
    out.write_text(cff, encoding="utf-8")
    return out


def create_reproducibility_bundle(
    finding_dir: str | Path,
    dossier: VettingDossier,
    author: AuthorProfile | None = None,
    run_config: dict | None = None,
) -> Path:
    """Package all artifacts in finding_dir into a SHA-256-verified Zenodo reproducibility_bundle.zip."""
    fdir = Path(finding_dir)
    fdir.mkdir(parents=True, exist_ok=True)

    # Write CITATION.cff and run_config.json into finding_dir before zipping
    write_citation_cff(dossier, fdir / "CITATION.cff", author=author)
    cfg_payload = {
        "star_finder_version": __version__,
        "source_id": dossier.source_id,
        "classification": dossier.classification.value,
        "confidence_tier": dossier.confidence_tier,
        "passed_all_gates": dossier.passed_all_gates,
        "harness_config": run_config or {},
    }
    (fdir / "run_config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

    zip_path = fdir / "reproducibility_bundle.zip"
    files_to_pack = sorted(
        p for p in fdir.iterdir() if p.is_file() and p.name not in ("reproducibility_bundle.zip", "SHA256SUMS.txt")
    )

    manifest_lines: list[str] = []
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in files_to_pack:
            raw = file_path.read_bytes()
            digest = _sha256_bytes(raw)
            manifest_lines.append(f"{digest}  {file_path.name}")
            zf.writestr(file_path.name, raw)

        manifest_text = "\n".join(manifest_lines) + "\n"
        (fdir / "SHA256SUMS.txt").write_text(manifest_text, encoding="utf-8")
        zf.writestr("SHA256SUMS.txt", manifest_text.encode("utf-8"))

    return zip_path


def verify_bundle_checksums(zip_path: str | Path) -> tuple[bool, list[str]]:
    """Verify every file inside reproducibility_bundle.zip matches its SHA256SUMS.txt entry."""
    errors: list[str] = []
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        names = set(zf.namelist())
        if "SHA256SUMS.txt" not in names:
            return False, ["Missing SHA256SUMS.txt in archive."]
        manifest = zf.read("SHA256SUMS.txt").decode("utf-8").strip().splitlines()
        if not manifest:
            return False, ["SHA256SUMS.txt is empty."]
        for line in manifest:
            expected_hash, fname = line.split("  ", maxsplit=1)
            if fname not in names:
                errors.append(f"Listed file missing from zip: {fname}")
                continue
            actual_hash = _sha256_bytes(zf.read(fname))
            if actual_hash != expected_hash:
                errors.append(f"Checksum mismatch for {fname}: expected {expected_hash}, got {actual_hash}")
    return (len(errors) == 0), errors
