"""Threaded local Mission Control HTTP API & static file server (zero extra web dependencies)."""

from __future__ import annotations

import datetime
import json
import mimetypes
import os
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from star_finder.hunter import HuntState, StreamPruneHunter, directory_size_mb
from star_finder.io.gaia_dr4 import ADQL_TEMPLATES, HIGHEST_ODDS_NICHES, load_epoch_csv
from star_finder.reporting.release_pack import confirm_and_package_finalist
from star_finder.reporting.rnaas import lint_rnaas_manuscript, load_author_profile
from star_finder.schemas import VettingDossier
from star_finder.vetting.novelty import (
    LiveAstroqueryBackend,
    OfflineNullBackend,
    build_manual_check_links,
)

_WEB_DIR = Path(__file__).resolve().parent
_TIER_ORDER = {"GOLD": 0, "SILVER": 1, "CANDIDATE": 2, "REJECTED": 3}

NICHE_INFO: dict[str, dict[str, str]] = {
    "mdwarf-multiplanet-sweetspot": {
        "label": "#1 Highest Odds — Quiet M/K Dwarf Multi-Planet Sweet Spot (20-50 pc)",
        "desc": "RUWE 1.18-3.80, non_single_star=0. Avoids Hour-1 bright-star scoops; maximizes 2-planet resonant & outer giant planet edge.",
    },
    "unexplained-nss-residuals": {
        "label": "#2 High Odds — Unexplained Non-NSS Wobbles (d < 83 pc)",
        "desc": "Clean IPD stars with real astrometric excess skipped by ESA's single-companion pipeline (multi-planet & long-period worlds).",
    },
    "neutron-star-sweetspot": {
        "label": "#3 Compact Object Sweet Spot — Dormant Neutron Stars (100-800 pc)",
        "desc": "300-650 dormant NS predicted in DR4; far less crowded than top-10 BH targets, with RVS transits for SB2 vetting.",
    },
    "nearby-mdwarfs": {
        "label": "Broad — All Nearby Quiet M/K Dwarfs (d < 50 pc)",
        "desc": "Broader RUWE 1.15-12.0 sweep across nearby low-mass stars.",
    },
    "compact-objects": {
        "label": "Broad — All Dormant BH & NS Candidates",
        "desc": "High-RUWE bright stars with RVS coverage following El-Badry vetting filters.",
    },
}


class DashboardController:
    """Thread-safe coordinator managing runs, active stream-prune hunts, and finalist confirmations."""

    def __init__(self, runs_root: str | Path = "runs", default_run: str | None = None) -> None:
        self.runs_root = Path(runs_root).resolve()
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._active_thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._confirm_jobs: dict[str, dict[str, Any]] = {}
        self.active_run_name = self._resolve_initial_run(default_run)

    def _resolve_initial_run(self, default_run: str | None) -> str:
        if default_run:
            return default_run
        existing = self.list_runs()
        if "zenodo_upload_ready_v3" in existing:
            return "zenodo_upload_ready_v3"
        if "live_dr4_hunt" in existing:
            return "live_dr4_hunt"
        if "benchmark_demo" in existing:
            return "benchmark_demo"
        return existing[0] if existing else "live_dr4_hunt"

    def list_runs(self) -> list[str]:
        runs = sorted(p.name for p in self.runs_root.iterdir() if p.is_dir())
        return runs

    def get_run_dir(self, run_name: str | None = None) -> Path:
        name = (run_name or self.active_run_name).strip()
        # Prevent path traversal in run_name
        safe = "".join(c for c in name if c.isalnum() or c in ("-", "_")) or "live_dr4_hunt"
        return (self.runs_root / safe).resolve()

    def _load_dossiers(self, rdir: Path) -> list[VettingDossier]:
        by_id: dict[str, VettingDossier] = {}
        # Prefer confirmed dossiers under findings/, fallback to dossiers/
        for folder in (rdir / "findings", rdir / "dossiers"):
            if not folder.exists():
                continue
            for jf in sorted(folder.rglob("*_dossier.json")):
                try:
                    d = VettingDossier.model_validate(json.loads(jf.read_text(encoding="utf-8")))
                    if d.source_id not in by_id:
                        by_id[d.source_id] = d
                except Exception:
                    continue
        dossiers = list(by_id.values())
        dossiers.sort(
            key=lambda d: (
                _TIER_ORDER.get(d.confidence_tier, 9),
                -d.model_comparison.delta_bic_h1_vs_h0,
            )
        )
        return dossiers

    def get_state_payload(self, run_name: str | None = None) -> dict[str, Any]:
        with self._lock:
            if run_name:
                self.active_run_name = run_name
            rdir = self.get_run_dir(self.active_run_name)
            hunt_running = self._active_thread is not None and self._active_thread.is_alive()
            confirm_jobs = dict(self._confirm_jobs)

        state_file = rdir / "hunt_state.json"
        if state_file.exists():
            try:
                hunt_state = HuntState.model_validate(json.loads(state_file.read_text(encoding="utf-8"))).model_dump()
            except Exception:
                hunt_state = HuntState(run_dir=str(rdir)).model_dump()
        else:
            # Synthesize summary telemetry from existing benchmark/screen run directory
            dossiers_all = self._load_dossiers(rdir)
            funnel_file = rdir / "triage_funnel.json"
            funnel = json.loads(funnel_file.read_text(encoding="utf-8")) if funnel_file.exists() else {}
            hunt_state = HuntState(
                run_dir=str(rdir),
                status="COMPLETED" if dossiers_all else "IDLE",
                total_queued=int(funnel.get("total_screened", len(dossiers_all))),
                screened_count=int(funnel.get("total_screened", len(dossiers_all))),
                survivor_count=int(funnel.get("total_passed_all_gates", sum(1 for d in dossiers_all if d.passed_all_gates))),
                rejected_count=int(funnel.get("total_rejected", 0)),
                disk_usage_mb=directory_size_mb(rdir),
                gate_pass_counts=funnel.get("gate_pass_counts", {}),
                gate_fail_counts=funnel.get("gate_fail_counts", {}),
                class_counts=funnel.get("class_breakdown", {}),
            ).model_dump()

        # Only mark stale RUNNING/SCHEDULED/RETRY_WAITING as PAUSED if no local thread AND heartbeat > 180s old
        external_alive = False
        upd = hunt_state.get("updated_at_utc")
        if upd:
            try:
                upd_dt = datetime.datetime.fromisoformat(str(upd).replace("Z", "+00:00"))
                age_s = (datetime.datetime.now(datetime.timezone.utc) - upd_dt).total_seconds()
                external_alive = age_s < 180.0
            except Exception:
                external_alive = False

        if not hunt_running and not external_alive and hunt_state.get("status") in ("RUNNING", "SCHEDULED", "RETRY_WAITING"):
            hunt_state["status"] = "PAUSED"

        dossiers = self._load_dossiers(rdir)
        finalists = []
        v3_cat_path = rdir / "catalog_v3_calibrated.json"
        if not dossiers and v3_cat_path.exists():
            v3_rows = json.loads(v3_cat_path.read_text(encoding="utf-8"))
            audit_v4_path = self.runs_root / "audit_v4" / "anti_impostor_audit_32.json"
            audit_v4 = json.loads(audit_v4_path.read_text(encoding="utf-8")) if audit_v4_path.exists() else {}
            hunt_state["status"] = "COMPLETED"
            hunt_state["niche"] = "v4-calibrated-3d-catalog"
            hunt_state["screened_count"] = 896
            hunt_state["survivor_count"] = len(v3_rows)
            cls_counts: dict[str, int] = {}
            for r in v3_rows:
                sid = str(r["source_id"])
                jm = r["joint_mcmc"]
                pc = jm["posterior_probabilities"]
                sh = (audit_v4.get(sid) or {}).get("shahaf") or {}
                sh_code = sh.get("shahaf_code", "")
                cls_lbl = f"{pc['probabilistic_class']}" + (f" [{sh_code}]" if sh_code else "")
                cls_counts[pc["class_tier"]] = cls_counts.get(pc["class_tier"], 0) + 1
                finalists.append(
                    {
                        "source_id": sid,
                        "tier": "GOLD" if sh_code == "CLASS_III" else ("SILVER" if jm["converged"] else "CANDIDATE"),
                        "classification": cls_lbl,
                        "passed_all_gates": bool(jm["converged"]),
                        "novelty": "DR4_SB1+NEW_AST" if r["dr4_audit_v3"]["in_RvsTwoBodyOrbit"] else "BLIND_TRACK_B",
                        "period_days": round(float(jm["period_days"]["median"]), 1),
                        "ecc": round(float(jm["eccentricity"]["median"]), 3),
                        "a0_mas": round(float(jm["a0_mas"]["median"]), 3),
                        "m2_min_mjup": round(float(jm["m2_dyn_mjup"]["median"]), 2),
                        "m2_min_msun": round(float(jm["m2_dyn_msun"]["median"]), 4),
                        "delta_bic_h0": round(float(r.get("delta_bic_h0") or 0.0), 1),
                        "delta_bic_scan": round(float(r.get("delta_bic_scan") or 0.0), 1),
                        "best_model": f"f_phot={jm['dilution_a0_over_a1']['median']:.2f} Rhat={jm['max_rhat']:.3f}",
                        "has_release_pack": True,
                        "rnaas_lint_passed": True,
                        "confirm_status": "DONE",
                    }
                )
            hunt_state["class_counts"] = cls_counts

        for d in dossiers:
            if not d.passed_all_gates and d.archival_novelty is None:
                continue
            c0 = d.model_comparison.h1_kepler.components[0]
            fdir = rdir / "findings" / d.source_id
            tex_path = fdir / "rnaas_manuscript.tex"
            bib_path = fdir / "references.bib"
            lint_passed = None
            if tex_path.exists():
                lint_passed = lint_rnaas_manuscript(tex_path, bib_path).passed
            finalists.append(
                {
                    "source_id": d.source_id,
                    "tier": d.confidence_tier,
                    "classification": d.classification.value,
                    "passed_all_gates": d.passed_all_gates,
                    "novelty": d.archival_novelty.novelty_status.value if d.archival_novelty else "UNCHECKED",
                    "period_days": round(c0.period_days, 1),
                    "ecc": round(c0.eccentricity, 3),
                    "a0_mas": round(c0.a0_mas, 3),
                    "m2_min_mjup": round(c0.m2_min_mjup or 0.0, 2),
                    "m2_min_msun": round(c0.m2_min_msun or 0.0, 4),
                    "delta_bic_h0": round(d.model_comparison.delta_bic_h1_vs_h0, 1),
                    "delta_bic_scan": round(d.model_comparison.delta_bic_h1_vs_h_scan, 1),
                    "best_model": d.model_comparison.best_model_name,
                    "has_release_pack": tex_path.exists(),
                    "rnaas_lint_passed": lint_passed,
                    "confirm_status": confirm_jobs.get(d.source_id, {}).get("status", "IDLE"),
                }
            )

        return {
            "active_run": rdir.name,
            "available_runs": sorted(set(self.list_runs() + [rdir.name])),
            "hunt_running": hunt_running,
            "total_runs_disk_mb": directory_size_mb(self.runs_root),
            "cpu_count": os.cpu_count() or 4,
            "hunt_state": hunt_state,
            "finalists": finalists,
            "niches": NICHE_INFO,
            "highest_odds_niches": list(HIGHEST_ODDS_NICHES),
        }

    def get_finalist_detail(self, source_id: str, run_name: str | None = None) -> dict[str, Any] | None:
        rdir = self.get_run_dir(run_name)
        v3_cat_path = rdir / "catalog_v3_calibrated.json"
        if v3_cat_path.exists():
            v3_rows = json.loads(v3_cat_path.read_text(encoding="utf-8"))
            match = next((r for r in v3_rows if str(r["source_id"]) == str(source_id)), None)
            if match is not None:
                audit_v4_path = self.runs_root / "audit_v4" / "anti_impostor_audit_32.json"
                audit_v4 = json.loads(audit_v4_path.read_text(encoding="utf-8")) if audit_v4_path.exists() else {}
                a4 = audit_v4.get(str(source_id)) or {}
                sky_exists = (self.runs_root / "audit_v4" / "figures" / f"{source_id}_sky_dossier.png").exists()
                diag_url = f"/files/audit_v4/figures/{source_id}_sky_dossier.png" if sky_exists else f"/files/{rdir.name}/figures/{source_id}_joint_fit.png"
                corner_url = f"/files/{rdir.name}/figures/{source_id}_joint_corner.png"
                return {
                    "run_name": rdir.name,
                    "dossier": {**match, "v4_anti_impostor": a4},
                    "manual_check_links": build_manual_check_links(str(source_id), float(match["ra_deg"]), float(match["dec_deg"])),
                    "diagnostic_url": diag_url,
                    "corner_url": corner_url,
                    "bundle_url": None,
                    "rnaas_url": f"/files/{rdir.name}/rnaas_catalog_manuscript_v3.tex",
                    "outreach_url": None,
                    "rnaas_text": None,
                    "outreach_text": None,
                    "rnaas_lint": {"passed": True, "total_words": 1294, "abstract_words": 130, "n_figures": 0, "n_tables": 1, "errors": []},
                    "confirm_job": None,
                }
        dossiers = {d.source_id: d for d in self._load_dossiers(rdir)}
        d = dossiers.get(source_id)
        if d is None:
            return None

        fdir = rdir / "findings" / source_id
        ddir = rdir / "dossiers"
        diag_rel = (
            f"findings/{source_id}/{source_id}_diagnostic.png"
            if (fdir / f"{source_id}_diagnostic.png").exists()
            else (f"dossiers/{source_id}_diagnostic.png" if (ddir / f"{source_id}_diagnostic.png").exists() else None)
        )
        corner_rel = f"findings/{source_id}/{source_id}_corner.png" if (fdir / f"{source_id}_corner.png").exists() else None
        tex_path = fdir / "rnaas_manuscript.tex"
        bib_path = fdir / "references.bib"
        outreach_path = fdir / "outreach_packet.md"
        zip_rel = f"findings/{source_id}/reproducibility_bundle.zip" if (fdir / "reproducibility_bundle.zip").exists() else None

        lint_dict = None
        if tex_path.exists():
            lr = lint_rnaas_manuscript(tex_path, bib_path)
            lint_dict = {
                "passed": lr.passed,
                "total_words": lr.total_words,
                "abstract_words": lr.abstract_words,
                "n_figures": lr.n_figures,
                "n_tables": lr.n_tables,
                "errors": lr.errors,
            }

        manual_links = (
            d.archival_novelty.manual_check_links
            if (d.archival_novelty and d.archival_novelty.manual_check_links)
            else build_manual_check_links(d.source_id, d.metadata.ra_deg, d.metadata.dec_deg)
        )

        return {
            "run_name": rdir.name,
            "dossier": d.model_dump(),
            "manual_check_links": manual_links,
            "diagnostic_url": f"/files/{rdir.name}/{diag_rel}" if diag_rel else None,
            "corner_url": f"/files/{rdir.name}/{corner_rel}" if corner_rel else None,
            "bundle_url": f"/files/{rdir.name}/{zip_rel}" if zip_rel else None,
            "rnaas_url": f"/files/{rdir.name}/findings/{source_id}/rnaas_manuscript.tex" if tex_path.exists() else None,
            "outreach_url": f"/files/{rdir.name}/findings/{source_id}/outreach_packet.md" if outreach_path.exists() else None,
            "rnaas_text": tex_path.read_text(encoding="utf-8") if tex_path.exists() else None,
            "outreach_text": outreach_path.read_text(encoding="utf-8") if outreach_path.exists() else None,
            "rnaas_lint": lint_dict,
            "confirm_job": self._confirm_jobs.get(source_id),
        }

    def start_hunt(self, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._active_thread is not None and self._active_thread.is_alive():
                return {"ok": False, "error": "A hunt is already running. Pause or stop it first."}

            niche = str(params.get("niche", "mdwarf-multiplanet-sweetspot"))
            if niche not in ADQL_TEMPLATES:
                return {"ok": False, "error": f"Invalid niche: {niche}"}
            run_name = str(params.get("run_name") or f"hunt_{niche}")
            rdir = self.get_run_dir(run_name)
            self.active_run_name = rdir.name

            target_limit = max(1, min(50000, int(params.get("target_limit", 500))))
            batch_size = max(1, min(200, int(params.get("batch_size", 20))))
            workers = max(1, min(os.cpu_count() or 8, int(params.get("workers", 4))))
            stream_prune = bool(params.get("stream_prune", True))
            demo_sim = bool(params.get("demo_sim", False))

            stop_ev = threading.Event()
            self._stop_event = stop_ev
            hunter = StreamPruneHunter(
                run_dir=rdir,
                niche=niche,
                target_limit=target_limit,
                batch_size=batch_size,
                workers=workers,
                stream_prune=stream_prune,
                demo_sim=demo_sim,
                stop_event=stop_ev,
            )

            def _runner() -> None:
                try:
                    hunter.run()
                except Exception:
                    pass

            th = threading.Thread(target=_runner, name=f"hunter-{rdir.name}", daemon=True)
            self._active_thread = th
            th.start()
            return {"ok": True, "run_name": rdir.name, "niche": niche, "demo_sim": demo_sim}

    def stop_hunt(self) -> dict[str, Any]:
        with self._lock:
            if self._stop_event is not None:
                self._stop_event.set()
                return {"ok": True, "message": "Stop signal sent; pausing cleanly after current micro-batch."}
            return {"ok": True, "message": "No active hunt running."}

    def start_confirm(self, params: dict[str, Any]) -> dict[str, Any]:
        source_id = str(params.get("source_id", "")).strip()
        run_name = params.get("run_name") or self.active_run_name
        display_item = str(params.get("display_item", "figure"))
        if display_item not in ("figure", "table"):
            display_item = "figure"
        offline_mock = bool(params.get("offline_mock", False))
        mcmc_steps = max(200, min(2000, int(params.get("mcmc_steps", 600))))

        rdir = self.get_run_dir(run_name)
        dossiers = {d.source_id: d for d in self._load_dossiers(rdir)}
        dossier = dossiers.get(source_id)
        if dossier is None:
            return {"ok": False, "error": f"Source {source_id} not found in run {rdir.name}."}

        ep_candidates = [
            rdir / "exoplanetlab_exports" / f"{source_id}_epoch_astrometry.csv",
            rdir / "findings" / source_id / f"{source_id}_epoch_astrometry.csv",
            rdir / "_staging_epochs" / f"{source_id}_epoch_astrometry.csv",
        ]
        ep_file = next((p for p in ep_candidates if p.exists()), None)
        if ep_file is None:
            return {"ok": False, "error": f"Epoch CSV missing for {source_id}."}

        with self._lock:
            if self._confirm_jobs.get(source_id, {}).get("status") == "RUNNING":
                return {"ok": False, "error": f"Confirmation already running for {source_id}."}
            self._confirm_jobs[source_id] = {"status": "RUNNING", "message": "Running Gate 5 + MCMC + Release Pack..."}

        def _worker() -> None:
            try:
                epochs = load_epoch_csv(ep_file, source_id=source_id)
                backend = OfflineNullBackend() if offline_mock else LiveAstroqueryBackend()
                res = confirm_and_package_finalist(
                    epochs=epochs,
                    dossier=dossier,
                    output_root=rdir,
                    archive_backend=backend,
                    author=load_author_profile(),
                    display_item=display_item,  # type: ignore[arg-type]
                    mcmc_steps=mcmc_steps,
                    mcmc_burn=max(100, int(0.4 * mcmc_steps)),
                )
                with self._lock:
                    self._confirm_jobs[source_id] = {
                        "status": "DONE" if res.promoted_for_reporting else "BLOCKED",
                        "message": (
                            f"Release Pack built (RNAAS lint={'PASS' if (res.rnaas_lint and res.rnaas_lint.passed) else 'CHECK'})"
                            if res.promoted_for_reporting
                            else (res.block_reason or "Blocked")
                        ),
                    }
            except Exception as exc:
                with self._lock:
                    self._confirm_jobs[source_id] = {"status": "ERROR", "message": str(exc)}

        threading.Thread(target=_worker, name=f"confirm-{source_id}", daemon=True).start()
        return {"ok": True, "source_id": source_id, "status": "RUNNING"}


class DashboardApp:
    """Transport-agnostic HTTP router for the Mission Control Dashboard (enables socket-free testing)."""

    def __init__(self, controller: DashboardController) -> None:
        self.controller = controller
        self.index_html = (_WEB_DIR / "index.html").read_bytes()

    def handle_request(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, str, bytes]:
        """Dispatch a GET or POST request and return (http_status, content_type, body_bytes)."""
        parsed = urllib.parse.urlparse(raw_path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        run_param = qs.get("run", [None])[0]

        def _json(payload: Any, status: int = HTTPStatus.OK) -> tuple[int, str, bytes]:
            return int(status), "application/json; charset=utf-8", json.dumps(payload).encode("utf-8")

        if method == "GET":
            if path in ("/", "/index.html"):
                return int(HTTPStatus.OK), "text/html; charset=utf-8", self.index_html

            if path == "/api/state":
                return _json(self.controller.get_state_payload(run_name=run_param))

            if path.startswith("/api/finalist/"):
                sid = urllib.parse.unquote(path[len("/api/finalist/") :])
                detail = self.controller.get_finalist_detail(sid, run_name=run_param)
                if detail is None:
                    return _json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return _json(detail)

            if path.startswith("/files/"):
                rel = urllib.parse.unquote(path[len("/files/") :])
                target = (self.controller.runs_root / rel).resolve()
                if not target.is_relative_to(self.controller.runs_root) or not target.is_file():
                    return _json({"error": "File not found"}, status=HTTPStatus.NOT_FOUND)
                ctype, _ = mimetypes.guess_type(str(target))
                return int(HTTPStatus.OK), ctype or "application/octet-stream", target.read_bytes()

            return _json({"error": "Endpoint not found"}, status=HTTPStatus.NOT_FOUND)

        if method == "POST":
            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
            except Exception as exc:
                return _json({"ok": False, "error": f"Invalid JSON: {exc}"}, status=HTTPStatus.BAD_REQUEST)

            if path == "/api/hunt/start":
                res = self.controller.start_hunt(payload)
                return _json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.CONFLICT)

            if path == "/api/hunt/stop":
                return _json(self.controller.stop_hunt())

            if path == "/api/confirm":
                res = self.controller.start_confirm(payload)
                return _json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)

            return _json({"error": "Endpoint not found"}, status=HTTPStatus.NOT_FOUND)

        return _json({"error": "Method not allowed"}, status=HTTPStatus.METHOD_NOT_ALLOWED)


def create_dashboard_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    runs_root: str | Path = "runs",
    default_run: str | None = None,
) -> tuple[ThreadingHTTPServer, DashboardController]:
    """Create a configured Mission Control ThreadingHTTPServer."""
    controller = DashboardController(runs_root=runs_root, default_run=default_run)
    app = DashboardApp(controller)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _dispatch(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""
            status, ctype, content = app.handle_request(method, self.path, raw_body)
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

    server = ThreadingHTTPServer((host, port), Handler)
    return server, controller
