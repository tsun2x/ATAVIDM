"""TAVIDM - Traffic and Vehicle Intelligence Detection and Monitoring.

Flask application: YOLOv8m + ByteTrack detection pipeline, rule-based
violation detection, manual review queue, analytics, and reporting.
Decision-support tool only — violations are confirmed by human reviewers.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import re
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin, urlparse
from datetime import date, datetime
from pathlib import Path

from flask import (
    Flask,
    Response,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)

logger = logging.getLogger(__name__)

import config
from core import analytics as analytics_core
from core import auth
from core import support_diagnostics
from core import reports as reports_core
from core.annotated_writer import (
    annotated_final_path,
    download_name_for_annotated,
    mime_for_annotated_path,
)
from core.detection_config import (
    CANONICAL_VIOLATIONS,
    DETECTION_CLASSES,
    FROZEN_VEHICLE_DETECTOR_CLASSES,
    MODEL_FAMILY,
)
from core.violation_config import (
    ViolationConfigError,
    load_enabled_violations,
    save_enabled_violations,
    validate_enabled_violations,
    violation_catalog_for_ui,
    violation_groups_for_ui,
)
from core.detector import resolve_weights_path
from core.frame_extract import FrameExtractError, extract_first_frame, frame_path_for_video
from core.gpu_inference_slot import (
    PRIORITY_VIDEO_JOB,
    gpu_inference_slot,
)
from core.live_stream import mjpeg_generator, stream_manager
from core.media_serve import MediaPathError, resolve_under_roots, safe_media_response
from core.motorcycle_detail_scan import (
    DETAIL_SCAN_MANUAL_GPU_WAIT_SEC,
    MotorcycleDetailScanner,
)
from core.processing_preview import preview_hub
from core.processing_progress import ProgressTracker
from core.processing_jobs import build_processing_jobs_snapshot
from core.upload import (
    MIB, UPLOAD_FORM_HEADROOM, UPLOAD_LIMIT_KEY, UploadError, UploadSizeError,
    effective_upload_limit_mb, ensure_upload_dir, format_file_size,
    parse_upload_limit, save_video_file, validate_upload,
)
from core.upload_analytics import build_upload_processing_analytics
from core.upload_analytics import _tz as _application_timezone
from core.video_lifecycle import (
    VideoLifecycleError,
    delete_video_permanently,
    invalidate_processing_results_for_annotation_change,
    remove_processing_results,
)
from core.video_processor import ProcessVideoCancelled, ProcessVideoError, ProcessVideoResult, process_video
from database.sqlite_adapter import TemporalEvidenceNotReady
from database.review_revision import motorcycle_detail_review_revision
from core.recording_time import RecordingTimeError, normalize_recorded_at
from core.zone_config import (
    dumps_zones,
    parse_zones_json,
    zones_complete,
    zones_for_api,
)
from core.scene_annotation import serialize_scene_raw
from database import db

app = Flask(__name__)
app.config["SECRET_KEY"] = config.FLASK_SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH + UPLOAD_FORM_HEADROOM
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = config.SESSION_COOKIE_SECURE


@app.after_request
def _record_support_activity(response):
    support_diagnostics.record_request(request.endpoint, response.status_code, request.view_args)
    return response


@app.route("/api/support/diagnostics")
@auth.role_required("admin")
def api_support_diagnostics():
    """Export bounded operational data, with no raw logs, filenames or credentials."""
    allowed_classes = set(DETECTION_CLASSES) | {"person", "motorcycle", "truck", "car", "bus", "bicycle"}
    runs = db.support_processing_summary()
    for run in runs:
        raw_counts = run.pop("class_counts_json", None)
        try:
            parsed = json.loads(raw_counts or "{}")
        except (TypeError, ValueError):
            parsed = {}
        run["class_counts"] = {k: v for k, v in parsed.items() if k in allowed_classes and isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 100000000} if isinstance(parsed, dict) else {}
        raw_diagnostics = run.pop("diagnostics_json", None)
        try:
            diagnostics = json.loads(raw_diagnostics or "{}")
        except (TypeError, ValueError):
            diagnostics = {}
        if isinstance(diagnostics, dict):
            coverage = diagnostics.get("frame_coverage")
            if isinstance(coverage, dict):
                run["frame_coverage"] = {
                    key: coverage[key]
                    for key in ("advertised_frames", "decoded_frames", "inference_frames")
                    if type(coverage.get(key)) is int and 0 <= coverage[key] <= 2**53 - 1
                }
            counterflow = diagnostics.get("counterflow")
            if isinstance(counterflow, dict):
                from core.rule_types import COUNTERFLOW_OBSERVATION_KEYS

                counts = counterflow.get("observations")
                longest = counterflow.get("longest_opposite_sec")
                run["counterflow"] = {
                    "observations": {
                        key: counts[key] for key in COUNTERFLOW_OBSERVATION_KEYS
                        if isinstance(counts, dict) and type(counts.get(key)) is int
                        and 0 <= counts[key] <= 2**53 - 1
                    },
                    "longest_opposite_sec": longest
                    if type(longest) in (int, float) and 0 <= longest <= 10**9 else None,
                }
                duration = counterflow.get("required_duration_sec")
                if type(duration) in (int, float) and 0 <= duration <= 10**9:
                    run["counterflow"]["required_duration_sec"] = duration
            terminal_scene = diagnostics.get("illegal_terminal_scene")
            if isinstance(terminal_scene, dict):
                run["illegal_terminal_scene"] = {
                    key: terminal_scene[key]
                    for key in ("has_no_loading_zone", "has_activity_region")
                    if type(terminal_scene.get(key)) is bool
                }
            scan = diagnostics.get("pickup_person_scan")
            if isinstance(scan, dict):
                from core.pickup_person_scan import PICKUP_FAILURE_CODES, PICKUP_WEIGHTS_SOURCES

                pickup = {
                    f"scanner_{key}": scan[key]
                    for key in ("enabled", "loaded") if type(scan.get(key)) is bool
                }
                if "disabled_reason" in scan:
                    pickup["scanner_failed"] = bool(scan["disabled_reason"])
                for key, allowed in (
                    ("weights_source", PICKUP_WEIGHTS_SOURCES), ("failure_code", PICKUP_FAILURE_CODES),
                ):
                    value = scan.get(key)
                    if isinstance(value, str) and value in allowed:
                        pickup[f"scanner_{key}"] = value
                counts = scan.get("counters")
                if isinstance(counts, dict):
                    pickup.update({
                        key: counts[key]
                        for key in ("frames_scanned", "crops_scanned", "decision_kept")
                        if type(counts.get(key)) is int and 0 <= counts[key] <= 2**53 - 1
                    })
                collector = scan.get("collector")
                if isinstance(collector, dict):
                    if type(collector.get("enabled")) is bool:
                        pickup["collector_enabled"] = collector["enabled"]
                    for key in ("candidates", "persisted"):
                        count = collector.get(key)
                        if type(count) is int and 0 <= count <= 2**53 - 1:
                            pickup[key] = count
                run["pickup_review"] = pickup
            classes = diagnostics.get("model_classes")
            run["model_classes"] = [c for c in classes if isinstance(c, str) and c in allowed_classes][:30] if isinstance(classes, list) else None
            capabilities = diagnostics.get("rule_capabilities")
            run["rule_capabilities"] = [{"rule_name": c["rule_name"], "automatic_evaluation": c["automatic_evaluation"]}
                for c in capabilities if isinstance(c, dict) and c.get("rule_name") in CANONICAL_VIOLATIONS
                and isinstance(c.get("automatic_evaluation"), bool)][:20] if isinstance(capabilities, list) else None
        else:
            run["model_classes"] = None
            run["rule_capabilities"] = None
        # Database text fields may contain private data; export only known states.
        for key, allowed in (("status", {"queued", "running", "completed", "failed", "cancelled"}),):
            if run.get(key) not in allowed:
                run[key] = "unknown"
        run.pop("stage", None)
    payload = {"format_version": 2, "generated_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
               "notes": ["Request activity resets on restart. Recent CCTV activity is saved across restarts.", "Free-text errors, file names, paths, media, credentials and request parameters are excluded.", "Counts are observations, not accuracy measurements."],
               "recent_activity": support_diagnostics.recent_activity(),
               "recent_cctv_activity": support_diagnostics.recent_cctv_activity(),
               "recent_processing_runs": runs}
    return Response(json.dumps(payload, separators=(",", ":")), mimetype="application/json",
                    headers={"Content-Disposition": "attachment; filename=tavidm-diagnostics.json", "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

ensure_upload_dir()
db.init_db()
auth.ensure_default_admin()
# Reset any video left in 'processing' by a previous unclean shutdown so the
# sequential queue can pick it up cleanly on the next process request.
try:
    db.recover_orphaned_processing()
except Exception:  # pragma: no cover - defensive; never block startup
    pass

CONDITIONS = ["morning", "peak", "nighttime"]
STATUSES = ["confirmed", "dismissed", "pending"]

# video_id -> {"state": "processing"|"done"|"error", "error": str|None}
_processing_jobs: dict[int, dict] = {}
_processing_cancel_events: dict[int, threading.Event] = {}
_uploaded_frame_jobs: dict[int, dict[str, Any]] = {}
_uploaded_frame_jobs_lock = threading.Lock()
_uploaded_frame_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="upload-frame")

# Shared two-slot reservation for local inference callers. Durable SQLite claims
# additionally cap uploaded-video jobs across app processes and apply the
# configurable per-account processing limit.
_gpu_slot = gpu_inference_slot()
# Bounded wait for the device before a queued video job is put back at the head
# of the queue and retried. Never blocks a thread forever.
_VIDEO_JOB_GPU_WAIT_SEC = 600.0

# Local wake-up/UI mirror only; SQLite processing_runs is the durable queue and
# the source of truth for claims. Each mirror entry carries the validated
# violation snapshot + run id for compatibility with the existing interface.
# Entry shape: (video_id, enabled_violations_tuple, run_id)
_process_queue: list[tuple[int, tuple[str, ...], int]] = []
_queue_lock = threading.Lock()
_queue_cv = threading.Condition(_queue_lock)
# Compatibility pointer for a currently processing video. With multiple workers,
# _running_video_ids is the authoritative set of active local videos.
_running_video_id: int | None = None
_running_video_ids: set[int] = set()
# Per-video token for the worker attempt that added the id to _running_video_ids.
# Stale cleanup may change the legacy marker only while its token is still current.
_local_attempt_tokens: dict[int, object] = {}
_worker_shutdown = threading.Event()
_worker_thread: threading.Thread | None = None
_worker_threads: list[threading.Thread] = []
_worker_started = False
_worker_start_lock = threading.Lock()


# ---------------------------------------------------------------------------
# UI mapping helpers
# ---------------------------------------------------------------------------

def _vtype_slug(vtype: str) -> str:
    slug = vtype.lower().replace("/", " ").replace("-", " ")
    return "-".join(part for part in slug.split() if part)


def _format_duration(duration_sec: float | None) -> str:
    if not duration_sec:
        return "—"
    total = int(duration_sec)
    minutes, seconds = divmod(total, 60)
    return f"{minutes}:{seconds:02d}"


def _int_query_arg(name: str, default: int) -> int:
    try:
        return int(request.args.get(name, default))
    except (TypeError, ValueError):
        return default


def _db_video_to_ui(row: dict) -> dict:
    condition = row.get("condition") or "peak"
    status = row.get("status") or ("processed" if row.get("processed") else "uploaded")
    db_id = row["id"]
    job = _processing_jobs.get(db_id, {})
    latest_attempt = (
        db.get_latest_processing_run(db_id)
        if hasattr(db, "get_latest_processing_run")
        else None
    )
    current_result = None
    if hasattr(db, "get_current_completed_result_run"):
        current_result = db.get_current_completed_result_run(db_id)
    elif hasattr(db, "get_latest_completed_processing_run"):
        current_result = db.get_latest_completed_processing_run(db_id)
    annotated_ready = bool(current_result and current_result.get("annotated_video_ready"))
    result_run_id = current_result["id"] if current_result else None
    latest_run_id = latest_attempt["id"] if latest_attempt else None
    return {
        "id": f"vid-db-{db_id}",
        "db_id": db_id,
        "name": row["filename"],
        "filename": row["filename"],
        "location": f"Uploaded · {condition.title()}",
        "condition": condition,
        "duration": _format_duration(row.get("duration_sec")),
        "duration_sec": row.get("duration_sec"),
        "processed": bool(row.get("processed")),
        "status": status,
        "has_annotation": bool(row.get("annotation_id")),
        "template_id": row.get("template_id"),
        "filepath": row["filepath"],
        "created_at": row.get("created_at"),
        "recorded_at": row.get("recorded_at"),
        "file_size_bytes": row.get("file_size_bytes"),
        "uploaded_by": row.get("uploaded_by"),
        "frame_url": f"/api/videos/{db_id}/frame",
        "source_video_url": f"/api/videos/{db_id}/media",
        "processing": job.get("state") == "processing",
        "annotated_video_ready": annotated_ready,
        "annotated_video_url": (
            f"/api/videos/{db_id}/annotated/{result_run_id}"
            if annotated_ready and result_run_id
            else None
        ),
        "latest_run_id": latest_run_id,
        "current_result_run_id": result_run_id,
        "latest_attempt_status": latest_attempt.get("status") if latest_attempt else None,
    }


def _extract_uploaded_video_frame(video_id: int, filepath: str, actor_user_id: int | None) -> None:
    """Prepare the annotation preview outside the long-running upload request."""
    if db.get_video(video_id) is None:
        return
    try:
        frame_path = extract_first_frame(filepath, video_id)
        if not Path(frame_path).is_file():
            raise FrameExtractError("Reference frame was not written to disk.")
        db.update_video(video_id, status="annotating")
        try:
            db.insert_video_history_event(
                video_id,
                "reference_frame_extracted",
                actor_user_id=actor_user_id,
                detail={"frame_ready": True},
            )
        except Exception:
            logger.exception("Failed to record frame history for video %s", video_id)
        state = {"state": "ready", "frame_path": frame_path}
    except FrameExtractError as exc:
        state = {"state": "failed", "error": str(exc)}
    except Exception:
        logger.exception("Reference frame extraction failed for video %s", video_id)
        state = {"state": "failed", "error": "Reference frame extraction failed."}
    with _uploaded_frame_jobs_lock:
        if db.get_video(video_id) is None:
            # A delete may have committed while this worker was decoding.
            _uploaded_frame_jobs.pop(video_id, None)
            try:
                frame_path_for_video(video_id).unlink(missing_ok=True)
            except OSError:
                logger.exception("Could not remove reference frame for deleted video %s", video_id)
            return
        _uploaded_frame_jobs[int(video_id)] = state


def _template_to_ui(row: dict) -> dict:
    return {
        "id": row["id"],
        "template_name": row["template_name"],
        "description": row.get("description") or "",
        "zones_json": row.get("zones_json") or "{}",
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at"),
        "last_used_at": row.get("last_used_at"),
        "usage_count": row.get("usage_count") or 0,
        "video_count": db.count_videos_for_template(row["id"]),
    }


def _is_admin_actor(actor: dict[str, Any] | None = None) -> bool:
    actor = actor or auth.current_user()
    return bool(actor and actor.get("role") == "admin")


def _account_video_scope(
    actor: dict[str, Any] | None = None, *, uploader_id: int | None = None
) -> dict[str, int]:
    actor = actor or auth.current_user()
    if _is_admin_actor(actor) or (actor and actor.get("role") == "viewer"):
        return {"uploader_id": int(uploader_id)} if uploader_id is not None else {}
    return {"owner_user_id": int(actor["id"])} if actor and actor.get("id") else {"owner_user_id": -1}


def _requested_uploader_id(
    raw_value: str | None, actor: dict[str, Any] | None = None
) -> tuple[int | None, str | None, int]:
    actor = actor or auth.current_user()
    if not raw_value:
        return None, None, 200
    if not _is_admin_actor(actor):
        return None, "Account filters are available to administrators only.", 403
    try:
        uploader_id = int(raw_value)
    except (TypeError, ValueError):
        return None, "Invalid uploader account.", 400
    uploader = db.get_user(uploader_id) if uploader_id > 0 else None
    if uploader is None:
        return None, "Uploader account not found.", 400
    return uploader_id, None, 200


def _requested_accessible_video_id(
    raw_value: str | None, actor: dict[str, Any] | None = None
) -> tuple[int | None, str | None, int]:
    if not raw_value:
        return None, None, 200
    try:
        video_id = int(raw_value)
    except (TypeError, ValueError):
        return None, "Invalid video filter.", 400
    if video_id < 1 or _accessible_video(video_id, actor) is None:
        return None, "Video not found.", 404
    return video_id, None, 200


def _accessible_video(video_id: int, actor: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Return a video only when the actor may access its uploaded-video work."""
    actor = actor or auth.current_user()
    row = db.get_video(video_id)
    if row is None:
        return None
    if _is_admin_actor(actor) or (actor and actor.get("role") == "viewer"):
        return row
    if actor is None or row.get("uploaded_by") is None:
        return None
    try:
        return row if int(row["uploaded_by"]) == int(actor["id"]) else None
    except (KeyError, TypeError, ValueError):
        return None


def _accessible_video_link(video_id: int | None, actor: dict[str, Any] | None = None) -> bool:
    """Check access through an optional source video; source-less rows stay shared."""
    if video_id is None:
        return True
    return _accessible_video(int(video_id), actor) is not None


def _accessible_video_derived_link(video_id: int | None, actor: dict[str, Any] | None = None) -> bool:
    """Video-derived candidate rows require a real, accessible source video."""
    return video_id is not None and _accessible_video(int(video_id), actor) is not None


def _video_name_map(
    *, owner_user_id: int | None = None, uploader_id: int | None = None
) -> dict[int, dict]:
    rows = db.list_videos(owner_user_id=owner_user_id, uploader_id=uploader_id)
    return {row["id"]: row for row in rows}


def _source_label(video_id: int | None, videos: dict[int, dict]) -> str:
    if video_id is None:
        return "Live Camera"
    video = videos.get(video_id)
    return video["filename"] if video else f"Video #{video_id}"


def _record_evidence_url(record_id: int, kind: str, *, review: bool = False) -> str | None:
    endpoint = "api_review_evidence" if review else "api_violation_evidence"
    return url_for(endpoint, record_id=record_id, kind=kind)


def _raw_scene_path(row: dict[str, Any]) -> Path | None:
    from core.evidence import raw_scene_sidecar_path

    path = _private_file_path(row.get("evidence_path"), [config.EVIDENCE_FOLDER])
    if path is None:
        return None
    raw_path = raw_scene_sidecar_path(path)
    if raw_path is not None:
        return raw_path

    # Motorcycle detail handoffs reference the original source still directly.
    # The detail writer gives it a different name from overlays and crops.
    detail_root = (Path(config.BASE_DIR) / config.EVIDENCE_FOLDER / "detail").resolve()
    if (re.search(r"\[motorcycle_detail_candidate:[0-9]+\]", row.get("reason_log") or "")
            and path.is_relative_to(detail_root)
            and re.fullmatch(r"scene_f[0-9]+\.jpg", path.name)):
        return path
    return None


def _raw_scene_url(record_id: int, row: dict[str, Any], *, review: bool = False) -> str | None:
    if _raw_scene_path(row) is None:
        return None
    endpoint = "api_review_evidence" if review else "api_violation_evidence"
    return url_for(endpoint, record_id=record_id, kind="raw-scene")


def _preferred_scene_url(record_id: int, sequence_dir: str | None, *, review: bool = False) -> str | None:
    if not sequence_dir:
        return None
    directory = _private_file_path(sequence_dir, [config.EVIDENCE_FOLDER])
    if directory is None or not directory.is_dir():
        return None
    image = _private_file_path(str(directory / "preferred_scene.jpg"), [config.EVIDENCE_FOLDER])
    if image is None or not image.is_file():
        return None
    endpoint = "api_review_evidence" if review else "api_violation_evidence"
    return url_for(endpoint, record_id=record_id, kind="preferred-scene")


def _preferred_scene_reason(sequence_dir: str | None) -> str | None:
    if not sequence_dir:
        return None
    directory = _private_file_path(sequence_dir, [config.EVIDENCE_FOLDER])
    if directory is None:
        return None
    metadata = _private_file_path(str(directory / "preferred_scene.json"), [config.EVIDENCE_FOLDER])
    if metadata is None or not metadata.is_file():
        return None
    try:
        payload = json.loads(metadata.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    reason = payload.get("selection_reason") if isinstance(payload, dict) else None
    return reason if isinstance(reason, str) else None


def _private_file_path(stored_path: str | None, roots: list[str | Path]) -> Path | None:
    if not stored_path:
        return None
    raw_path = Path(str(stored_path))
    candidate = raw_path if raw_path.is_absolute() else Path(config.BASE_DIR) / raw_path
    allowed_roots = [
        Path(root).resolve() if Path(root).is_absolute() else (Path(config.BASE_DIR) / root).resolve()
        for root in roots
    ]
    try:
        return resolve_under_roots(candidate, allowed_roots)
    except MediaPathError:
        return None


def _evidence_media_response(stored_path: str | None):
    roots = [config.EVIDENCE_FOLDER, Path(config.BASE_DIR) / "static" / "evidence"]
    file_path = _private_file_path(stored_path, roots)
    if file_path is None:
        return jsonify({"success": False, "error": "Evidence file not found."}), 404
    allowed_roots = [
        Path(root).resolve() if Path(root).is_absolute() else (Path(config.BASE_DIR) / root).resolve()
        for root in roots
    ]
    return safe_media_response(
        file_path,
        roots=allowed_roots,
        request=request,
        download_name=file_path.name,
        as_attachment=False,
    )


def _annotated_clip_path(stored_path: str | None) -> Path | None:
    """Resolve the fixed annotated sidecar beside an authorized raw clip."""
    roots = [config.EVIDENCE_FOLDER, Path(config.BASE_DIR) / "static" / "evidence"]
    clip_path = _private_file_path(stored_path, roots)
    if clip_path is None:
        return None
    for name in ("evidence_clip_annotated_browser.mp4", "evidence_clip_annotated.mp4"):
        candidate = _private_file_path(str(clip_path.parent / name), roots)
        if candidate is not None and candidate.is_file():
            return candidate
    return None


@app.before_request
def _block_public_private_static_files():
    path = request.path.lower()
    if path.startswith(("/static/evidence/", "/static/reports/")):
        return jsonify({"success": False, "error": "File not found."}), 404
    return None


def _violation_to_ui(row: dict, videos: dict[int, dict]) -> dict:
    video = videos.get(row.get("video_id"))
    detected = row.get("detected_at") or ""
    vid = row["id"]
    policy_rows = []
    try:
        policy_rows = db.get_case_policy_records(vid)
    except Exception:
        policy_rows = []
    plate_row = None
    try:
        plate_row = db.get_plate_verification(vid)
    except Exception:
        plate_row = None
    from core.violation_policy import (
        legal_status_for,
        proposed_official_category_for,
        verified_official_category_for,
    )

    proposed = None
    verified = None
    legal_status = None
    contributing = []
    if policy_rows:
        contributing = [p.get("canonical_rule") for p in policy_rows if p.get("canonical_rule")]
        proposed = next((p.get("official_category") for p in policy_rows if p.get("official_category")), None)
        legal_status = next((p.get("legal_status") for p in policy_rows if p.get("legal_status")), None)
        verified_rows = [
            p for p in policy_rows
            if p.get("legal_status") == "verified" and p.get("official_category")
        ]
        verified = verified_rows[0]["official_category"] if verified_rows else None
    else:
        vtype = row.get("violation_type") or ""
        proposed = proposed_official_category_for(vtype)
        verified = verified_official_category_for(vtype)
        status = legal_status_for(vtype)
        legal_status = status.value if status else None
        contributing = [vtype] if vtype else []

    flag_only = legal_status == "flag_only"
    try:
        from core.plate_review import machine_result_for_violation

        plate_machine = machine_result_for_violation(db, vid)
    except Exception:  # noqa: BLE001 - the experiment must never break the case page
        app.logger.exception("plate machine payload unavailable for case %s", vid)
        plate_machine = {
            "experimental": True,
            "state": "unavailable",
            "outcome_is_ambiguous": True,
            "eligible_for_confirmation": False,
            "candidates": [],
            "notes": "Experimental local OCR payload unavailable.",
        }
    return {
        "id": f"VIO-{row['id']:06d}",
        "db_id": row["id"],
        "type": row["violation_type"],
        "type_slug": _vtype_slug(row["violation_type"]),
        "video_id": row.get("video_id"),
        "video_name": _source_label(row.get("video_id"), videos),
        "track_id": row.get("track_id"),
        "timestamp": detected,
        "timestamp_iso": detected.replace(" ", "T"),
        "confidence": (
            row.get("violation_confidence")
            if row.get("violation_confidence") is not None
            else row.get("confidence")
        ),
        "violation_confidence": (
            row.get("violation_confidence")
            if row.get("violation_confidence") is not None
            else row.get("confidence")
        ),
        "detection_confidence": row.get("detection_confidence"),
        "status": row.get("status"),
        "condition": (video or {}).get("condition") or "—",
        "vehicle_class": row.get("vehicle_class") or "—",
        "evidence_url": _record_evidence_url(vid, "scene") if row.get("evidence_path") else None,
        "raw_evidence_url": _raw_scene_url(vid, row),
        "preferred_evidence_url": _preferred_scene_url(vid, row.get("evidence_sequence_dir")),
        "preferred_evidence_reason": _preferred_scene_reason(row.get("evidence_sequence_dir")),
        "vehicle_evidence_url": _record_evidence_url(vid, "vehicle") if row.get("vehicle_evidence_path") else None,
        "evidence_clip_url": _record_evidence_url(vid, "clip") if row.get("evidence_clip_path") else None,
        "annotated_evidence_clip_url": (
            _record_evidence_url(vid, "annotated-clip")
            if _annotated_clip_path(row.get("evidence_clip_path")) else None
        ),
        "plate_text": (plate_row or {}).get("accepted_plate_text") or row.get("plate_text") or None,
        "plate_status": (plate_row or {}).get("plate_status") or row.get("plate_status") or "not_attempted",
        "reason_log": row.get("reason_log") or "",
        "frame_number": row.get("frame_number"),
        "proposed_official_category": proposed,
        "verified_official_category": verified,
        "legal_status": legal_status,
        "flag_only": flag_only,
        "contributing_behaviors": contributing,
        "case_confirmed": bool(db.is_case_confirmed(vid)),
        "notice_printed": bool(db.is_notice_printed(vid)),
        "event_time": db.get_confirmed_event_time(vid),
        "printable_as_official": bool(
            db.is_case_confirmed(vid) and not flag_only and row.get("status") != "dismissed"
        ),
        "review_material_only": bool(flag_only or legal_status in ("unverified", "partially_verified")),
        "plate_machine": plate_machine,
    }


def _review_to_ui(
    row: dict, videos: dict[int, dict], *, include_plate_details: bool = True
) -> dict:
    from core.pickup_review_handoff import PICKUP_HANDOFF_MARKER
    from core.review_decision_service import disposition_label
    from core.violation_policy import (
        legal_status_for,
        proposed_official_category_for,
        verified_official_category_for,
    )

    vtype = row.get("violation_type") or ""
    status = legal_status_for(vtype)
    legal_status = status.value if status else None
    plate_machine = None
    plate_choice = None
    if include_plate_details:
        try:
            from core.plate_review import machine_result_for_review

            plate_machine = machine_result_for_review(row.get("id"))
        except Exception:  # noqa: BLE001 - the experiment must never break the queue
            app.logger.exception("plate machine payload unavailable for review %s", row.get("id"))
            plate_machine = {
                "experimental": True,
                "state": "unavailable",
                "outcome_is_ambiguous": True,
                "eligible_for_confirmation": False,
                "candidates": [],
                "notes": "Experimental local OCR payload unavailable.",
            }
        try:
            event = db.get_review_plate_choice(int(row["id"]))
            detail = json.loads(event.get("detail_json") or "{}") if event else {}
            if detail.get("pending_review_plate_choice"):
                plate_choice = {
                    "accepted_plate_text": detail.get("accepted_plate_text"),
                    "verified_by": event.get("actor_user_id"),
                }
        except Exception:  # noqa: BLE001 - optional plate review must not break the queue
            app.logger.exception("pending plate choice unavailable for review %s", row.get("id"))
    reason_log = row.get("reason_log") or ""
    factors = _detail_json(row.get("contributing_factors_json"), {}) if reason_log.startswith(PICKUP_HANDOFF_MARKER) else {}
    pickup = factors.get("pickup_review") if isinstance(factors, dict) else None
    pickup_details = {}
    if isinstance(pickup, dict):
        video_id = row.get("video_id")
        pickup_details = {
            "pickup_provenance": pickup,
            "source_video_url": url_for("api_video_media", video_id=video_id) if video_id in videos else None,
        }
        reason_log = reason_log.removeprefix(PICKUP_HANDOFF_MARKER).strip()
    rule_score = row.get("violation_confidence")
    if rule_score is None and not pickup_details:
        rule_score = row.get("confidence")
    return {
        "id": row["id"],
        "display_id": f"RQ-{row['id']:05d}",
        "video_id": row.get("video_id"),
        "video_name": _source_label(row.get("video_id"), videos),
        "track_id": row.get("track_id"),
        "violation_type": row.get("violation_type"),
        "type_slug": _vtype_slug(row.get("violation_type") or ""),
        "confidence": rule_score,
        "violation_confidence": rule_score,
        "detection_confidence": row.get("detection_confidence"),
        "frame_number": row.get("frame_number"),
        "vehicle_class": row.get("vehicle_class") or "—",
        "evidence_url": _record_evidence_url(row["id"], "scene", review=True) if row.get("evidence_path") else None,
        "raw_evidence_url": _raw_scene_url(row["id"], row, review=True),
        "preferred_evidence_url": _preferred_scene_url(row["id"], row.get("evidence_sequence_dir"), review=True),
        "preferred_evidence_reason": _preferred_scene_reason(row.get("evidence_sequence_dir")),
        "vehicle_evidence_url": _record_evidence_url(row["id"], "vehicle", review=True) if row.get("vehicle_evidence_path") else None,
        "evidence_clip_url": _record_evidence_url(row["id"], "clip", review=True) if row.get("evidence_clip_path") else None,
        "annotated_evidence_clip_url": (
            _record_evidence_url(row["id"], "annotated-clip", review=True)
            if _annotated_clip_path(row.get("evidence_clip_path")) else None
        ),
        "plate_text": row.get("plate_text") or None,
        "plate_status": row.get("plate_status") or "not_attempted",
        "verified_plate_text": row.get("verified_plate_text"),
        "reason_log": reason_log,
        "queued_at": row.get("queued_at"),
        "status": row.get("status"),
        "proposed_official_category": proposed_official_category_for(vtype),
        "verified_official_category": verified_official_category_for(vtype),
        "legal_status": legal_status,
        "flag_only": legal_status == "flag_only",
        "processing_run_id": row.get("processing_run_id"),
        "episode_start_sec": row.get("episode_start_sec"),
        "episode_end_sec": row.get("episode_end_sec"),
        "timestamp_ocr_available": False,
        "human_decision": row.get("human_decision"),
        "disposition_label": (
            disposition_label(row["human_decision"]) if row.get("human_decision") else None
        ),
        "decision_original_violation_type": row.get("decision_original_violation_type"),
        "selected_canonical_rule": row.get("selected_canonical_rule"),
        "decision_reason": row.get("decision_reason"),
        "decided_at": row.get("decided_at"),
        "plate_machine": plate_machine,
        "review_plate_choice": plate_choice,
        "plate_details_loaded": bool(include_plate_details),
        **pickup_details,
    }


def _report_to_ui(row: dict) -> dict:
    filters = {}
    try:
        filters = json.loads(row.get("filters_json") or "{}")
    except json.JSONDecodeError:
        pass
    filter_parts = []
    if filters.get("source_type") == "live":
        filter_parts.append("Live CCTV")
    elif filters.get("source_type") == "video":
        filter_parts.append("Uploaded videos")
    filter_parts.extend(
        str(value) for key, value in filters.items()
        if value and key != "source_type"
    )
    return {
        "id": row["id"],
        "name": row["title"],
        "type": "PDF" if row["report_format"] == "pdf" else "Excel",
        "date": row.get("generated_at"),
        "filters": " · ".join(filter_parts) if filter_parts else "All violations",
        "generated_by": row.get("generated_by_username") or "—",
        "download_url": f"/api/reports/{row['id']}/download",
    }


def _user_to_ui(row: dict) -> dict:
    return {
        "id": row["id"],
        "username": row["username"],
        "name": row.get("full_name") or row["username"],
        "full_name_raw": row.get("full_name") or "",
        # Raw persisted value is needed for exact account-edit reconciliation;
        # ``name`` is intentionally display-fallback text.
        "full_name_raw": row.get("full_name") or "",
        "role": row["role"],
        "role_label": auth.ROLE_LABELS.get(row["role"], row["role"]),
        "is_active": bool(row.get("is_active", 1)),
        "created_at": row.get("created_at"),
    }


_LEGAL_PERMISSION_LABELS = {
    "confirm_case": "Confirm enforcement case",
    "attest_print": "Attest that a notice was printed",
    "propose_policy": "Propose legal policy",
    "approve_policy": "Approve legal policy",
    "verify_plate": "Verify a license plate",
    "confirm_event_time": "Confirm event time",
}


def _user_access_to_ui(row: dict) -> dict:
    """Admin-only access details, kept separate from general user serialization."""
    role = row.get("role") or "viewer"
    active = bool(row.get("is_active", 1))
    enforcement_role = role in ("admin", "enforcer")
    role_defaults = {
        "confirm_case": enforcement_role,
        "attest_print": enforcement_role,
        "propose_policy": role == "admin",
        "approve_policy": False,
        "verify_plate": enforcement_role,
        "confirm_event_time": enforcement_role,
        "confirm_plate_identity": role == "admin",
    }
    effective = {
        "confirm_case": active and db.can_confirm_case(row["id"]),
        "attest_print": active and db.can_attest_print(row["id"]),
        "propose_policy": active and db.can_propose_policy(row["id"]),
        "approve_policy": active and db.can_approve_policy(row["id"]),
        "verify_plate": active and db.can_verify_plate(row["id"]),
        "confirm_event_time": active and db.can_confirm_event_time(row["id"]),
        "confirm_plate_identity": active and db.can_confirm_plate_identity(row["id"]),
    }
    grants = db.list_active_policy_permission_assignments(row["id"])
    return {
        "id": row["id"],
        "username": row["username"],
        "role": role,
        "role_label": auth.ROLE_LABELS.get(role, role),
        "is_active": active,
        "role_defaults": role_defaults,
        "effective_permissions": effective,
        "explicit_policy_grants": [
            {
                **grant,
                "label": _LEGAL_PERMISSION_LABELS.get(
                    grant["permission"], grant["permission"]
                ),
            }
            for grant in grants
        ],
    }


def _case_actions_for_user(user: dict) -> dict[str, bool]:
    """Return the persisted action capabilities used by the case detail UI."""
    user_id = int(user["id"])
    return {
        "confirm_case": db.can_confirm_case(user_id),
        "dismiss_case": db.can_confirm_case(user_id),
        "attest_print": db.can_attest_print(user_id),
        "confirm_event_time": db.can_confirm_event_time(user_id),
        # Preparation/preview remains an Admin/Enforcer role action.
        "prepare_notice": user.get("role") in ("admin", "enforcer"),
        # Identity confirmation is intentionally stricter than verify_plate grants.
        "confirm_plate_identity": db.can_confirm_plate_identity(user_id),
    }


def _camera_to_ui(row: dict, *, include_connection_url: bool = False) -> dict:
    return {
        "id": row["id"],
        "name": row["name"],
        "location": row.get("location") or "",
        "rtsp_url": row["rtsp_url"] if include_connection_url else "",
        "zones_json": row.get("zones_json") or "{}",
        "is_active": bool(row.get("is_active", 1)),
        "created_at": row.get("created_at"),
        "stream_url": f"/api/cameras/{row['id']}/stream",
        "stream_status": stream_manager.status(row["id"]),
    }


def _redact_camera_status(status: dict) -> dict:
    """Hide RTSP userinfo from camera status text shown to non-admin roles."""
    safe = dict(status)
    pattern = re.compile(r"(?i)(rtsps?://)[^/@\s'\"]+@")

    def redact(value):
        if isinstance(value, str):
            return pattern.sub(r"\1[redacted]@", value)
        return value

    safe["error"] = redact(safe.get("error"))
    diagnostics = safe.get("diagnostics")
    if isinstance(diagnostics, list):
        safe["diagnostics"] = [redact(item) for item in diagnostics]
    return safe


def _camera_status_to_ui(camera_id: int) -> dict:
    """Serialize stream status consistently for every authenticated surface."""
    status = stream_manager.status(camera_id)
    if not _is_admin_actor():
        status = _redact_camera_status(status)
    return status


def _system_status(actor: dict[str, Any] | None = None, *, uploader_id: int | None = None) -> dict:
    weights, is_custom = resolve_weights_path()
    videos = db.list_videos(**_account_video_scope(actor, uploader_id=uploader_id))
    last_processed = next((v["filename"] for v in videos if v.get("processed")), "—")
    return {
        "pipeline": "Configured",
        "model": f"{MODEL_FAMILY} ({'custom' if is_custom else 'COCO pretrained'})",
        "tracker": "ByteTrack",
        "db": db.active_backend().upper(),
        "last_processed": last_processed,
    }


# ---------------------------------------------------------------------------
# Context + error handlers
# ---------------------------------------------------------------------------

def _detail_badge_count() -> int:
    """Pending detail-review backlog for the nav badge (never breaks the shell)."""
    try:
        actor = auth.current_user()
        return int(db.count_motorcycle_detail_pending(**_account_video_scope(actor)))
    except Exception:
        logger.exception("Failed to count pending motorcycle detail candidates")
        return 0


def _pickup_detail_badge_count() -> int:
    """Pending pickup evidence leads scoped to the signed-in account."""
    try:
        actor = auth.current_user()
        return int(db.count_pickup_detail_pending(**_account_video_scope(actor)))
    except Exception:
        logger.exception("Failed to count pending pickup detail candidates")
        return 0


@app.context_processor
def inject_globals():
    user = auth.current_user()
    role = user["role"] if user else None
    scope = _account_video_scope(user) if user else {}
    review_queue_count = (
        db.count_review_pending(**scope) if role in ("admin", "enforcer") else 0
    )
    nav_items = [
        {"endpoint": "dashboard", "label": "Dashboard", "icon": "bi-speedometer2"},
        {"endpoint": "live_monitor", "label": "Live Monitor", "icon": "bi-camera-video", "badge": "live"},
        {"endpoint": "violations", "label": "Violations", "icon": "bi-exclamation-triangle"},
        {"endpoint": "analytics", "label": "Analytics", "icon": "bi-bar-chart-line"},
    ]
    if role in ("admin", "enforcer"):
        # Pending rows in the ordinary review_queue only (never detail candidates).
        nav_items.insert(3, {
            "endpoint": "review_queue",
            "label": "Review Queue",
            "icon": "bi-inbox",
            "badge_count": review_queue_count,
            "badge_label": "pending review item" if review_queue_count == 1 else "pending review items",
        })
        nav_items.append({"endpoint": "reports", "label": "Reports", "icon": "bi-file-earmark-text"})
        nav_items.append({
            "endpoint": "motorcycle_detail_review",
            "label": "Motorcycle Detail",
            "icon": "bi-bicycle",
            "badge_count": _detail_badge_count(),
        })
        pickup_detail_count = _pickup_detail_badge_count()
        nav_items.append({
            "endpoint": "pickup_detail_review",
            "label": "Pickup Review",
            "icon": "bi-truck-front",
            "badge_count": pickup_detail_count,
            "badge_label": "pending pickup review lead" if pickup_detail_count == 1 else "pending pickup review leads",
        })
    if role == "admin":
        nav_items.append({"endpoint": "settings", "label": "Settings", "icon": "bi-gear"})
    if user:
        nav_items.append({"endpoint": "about_developers", "label": "About & Developers", "icon": "bi-people"})
    return {
        "app_name": "TAVIDM",
        "app_full_name": "Traffic and Vehicle Intelligence Detection and Monitoring",
        "current_year": datetime.now().year,
        "nav_items": nav_items,
        "current_user": user,
        "review_queue_count": review_queue_count,
        "max_upload_mb": config.MAX_UPLOAD_MB,
    }


@app.errorhandler(413)
def request_entity_too_large(_error):
    limit_mb = getattr(g, "upload_limit_mb", config.MAX_UPLOAD_MB)
    return jsonify({
        "success": False,
        "error": f"File exceeds maximum upload size of {limit_mb} MiB.",
        "max_upload_mb": limit_mb,
    }), 413


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        user = auth.authenticate(username, password)
        if user is None:
            flash("Invalid username or password.", "danger")
            return render_template("login.html"), 401
        auth.login_user(user)
        next_url = request.args.get("next") or url_for("dashboard")
        target = urlparse(urljoin(request.host_url, next_url))
        if (
            not next_url.startswith("/")
            or next_url.startswith("//")
            or "\\" in next_url
            or target.scheme not in {"http", "https"}
            or target.netloc != request.host
        ):
            next_url = url_for("dashboard")
        return redirect(next_url)
    if auth.current_user():
        return redirect(url_for("dashboard"))
    return render_template("login.html")


@app.route("/logout")
def logout():
    auth.logout_user()
    return redirect(url_for("login"))


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

@app.route("/")
@auth.login_required
def dashboard():
    actor = auth.current_user()
    selected_uploader_id, error, status = _requested_uploader_id(request.args.get("uploader_id"), actor)
    if error:
        return error, status
    scope = _account_video_scope(actor, uploader_id=selected_uploader_id)
    stats = analytics_core.dashboard_stats(**scope)
    summary = analytics_core.violation_summary(**scope)
    hourly_labels, hourly_values = analytics_core.hourly_chart_today(**scope)
    videos = _video_name_map(**scope)
    recent_rows, _total = db.list_violations(page=1, per_page=8, sort="newest", **scope)
    chart_data = {
        "hourly_labels": hourly_labels,
        "hourly_values": hourly_values,
        "distribution_labels": [s["type"] for s in summary],
        "distribution_values": [s["count"] for s in summary],
    }
    return render_template(
        "dashboard.html",
        stats=stats,
        recent_violations=[_violation_to_ui(r, videos) for r in recent_rows],
        violation_summary=summary,
        chart_data=chart_data,
        system_status=_system_status(actor, uploader_id=selected_uploader_id),
        uploader_accounts=db.list_users() if _is_admin_actor(actor) else [],
        selected_uploader_id=selected_uploader_id,
    )


@app.route("/live-monitor")
@auth.login_required
def live_monitor():
    from core.video_processor import load_rule_parameters

    actor = auth.current_user()
    selected_uploader_id, filter_error, filter_status = _requested_uploader_id(
        request.args.get("uploader_id"), actor
    )
    if filter_error:
        return filter_error, filter_status
    scope = _account_video_scope(actor, uploader_id=selected_uploader_id)
    videos = [_db_video_to_ui(row) for row in db.list_videos(**scope)]
    cameras = [
        {**_camera_to_ui(row, include_connection_url=_is_admin_actor()),
         "stream_status": _camera_status_to_ui(row["id"])}
        for row in db.list_cameras()
    ]
    return render_template(
        "live_monitor.html",
        videos=videos,
        cameras=cameras,
        conditions=CONDITIONS,
        recording_today=datetime.now(_application_timezone()).date().isoformat(),
        recording_timezone=config.APP_TIMEZONE,
        zone_types=zones_for_api(),
        zone_templates=[_template_to_ui(t) for t in db.list_zone_templates()],
        violation_catalog=violation_catalog_for_ui(),
        enabled_violations=list(load_enabled_violations()),
        max_upload_mb=effective_upload_limit_mb(),
        user_role=(actor or {}).get("role", "viewer"),
        current_user_id=(actor or {}).get("id"),
        uploader_accounts=db.list_users() if _is_admin_actor(actor) else [],
        selected_uploader_id=selected_uploader_id,
        vehicle_crossing_classes=list(FROZEN_VEHICLE_DETECTOR_CLASSES),
        rule_parameters=load_rule_parameters(),
    )


@app.route("/annotation-help")
@auth.login_required
def annotation_help():
    return render_template("annotation_help.html")


@app.route("/annotation-help/documents/<path:relative_path>")
@auth.login_required
def annotation_help_document(relative_path: str):
    allowed_documents = {
        "testing/2026-10-13/annotation-visual-guide/index.html",
        "testing/2026-10-13/annotation-visual-guide/overlap-use-cases.html",
        "testing/2026-10-10/ANNOTATION-GUIDE.md",
    }
    if relative_path not in allowed_documents:
        return "Guide document not found.", 404
    docs_dir = Path(config.BASE_DIR) / "docs"
    mimetype = "text/markdown" if relative_path.endswith(".md") else "text/html"
    return send_from_directory(docs_dir, relative_path, mimetype=mimetype)


@app.route("/violations")
@auth.login_required
def violations():
    actor = auth.current_user()
    selected_uploader_id, error, status = _requested_uploader_id(request.args.get("uploader_id"), actor)
    if error:
        return error, status
    scope = _account_video_scope(actor, uploader_id=selected_uploader_id)
    _rows, total = db.list_violations(page=1, per_page=1, sort="newest", **scope)
    return render_template(
        "violations.html",
        violations=[],
        violation_total=total,
        violation_types=list(CANONICAL_VIOLATIONS),
        videos=[_db_video_to_ui(row) for row in db.list_videos(**scope)],
        uploader_accounts=db.list_users() if _is_admin_actor(actor) else [],
        selected_uploader_id=selected_uploader_id,
        statuses=STATUSES,
    )


@app.route("/api/violations", methods=["GET"])
@auth.login_required
def api_list_violations():
    actor = auth.current_user()
    selected_uploader_id, error, status = _requested_uploader_id(request.args.get("uploader_id"), actor)
    if error:
        return jsonify({"success": False, "error": error}), status
    scope = _account_video_scope(actor, uploader_id=selected_uploader_id)
    page = max(1, _int_query_arg("page", 1))
    per_page = min(100, max(1, _int_query_arg("per_page", 8)))
    sort = request.args.get("sort", "newest")
    if sort not in {"newest", "oldest", "confidence_desc", "confidence_asc", "type"}:
        sort = "newest"
    filters = {
        key: request.args.get(key)
        for key in ("search", "plate", "violation_type", "video_name", "date_from", "date_to", "status")
        if request.args.get(key)
    }
    video_id = request.args.get("video_id", "")
    if video_id.isdigit():
        filters["video_id"] = int(video_id)
    rows, total = db.list_violations(filters=filters, page=page, per_page=per_page, sort=sort, **scope)
    last_page = max(1, (total + per_page - 1) // per_page)
    if page > last_page:
        page = last_page
        rows, total = db.list_violations(filters=filters, page=page, per_page=per_page, sort=sort, **scope)
    videos = _video_name_map(**scope)
    return jsonify({
        "success": True,
        "items": [_violation_to_ui(row, videos) for row in rows],
        "case_actions": _case_actions_for_user(actor),
        "total": total,
        "page": page,
        "per_page": per_page,
    })


@app.route("/api/violations/vehicle-groups", methods=["GET"])
@auth.login_required
def api_list_vehicle_groups():
    """Opt-in vehicle view. Filter matching events first, then group and paginate."""
    page = max(1, _int_query_arg("page", 1))
    per_page = min(100, max(1, _int_query_arg("per_page", 8)))
    sort = request.args.get("sort", "newest")
    if sort not in {"newest", "oldest", "confidence_desc", "confidence_asc", "type"}:
        sort = "newest"
    filters = {
        key: request.args.get(key)
        for key in ("search", "plate", "violation_type", "video_name", "date_from", "date_to", "status")
        if request.args.get(key)
    }
    by_plate = request.args.get("group_by") == "plate"
    if by_plate:
        filters["verified_plates_only"] = True
    video_id = request.args.get("video_id", "")
    if video_id.isdigit():
        filters["video_id"] = int(video_id)

    # A complete bounded result is necessary to keep groups stable across pages.
    # Refuse oversized result sets instead of silently splitting a group.
    group_event_limit = 100
    actor = auth.current_user()
    selected_uploader_id, error, status = _requested_uploader_id(request.args.get("uploader_id"), actor)
    if error:
        return jsonify({"success": False, "error": error}), status
    scope = _account_video_scope(actor, uploader_id=selected_uploader_id)
    rows, event_total = db.list_violations(
        filters=filters, page=1, per_page=group_event_limit + 1, sort=sort, **scope
    )
    if event_total > group_event_limit:
        return jsonify({
            "success": False,
            "error": "Grouping is limited to 100 matching events. Narrow the filters or switch to Individual events.",
            "event_total": event_total,
        }), 413

    if by_plate:
        from core.vehicle_grouping import group_plate_events

        groups = group_plate_events(rows)
    else:
        from core.vehicle_grouping import group_vehicle_events

        provenance = db.list_vehicle_grouping_provenance(
            [int(row["id"]) for row in rows if type(row.get("id")) is int]
        )
        groups = group_vehicle_events(
            rows,
            evidence_root=Path(config.EVIDENCE_FOLDER),
            provenance_by_case=provenance,
        )
    group_total = len(groups)
    group_counts = {}
    if not by_plate:
        group_counts = {
            "verified_vehicle_total": sum(bool(group["vehicle_identity_verified"]) for group in groups),
            "unassociated_event_total": sum(
                int(group["event_count"]) for group in groups if not group["vehicle_identity_verified"]
            ),
        }
    last_page = max(1, (group_total + per_page - 1) // per_page)
    page = min(page, last_page)
    start = (page - 1) * per_page
    videos = _video_name_map(**scope)
    return jsonify({
        "success": True,
        "groups": [
            {
                **{key: value for key, value in group.items() if key != "events"},
                "events": [_violation_to_ui(event, videos) for event in group["events"]],
            }
            for group in groups[start:start + per_page]
        ],
        "case_actions": _case_actions_for_user(actor),
        "total": group_total,
        "group_total": group_total,
        **group_counts,
        "event_total": event_total,
        "page": page,
        "per_page": per_page,
    })


@app.route("/api/violations/<int:record_id>/evidence/<kind>")
@auth.login_required
def api_violation_evidence(record_id: int, kind: str):
    row = db.get_violation(record_id)
    if row is None or not _accessible_video_link(row.get("video_id")):
        return jsonify({"success": False, "error": "Evidence not found."}), 404
    if kind == "preferred-scene":
        directory = _private_file_path(row.get("evidence_sequence_dir"), [config.EVIDENCE_FOLDER])
        path = _private_file_path(str(directory / "preferred_scene.jpg"), [config.EVIDENCE_FOLDER]) if directory else None
        if path is None or not path.is_file():
            return jsonify({"success": False, "error": "Preferred event frame is unavailable."}), 404
        return _evidence_media_response(str(path))
    if kind == "raw-scene":
        raw_path = _raw_scene_path(row)
        if raw_path is None:
            return jsonify({"success": False, "error": "Raw scene evidence is unavailable."}), 404
        return _evidence_media_response(str(raw_path))
    if kind == "annotated-clip":
        path = _annotated_clip_path((row or {}).get("evidence_clip_path"))
        if path is None:
            return jsonify({"success": False, "error": "Annotated evidence clip not found."}), 404
        return _evidence_media_response(str(path))
    path_key = {"scene": "evidence_path", "vehicle": "vehicle_evidence_path", "clip": "evidence_clip_path"}.get(kind)
    if path_key is None or row is None:
        return jsonify({"success": False, "error": "Evidence not found."}), 404
    return _evidence_media_response(row.get(path_key))


@app.route("/api/review-queue/<int:record_id>/evidence/<kind>")
@auth.role_required("enforcer")
def api_review_evidence(record_id: int, kind: str):
    row = db.get_review_item(record_id)
    if row is None or not _accessible_video_link(row.get("video_id")):
        return jsonify({"success": False, "error": "Evidence not found."}), 404
    if kind == "preferred-scene":
        directory = _private_file_path(row.get("evidence_sequence_dir"), [config.EVIDENCE_FOLDER])
        path = _private_file_path(str(directory / "preferred_scene.jpg"), [config.EVIDENCE_FOLDER]) if directory else None
        if path is None or not path.is_file():
            return jsonify({"success": False, "error": "Preferred event frame is unavailable."}), 404
        return _evidence_media_response(str(path))
    if kind == "raw-scene":
        raw_path = _raw_scene_path(row)
        if raw_path is None:
            return jsonify({"success": False, "error": "Raw scene evidence is unavailable."}), 404
        return _evidence_media_response(str(raw_path))
    if kind == "annotated-clip":
        path = _annotated_clip_path((row or {}).get("evidence_clip_path"))
        if path is None:
            return jsonify({"success": False, "error": "Annotated evidence clip not found."}), 404
        return _evidence_media_response(str(path))
    path_key = {"scene": "evidence_path", "vehicle": "vehicle_evidence_path", "clip": "evidence_clip_path"}.get(kind)
    if path_key is None or row is None:
        return jsonify({"success": False, "error": "Evidence not found."}), 404
    return _evidence_media_response(row.get(path_key))


def _plate_crop_response(attempt_id: str, name: str):
    """Serve one private machine crop by manifest-owned reference only.

    There is no path input: the caller passes the attempt id and the crop name
    recorded by the server, and the store re-checks containment. Missing or
    deleted evidence is an explicit 404, never a 500 and never a fallback to
    another file.
    """
    from core import plate_manifest as plate_store

    path = plate_store.crop_path(attempt_id, name)
    if path is None:
        return jsonify({"success": False, "error": "Plate evidence not found."}), 404
    root = plate_store.plate_root().resolve()
    return safe_media_response(
        path,
        roots=[root],
        request=request,
        download_name=path.name,
        as_attachment=False,
    )


@app.route("/api/review-queue/<int:record_id>/plate-crop/<attempt_id>/<name>")
@auth.role_required("enforcer")
def api_review_plate_crop(record_id: int, attempt_id: str, name: str):
    row = db.get_review_item(record_id)
    if row is None or not _accessible_video_link(row.get("video_id")):
        return jsonify({"success": False, "error": "Evidence not found."}), 404
    linked = {m.attempt_id for m in _linked_plate_attempts_for_review(record_id)}
    if attempt_id not in linked:
        # Cross-record reference: refuse without revealing whether the attempt
        # exists for some other record.
        return jsonify({"success": False, "error": "Plate evidence not found."}), 404
    return _plate_crop_response(attempt_id, name)


@app.route("/api/cases/<int:violation_id>/plate-crop/<attempt_id>/<name>")
@auth.role_required("enforcer")
def api_case_plate_crop(violation_id: int, attempt_id: str, name: str):
    row = db.get_violation(violation_id)
    if row is None or not _accessible_video_link(row.get("video_id")):
        return jsonify({"success": False, "error": "Evidence not found."}), 404
    linked = {m.attempt_id for m in _linked_plate_attempts_for_violation(violation_id)}
    if attempt_id not in linked:
        return jsonify({"success": False, "error": "Plate evidence not found."}), 404
    return _plate_crop_response(attempt_id, name)


def _linked_plate_attempts_for_review(review_id: int | None):
    from core.plate_manifest import attempts_for_review

    if review_id is None:
        return []
    return attempts_for_review(int(review_id))


def _linked_plate_attempts_for_violation(violation_id: int):
    from core.plate_manifest import attempts_for_review_ids
    from core.plate_review import review_ids_for_violation

    return attempts_for_review_ids(review_ids_for_violation(db, int(violation_id)))


@app.route("/api/plate-ocr/status", methods=["GET"])
@auth.login_required
def api_plate_ocr_status():
    """Experimental plate OCR feature status. Safe to call when disabled."""
    try:
        from core.plate_runtime import status_report

        report = status_report()
    except Exception:  # noqa: BLE001 - never fail the status call
        app.logger.exception("plate OCR status unavailable")
        report = {
            "experimental": True,
            "enabled": False,
            "state": "unavailable",
            "reason": "status_unavailable",
        }
    report["can_confirm_plate"] = bool(
        auth.current_user() and auth.current_user().get("role") == "admin"
    )
    return jsonify({"success": True, "plate_ocr": report})


@app.route("/analytics")
@auth.login_required
def analytics():
    actor = auth.current_user()
    selected_uploader_id, error, status = _requested_uploader_id(request.args.get("uploader_id"), actor)
    if error:
        return error, status
    scope = _account_video_scope(actor, uploader_id=selected_uploader_id)
    return render_template(
        "analytics.html",
        analytics=analytics_core.analytics_data(**scope),
        violation_summary=analytics_core.violation_summary(**scope),
        uploader_accounts=db.list_users() if _is_admin_actor(actor) else [],
        selected_uploader_id=selected_uploader_id,
    )


@app.route("/reports")
@auth.role_required("enforcer")
def reports():
    actor = auth.current_user()
    return render_template(
        "reports.html",
        report_history=[_report_to_ui(r) for r in db.list_reports()],
        violation_types=list(CANONICAL_VIOLATIONS),
        videos=[_db_video_to_ui(row) for row in db.list_videos(**_account_video_scope(actor))],
        statuses=STATUSES,
        uploader_accounts=db.list_users() if _is_admin_actor(actor) else [],
    )


@app.route("/about-developers")
@auth.login_required
def about_developers():
    return render_template("about_developers.html")


@app.route("/settings")
@auth.role_required("admin")
def settings():
    from core.video_processor import load_rule_parameters

    return render_template(
        "settings.html",
        users=[_user_to_ui(u) for u in db.list_users()],
        settings=load_rule_parameters(),
        processing_limits=db.get_processing_limits(),
        upload_limit_mb=effective_upload_limit_mb(),
        upload_ceiling_mb=config.MAX_UPLOAD_MB,
        violation_catalog=violation_catalog_for_ui(),
        violation_groups=violation_groups_for_ui(),
        enabled_violations=list(load_enabled_violations()),
        cameras=[_camera_to_ui(c, include_connection_url=True) for c in db.list_cameras()],
        roles=auth.ROLE_LABELS,
        zone_types=zones_for_api(),
        zone_templates=[_template_to_ui(t) for t in db.list_zone_templates()],
    )


@app.route("/review-queue")
@auth.role_required("enforcer")
def review_queue():
    actor = auth.current_user()
    selected_uploader_id, error, status = _requested_uploader_id(request.args.get("uploader_id"), actor)
    if error:
        return error, status
    selected_video_id, error, status = _requested_accessible_video_id(request.args.get("video_id"), actor)
    if error:
        return error, status
    scope = _account_video_scope(actor, uploader_id=selected_uploader_id)
    videos = _video_name_map(**scope)
    page = max(1, _int_query_arg("page", 1))
    per_page = min(100, max(1, _int_query_arg("per_page", 20)))
    plate = request.args.get("plate", "").strip()
    rows, total = db.list_review_queue(
        status="pending", page=page, per_page=per_page,
        video_id=selected_video_id, plate=plate, include_verified_plate=True, **scope
    )
    last_page = max(1, (total + per_page - 1) // per_page)
    if page > last_page:
        page = last_page
        rows, total = db.list_review_queue(
            status="pending", page=page, per_page=per_page,
            video_id=selected_video_id, plate=plate, include_verified_plate=True, **scope
        )
    return render_template(
        "review_queue.html",
        review_items=[_review_to_ui(r, videos, include_plate_details=False) for r in rows],
        review_total=total,
        review_page=page,
        review_per_page=per_page,
        plate_filter=plate,
        canonical_violations=list(CANONICAL_VIOLATIONS),
        uploader_accounts=db.list_users() if _is_admin_actor(actor) else [],
        selected_uploader_id=selected_uploader_id,
        videos=[_db_video_to_ui(row) for row in db.list_videos(**scope)],
        selected_video_id=selected_video_id,
        recent_decisions=[
            _decision_to_ui(item) for item in db.list_recent_review_decisions(8, **scope)
        ],
    )


# ---------------------------------------------------------------------------
# Video + annotation APIs
# ---------------------------------------------------------------------------

@app.route("/api/videos", methods=["GET"])
@auth.login_required
def api_list_videos():
    actor = auth.current_user()
    selected_uploader_id, error, status = _requested_uploader_id(
        request.args.get("uploader_id"), actor
    )
    if error:
        return jsonify({"success": False, "error": error}), status
    scope = _account_video_scope(actor, uploader_id=selected_uploader_id)
    return jsonify({"success": True, "videos": [_db_video_to_ui(row) for row in db.list_videos(**scope)]})


@app.route("/api/zone-types", methods=["GET"])
@auth.login_required
def api_zone_types():
    return jsonify({"success": True, "zone_types": zones_for_api()})


@app.route("/api/zone-templates", methods=["GET"])
@auth.login_required
def api_list_zone_templates():
    templates = [_template_to_ui(row) for row in db.list_zone_templates()]
    return jsonify({"success": True, "templates": templates})


@app.route("/api/zone-templates", methods=["POST"])
@auth.role_required("enforcer")
def api_create_zone_template():
    payload = request.get_json(silent=True) or {}
    name = (payload.get("template_name") or "").strip()
    if not name:
        return jsonify({"success": False, "error": "Template name is required."}), 400
    try:
        zones_json = dumps_zones(payload.get("zones_json") or payload.get("zones") or {})
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400

    template_id = db.create_zone_template(
        template_name=name,
        zones_json=zones_json,
        description=(payload.get("description") or "").strip() or None,
    )
    row = db.get_zone_template(template_id)
    return jsonify({"success": True, "template": _template_to_ui(row)})


@app.route("/api/zone-templates/<int:template_id>", methods=["GET"])
@auth.login_required
def api_get_zone_template(template_id: int):
    row = db.get_zone_template(template_id)
    if row is None:
        return jsonify({"success": False, "error": "Template not found."}), 404
    return jsonify({"success": True, "template": _template_to_ui(row)})


@app.route("/api/zone-templates/<int:template_id>", methods=["PUT"])
@auth.role_required("enforcer")
def api_update_zone_template(template_id: int):
    row = db.get_zone_template(template_id)
    if row is None:
        return jsonify({"success": False, "error": "Template not found."}), 404

    payload = request.get_json(silent=True) or {}
    zones_json = None
    if "zones_json" in payload or "zones" in payload:
        try:
            zones_json = dumps_zones(payload.get("zones_json") or payload.get("zones") or {})
        except ValueError as exc:
            return jsonify({"success": False, "error": str(exc)}), 400

    name = payload.get("template_name")
    if name is not None:
        name = name.strip()
        if not name:
            return jsonify({"success": False, "error": "Template name cannot be empty."}), 400

    db.update_zone_template(
        template_id,
        template_name=name,
        description=payload.get("description"),
        zones_json=zones_json,
    )
    updated = db.get_zone_template(template_id)
    return jsonify({"success": True, "template": _template_to_ui(updated)})


@app.route("/api/zone-templates/<int:template_id>", methods=["DELETE"])
@auth.role_required("enforcer")
def api_delete_zone_template(template_id: int):
    row = db.get_zone_template(template_id)
    if row is None:
        return jsonify({"success": False, "error": "Template not found."}), 404
    db.delete_zone_template(template_id)
    return jsonify({"success": True})


@app.route("/api/zone-templates/<int:template_id>/duplicate", methods=["POST"])
@auth.role_required("enforcer")
def api_duplicate_zone_template(template_id: int):
    payload = request.get_json(silent=True) or {}
    new_name = (payload.get("template_name") or "").strip()
    if not new_name:
        source = db.get_zone_template(template_id)
        if source is None:
            return jsonify({"success": False, "error": "Template not found."}), 404
        new_name = f"{source['template_name']} (Copy)"
    try:
        new_id = db.duplicate_zone_template(template_id, new_name)
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    row = db.get_zone_template(new_id)
    return jsonify({"success": True, "template": _template_to_ui(row)})


@app.route("/api/videos/<int:video_id>/frame-status")
@auth.login_required
def api_video_frame_status(video_id: int):
    row = _accessible_video(video_id)
    if row is None:
        return jsonify({"success": False, "error": "Video not found."}), 404
    if frame_path_for_video(video_id).is_file():
        state, error = "ready", None
    else:
        with _uploaded_frame_jobs_lock:
            job = dict(_uploaded_frame_jobs.get(video_id) or {})
        state, error = job.get("state", "pending"), job.get("error")
    return jsonify({
        "success": True,
        "state": state,
        "error": error,
        "video": _db_video_to_ui(row),
        "frame_url": f"/api/videos/{video_id}/frame",
    })


@app.route("/api/videos/<int:video_id>/frame")
@auth.login_required
def api_video_frame(video_id: int):
    row = _accessible_video(video_id)
    if row is None:
        return jsonify({"success": False, "error": "Video not found."}), 404

    frame_path = frame_path_for_video(video_id)
    if not frame_path.is_file():
        annotation = db.get_annotation_by_video(video_id)
        ref = annotation.get("reference_frame_path") if annotation else None
        if ref and Path(ref).is_file():
            frame_path = Path(ref)
        else:
            try:
                extract_first_frame(row["filepath"], video_id)
            except FrameExtractError as exc:
                return jsonify({"success": False, "error": str(exc)}), 500

    return send_from_directory(
        frame_path.parent,
        frame_path.name,
        mimetype="image/jpeg",
    )


@app.route("/api/videos/<int:video_id>/annotation", methods=["GET"])
@auth.login_required
def api_get_annotation(video_id: int):
    row = _accessible_video(video_id)
    if row is None:
        return jsonify({"success": False, "error": "Video not found."}), 404
    annotation = db.get_annotation_by_video(video_id)
    if annotation is None:
        return jsonify({"success": True, "annotation": None})
    return jsonify({"success": True, "annotation": annotation})


@app.route("/api/videos/<int:video_id>/annotation", methods=["POST", "PUT"])
@auth.role_required("enforcer")
def api_save_annotation(video_id: int):
    row = _accessible_video(video_id)
    if row is None:
        return jsonify({"success": False, "error": "Video not found."}), 404

    payload = request.get_json(silent=True) or {}
    save_mode = payload.get("save_mode", "video_only")
    source_template_id = payload.get("source_template_id")

    try:
        raw_zones = payload.get("zones_json") or payload.get("zones") or {}
        zones_json = serialize_scene_raw(raw_zones)
        zones = parse_zones_json(zones_json)
    except (ValueError, json.JSONDecodeError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 400

    if not zones_complete(zones):
        return jsonify({
            "success": False,
            "error": "Draw at least one zone; each drawn zone needs at least 3 points.",
        }), 400

    previous_annotation = db.get_annotation_by_video(video_id)
    annotation_changed = bool(
        previous_annotation
        and previous_annotation.get("zones_json") != zones_json
    )
    if annotation_changed and _is_processing_or_queued(video_id):
        return jsonify({
            "success": False,
            "error": "Cannot change annotation while the video is queued or processing.",
        }), 409

    frame_path = frame_path_for_video(video_id)
    ref_path = str(frame_path) if frame_path.is_file() else None
    annotation_id = db.upsert_annotation(video_id, zones_json, ref_path)

    template_id = row.get("template_id")
    template_row = None

    if save_mode == "new_template":
        name = (payload.get("template_name") or "").strip()
        if not name:
            return jsonify({"success": False, "error": "Template name is required."}), 400
        template_id = db.create_zone_template(
            template_name=name,
            zones_json=zones_json,
            description=(payload.get("template_description") or "").strip() or None,
        )
        db.update_video(video_id, template_id=template_id)
        template_row = db.get_zone_template(template_id)
    elif save_mode == "update_template":
        update_id = payload.get("template_id") or source_template_id or template_id
        if not update_id:
            return jsonify({"success": False, "error": "No template selected to update."}), 400
        db.update_zone_template(int(update_id), zones_json=zones_json)
        db.record_template_usage(int(update_id))
        db.update_video(video_id, template_id=int(update_id))
        template_row = db.get_zone_template(int(update_id))
    else:
        if source_template_id:
            db.record_template_usage(int(source_template_id))
            db.update_video(video_id, template_id=int(source_template_id))
        else:
            db.update_video(video_id, clear_template=True)

    user = auth.current_user()
    if annotation_changed:
        try:
            invalidate_processing_results_for_annotation_change(
                video_id,
                is_busy=_is_processing_or_queued,
                actor_user_id=user["id"] if user else None,
            )
        except VideoLifecycleError as exc:
            return jsonify({"success": False, "error": str(exc)}), exc.status_code

    annotation = db.get_annotation(annotation_id)
    video = _db_video_to_ui(db.get_video(video_id))
    db.insert_video_history_event(
        video_id,
        "annotation_saved",
        actor_user_id=user["id"] if user else None,
        detail={
            "save_mode": save_mode,
            "template_id": video.get("template_id"),
            "annotation_id": annotation_id,
        },
    )
    response = {
        "success": True,
        "message": (
            "Annotation saved. Previous machine results were retired; process the video again."
            if annotation_changed
            else "Annotation saved successfully."
        ),
        "results_invalidated": annotation_changed,
        "annotation": annotation,
        "video": video,
    }
    if template_row:
        response["template"] = _template_to_ui(template_row)
    return jsonify(response)


@app.get("/api/upload-video/limit")
@auth.role_required("enforcer")
def api_upload_video_limit():
    response = jsonify({"max_upload_mb": effective_upload_limit_mb()})
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/api/upload-video", methods=["POST"])
@auth.role_required("enforcer")
def api_upload_video():
    g.upload_limit_mb = effective_upload_limit_mb()
    limit_bytes = g.upload_limit_mb * MIB
    request_limit = limit_bytes + UPLOAD_FORM_HEADROOM
    # Flask 3.1 also enforces this per-request bound for streams without Content-Length.
    if app.request_class.max_content_length.fset is not None:
        request.max_content_length = min(request_limit, app.config["MAX_CONTENT_LENGTH"])
    if request.content_length is not None and request.content_length > request_limit:
        return request_entity_too_large(None)
    file = request.files.get("video")
    condition = request.form.get("condition", "peak")
    if condition not in CONDITIONS:
        condition = "peak"

    try:
        recorded_at = normalize_recorded_at(request.form.get("recorded_at"))
    except RecordingTimeError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400

    if recorded_at:
        recording_time = datetime.strptime(recorded_at, "%Y-%m-%d %H:%M:%S")
        now_local = datetime.now(_application_timezone()).replace(tzinfo=None)
        if recording_time > now_local:
            return jsonify({
                "success": False,
                "error": "Recording date and time cannot be in the future.",
            }), 400

    filepath = None
    video_registered = False
    try:
        file_size = validate_upload(file, limit_bytes)
        filename, filepath = save_video_file(file, size_bytes=file_size)

        user = auth.current_user()
        video_id = db.insert_video(
            filename=filename,
            filepath=filepath,
            recorded_at=recorded_at,
            condition=condition,
            status="uploaded",
            file_size_bytes=file_size or None,
            uploaded_by=user["id"] if user else None,
        )
        video_registered = True
        try:
            db.insert_video_history_event(
                video_id,
                "uploaded",
                actor_user_id=user["id"] if user else None,
                detail={
                    "filename": filename,
                    "file_size_bytes": file_size,
                    "condition": condition,
                    "recorded_at": recorded_at,
                },
            )
        except Exception:
            logger.exception("Failed to record upload history for video %s", video_id)

        with _uploaded_frame_jobs_lock:
            _uploaded_frame_jobs[video_id] = {"state": "processing", "error": None}
        try:
            frame_args = (video_id, filepath, int(user["id"]) if user else None)
            if app.testing:
                _extract_uploaded_video_frame(*frame_args)
            else:
                _uploaded_frame_executor.submit(_extract_uploaded_video_frame, *frame_args)
        except RuntimeError:
            logger.exception("Could not start reference frame extraction for video %s", video_id)
            with _uploaded_frame_jobs_lock:
                _uploaded_frame_jobs[video_id] = {
                    "state": "failed", "error": "Could not start reference frame extraction."
                }

        with _uploaded_frame_jobs_lock:
            frame_job = dict(_uploaded_frame_jobs.get(video_id) or {})
        frame_ready = frame_job.get("state") == "ready" and frame_path_for_video(video_id).is_file()
        frame_pending = frame_job.get("state") == "processing"

        row = db.get_video(video_id)
        video = _db_video_to_ui(row)
        templates = [_template_to_ui(t) for t in db.list_zone_templates()]

        return jsonify({
            "success": True,
            "message": "Video uploaded. Configure zone annotations to continue.",
            "video": video,
            "size": format_file_size(file_size),
            "frame_url": f"/api/videos/{video_id}/frame",
            "frame_ready": frame_ready,
            "frame_pending": frame_pending,
            "frame_error": frame_job.get("error"),
            "templates": templates,
            "zone_types": zones_for_api(),
            "requires_annotation": True,
            "recording_time_known": recorded_at is not None,
        })
    except UploadSizeError:
        return request_entity_too_large(None)
    except UploadError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception as exc:
        if filepath and not video_registered:
            try:
                if not db.video_filepath_is_registered(filepath):
                    os.remove(filepath)
            except OSError:
                logger.exception("Could not remove unregistered upload %s", filepath)
            except Exception:
                logger.exception("Could not verify whether failed upload was registered")
        logger.exception("Upload failed: %s", exc)
        return jsonify({"success": False, "error": "Upload failed. Please try again."}), 500


# ---------------------------------------------------------------------------
# Detection pipeline APIs
# ---------------------------------------------------------------------------

def _is_processing_or_queued(video_id: int) -> bool:
    """True if this video is currently running or waiting in the queue."""
    if db.processing_queue_position(video_id) is not None:
        return True
    if _processing_jobs.get(video_id, {}).get("state") == "processing":
        return True
    with _queue_lock:
        if _running_video_id == video_id:
            return True
        return any(entry[0] == video_id for entry in _process_queue)


def _queue_position(video_id: int) -> int | None:
    position = db.processing_queue_position(video_id)
    if position is not None:
        return position
    with _queue_lock:
        if _running_video_id == video_id:
            return 0
        for idx, entry in enumerate(_process_queue, start=1):
            if entry[0] == video_id:
                return idx
    return None


def _fail_processing_run(
    run_id: int, exc: BaseException, *, worker_id: str | None = None
) -> bool | None:
    progress = getattr(exc, "progress_snapshot", None)
    try:
        return db.finish_processing_run(
            run_id,
            status="failed",
            error_message=str(exc),
            diagnostics_json=getattr(exc, "diagnostics_json", None),
            geometry_snapshot_json=getattr(exc, "geometry_snapshot_json", None),
            progress=progress,
            worker_id=worker_id,
        )
    except Exception:
        logger.exception("Failed to mark processing run %d as failed", run_id)
        return None


def _call_process_video(video_id, *, enabled_violations, processing_run_id, progress_tracker=None, worker_id=None):
    """Invoke process_video, passing optional kwargs only when supported."""
    kwargs = {"enabled_violations": enabled_violations}
    try:
        params = inspect.signature(process_video).parameters
    except (TypeError, ValueError):
        params = {}
    if "processing_run_id" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        kwargs["processing_run_id"] = processing_run_id
    if progress_tracker is not None and (
        "progress_tracker" in params
        or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    ):
        kwargs["progress_tracker"] = progress_tracker
    if "cancel_requested" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        event = _processing_cancel_events.setdefault(processing_run_id, threading.Event())
        kwargs["cancel_requested"] = event.is_set
    if "defer_video_status" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        kwargs["defer_video_status"] = True

    def _persist_progress(cur: int, tot: int) -> None:
        # Throttled DB write via progress_tracker snapshot when available.
        job = _processing_jobs.get(video_id)
        tracker = job.get("tracker") if job else None
        if tracker is None:
            return
        snap = tracker.snapshot()
        # Persist every ~30 frames to keep status recoverable across refresh.
        if cur == 1 or cur % 30 == 0 or (tot and cur >= tot):
            try:
                if worker_id is None:
                    db.update_processing_run_progress(processing_run_id, snap)
                else:
                    db.update_processing_run_progress(processing_run_id, snap, worker_id=worker_id)
            except Exception:
                logger.exception("Failed to persist progress for run %s", processing_run_id)

    if "progress_callback" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        kwargs["progress_callback"] = _persist_progress
    return process_video(video_id, **kwargs)


def _adopt_running_attempt(video_id: int, attempt_token: object) -> None:
    """Record ``attempt_token`` as the local owner of ``video_id`` under the queue lock."""
    global _running_video_id
    with _queue_cv:
        _running_video_ids.add(int(video_id))
        _local_attempt_tokens[int(video_id)] = attempt_token
        _running_video_id = next(iter(_running_video_ids), None)
        _queue_cv.notify_all()


def _finish_local_attempt(
    video_id: int,
    run_id: int,
    attempt_token: object,
    attempt_job: dict,
    cancel_event: threading.Event,
    *,
    drop_job: bool = False,
    replacement_job: dict | None = None,
) -> bool:
    """Retire this attempt's in-memory mirrors when it still owns the video.

    The legacy ``_running_video_id`` assignment lives in this module-level
    function, under ``_queue_cv``, so a nested worker helper cannot bind a
    local name and leave the shared marker stale. A replacement attempt that
    already stored a different token keeps its job, cancellation event,
    running-set membership, preview, and the marker.
    """
    global _running_video_id
    preview_generation = preview_hub.generation(video_id)
    with _queue_cv:
        if _local_attempt_tokens.get(video_id) is not attempt_token:
            return False
        current = _processing_jobs.get(video_id)
        if current is attempt_job:
            if replacement_job is not None:
                _processing_jobs[video_id] = replacement_job
            elif drop_job:
                _processing_jobs.pop(video_id, None)
        if _processing_cancel_events.get(run_id) is cancel_event:
            _processing_cancel_events.pop(run_id, None)
        _running_video_ids.discard(video_id)
        _local_attempt_tokens.pop(video_id, None)
        _running_video_id = next(iter(_running_video_ids), None)
        _queue_cv.notify_all()
    preview_hub.clear_if_generation(video_id, preview_generation)
    return True


def _processing_worker(worker_id: str = "tavidm-process-worker") -> None:
    """Claim durable account-fair jobs until shutdown."""
    global _running_video_id
    while not _worker_shutdown.is_set():
        try:
            claimed = db.claim_next_processing_run(worker_id)
        except Exception:
            logger.exception("Worker %s could not claim the next video run", worker_id)
            _worker_shutdown.wait(1.0)
            continue
        if not claimed:
            with _queue_cv:
                _queue_cv.wait(timeout=0.5)
            continue
        video_id = int(claimed["video_id"])
        run_id = int(claimed["id"])
        if _worker_shutdown.is_set():
            db.release_processing_claim(run_id, worker_id)
            return
        try:
            enabled_violations = tuple(
                json.loads(claimed.get("enabled_violations_json") or "[]")
            )
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            logger.exception("Invalid violation snapshot in processing run %d", run_id)
            db.finish_processing_run(
                run_id, status="failed", error_message=str(exc), worker_id=worker_id
            )
            continue
        attempt_token = object()
        with _queue_cv:
            _running_video_ids.add(video_id)
            _local_attempt_tokens[video_id] = attempt_token
            _running_video_id = next(iter(_running_video_ids), None)
            _process_queue[:] = [entry for entry in _process_queue if entry[2] != run_id]
            _queue_cv.notify_all()
        job = _processing_jobs.get(video_id) or {}
        tracker = job.get("tracker") or ProgressTracker(
            run_id=run_id, video_id=video_id, viewer_mode=job.get("viewer_mode") or "background"
        )
        tracker.set_queued(False, position=0)
        tracker.set_stage("loading_model")
        _processing_jobs[video_id] = {
            "state": "processing",
            "error": None,
            "run_id": run_id,
            "tracker": tracker,
            "viewer_mode": job.get("viewer_mode") or "background",
        }
        attempt_job = _processing_jobs[video_id]
        # Reserved immediately before the first GPU inference call and released
        # in the finally below, so cancellation, failure, and shutdown all free
        # the device. No queue mutex is held while waiting or while inferring.
        lease_stop = threading.Event()
        cancel_event = _processing_cancel_events.setdefault(run_id, threading.Event())

        def _evict_attempt_state() -> None:
            """Drop only this attempt's cache entry; SQLite lease remains authoritative."""
            if _processing_jobs.get(video_id) is attempt_job:
                _processing_jobs.pop(video_id, None)

        def _maintain_claim() -> None:
            while not lease_stop.wait(10.0):
                try:
                    if not db.heartbeat_processing_run(run_id, worker_id):
                        logger.error("Worker claim lost for processing run %d", run_id)
                        cancel_event.set()
                        return
                    if db.processing_cancel_requested(run_id, worker_id):
                        cancel_event.set()
                except Exception:
                    logger.exception("Worker %s heartbeat failed for run %d", worker_id, run_id)

        lease_thread = threading.Thread(
            target=_maintain_claim, daemon=True, name=f"lease-{run_id}"
        )
        gpu_token = None

        def _stop_lease_thread() -> None:
            lease_stop.set()
            if lease_thread.ident is not None:
                lease_thread.join(timeout=1.0)

        def _cleanup_unstarted_attempt() -> None:
            # The SQLite lease stays active. Duplicate enqueue stays blocked
            # until claim recovery; only this attempt's local mirrors are dropped.
            _stop_lease_thread()
            _finish_local_attempt(
                video_id,
                run_id,
                attempt_token,
                attempt_job,
                cancel_event,
                drop_job=True,
            )

        try:
            lease_thread.start()
            gpu_token = _gpu_slot.acquire(
                f"video-job:{video_id}:{run_id}",
                timeout=_VIDEO_JOB_GPU_WAIT_SEC,
                priority=PRIORITY_VIDEO_JOB,
            )
        except Exception:
            logger.exception("Worker %s could not acquire GPU reservation for run %d", worker_id, run_id)
            _cleanup_unstarted_attempt()
            continue
        if gpu_token is None:
            # Bounded wait elapsed: put the job back at the head of the queue
            # and retry shortly rather than inferring without the reservation.
            logger.warning(
                "GPU reservation unavailable after %.0fs; re-queuing video %d (run %d)",
                _VIDEO_JOB_GPU_WAIT_SEC,
                video_id,
                run_id,
            )
            try:
                released = db.release_processing_claim(run_id, worker_id)
            except Exception:
                logger.exception("Worker %s could not release timed-out claim %d", worker_id, run_id)
                _cleanup_unstarted_attempt()
                continue
            _stop_lease_thread()
            if released is False:
                # This worker no longer owns the claim. Drop only its mirrors
                # when a replacement has not already adopted the video or run.
                _finish_local_attempt(
                    video_id,
                    run_id,
                    attempt_token,
                    attempt_job,
                    cancel_event,
                    drop_job=True,
                )
                continue
            # Both reads are best-effort. A failure is logged and must not
            # escape the worker loop: ``finally`` still retires this attempt,
            # and the handlers below swallow the error so the loop can claim
            # the next job. Publish a queued or cancelled cache entry only
            # after that state is known, and do it before the cancellation
            # history write. Otherwise drop this attempt's job and leave the
            # durable row untouched for the next status request.
            replacement_job = None
            record_cancellation = False
            try:
                try:
                    current_run = db.get_processing_run(run_id)
                except Exception:
                    logger.exception(
                        "Could not inspect released processing run %d", run_id
                    )
                    current_run = None
                else:
                    status = current_run.get("status") if current_run else None
                    if status == "cancelled":
                        tracker.mark_cancelled()
                        replacement_job = {
                            "state": "cancelled",
                            "error": None,
                            "run_id": run_id,
                            "tracker": tracker,
                            "viewer_mode": job.get("viewer_mode") or "background",
                        }
                        record_cancellation = True
                    elif status == "queued":
                        try:
                            position = db.processing_queue_position(video_id)
                        except Exception:
                            logger.exception(
                                "Could not read queue position for released processing run %d",
                                run_id,
                            )
                        else:
                            tracker.set_queued(True, position=position)
                            replacement_job = {
                                "state": "processing",
                                "error": None,
                                "run_id": run_id,
                                "tracker": tracker,
                                "viewer_mode": job.get("viewer_mode") or "background",
                            }
            except Exception:
                logger.exception(
                    "Could not refresh local state after releasing processing run %d",
                    run_id,
                )
                record_cancellation = False
            finally:
                try:
                    _finish_local_attempt(
                        video_id,
                        run_id,
                        attempt_token,
                        attempt_job,
                        cancel_event,
                        drop_job=replacement_job is None,
                        replacement_job=replacement_job,
                    )
                except Exception:
                    logger.exception(
                        "Could not finish local cleanup for released processing run %d",
                        run_id,
                    )
            if record_cancellation:
                try:
                    db.insert_video_history_event(
                        video_id, "processing_cancelled", run_id=run_id
                    )
                except Exception:
                    logger.exception(
                        "Failed to write cancellation history for run %d", run_id
                    )
            continue
        pipeline_ok = False
        result = None
        try:
            try:
                result = _call_process_video(
                    video_id,
                    enabled_violations=enabled_violations,
                    processing_run_id=run_id,
                    progress_tracker=tracker,
                    worker_id=worker_id,
                )
                if not isinstance(result, ProcessVideoResult):
                    result = ProcessVideoResult(events=list(result or []))
                pipeline_ok = True
            except ProcessVideoError as exc:
                if isinstance(exc, ProcessVideoCancelled):
                    cancellation_progress = tracker.snapshot()
                    cancellation_progress["stage"] = "cancelled"
                    try:
                        accepted = db.finish_processing_run(
                            run_id, status="cancelled", progress=cancellation_progress, worker_id=worker_id
                        )
                    except Exception:
                        logger.exception("Could not durably cancel processing run %d", run_id)
                        accepted = None
                    if accepted is True:
                        tracker.mark_cancelled()
                        _processing_jobs[video_id] = {
                            "state": "cancelled", "error": None, "run_id": run_id,
                            "tracker": tracker, "viewer_mode": job.get("viewer_mode") or "background",
                        }
                        try:
                            db.insert_video_history_event(video_id, "processing_cancelled", run_id=run_id)
                        except Exception:
                            logger.exception("Failed to write cancellation history for run %d", run_id)
                    else:
                        logger.error("Could not durably cancel processing run %d; preserving current status", run_id)
                        _evict_attempt_state()
                    continue
                accepted = _fail_processing_run(run_id, exc, worker_id=worker_id)
                if accepted is True:
                    tracker.set_error(str(exc))
                    _processing_jobs[video_id] = {
                        "state": "error", "error": str(exc), "run_id": run_id,
                        "tracker": tracker, "viewer_mode": job.get("viewer_mode") or "background",
                    }
                    try:
                        db.insert_video_history_event(
                            video_id, "processing_failed", run_id=run_id,
                            detail={"error": str(exc)},
                        )
                    except Exception:
                        logger.exception("Failed to write failure history for run %d", run_id)
                else:
                    logger.error("Could not durably fail processing run %d; preserving current status", run_id)
                    _evict_attempt_state()
            except Exception as exc:
                accepted = _fail_processing_run(run_id, exc, worker_id=worker_id)
                if accepted is True:
                    tracker.set_error(str(exc))
                    _processing_jobs[video_id] = {
                        "state": "error", "error": str(exc), "run_id": run_id,
                        "tracker": tracker, "viewer_mode": job.get("viewer_mode") or "background",
                    }
                    try:
                        db.insert_video_history_event(
                            video_id, "processing_failed", run_id=run_id,
                            detail={"error": str(exc)},
                        )
                    except Exception:
                        logger.exception("Failed to write failure history for run %d", run_id)
                else:
                    logger.error("Could not durably fail processing run %d; preserving current status", run_id)
                    _evict_attempt_state()

            if pipeline_ok and result is not None:
                progress = result.progress_snapshot or tracker.snapshot()
                progress.update(
                    {
                        "annotated_video_path": result.annotated_video_path,
                        "annotated_video_ready": result.annotated_video_ready,
                        "detection_records": result.detection_records,
                        "unique_tracks": result.unique_tracks,
                        "class_counts": result.class_counts,
                        "vehicles_crossed": result.vehicles_crossed,
                        "crossing_counts": result.crossing_counts,
                        "violation_candidates": result.violation_candidates,
                        "model_identifier": result.model_identifier,
                        "frames_processed": result.frames_processed,
                        "total_frames": result.total_frames,
                        "source_duration_sec": result.source_duration_sec,
                        "effective_output_fps": result.effective_output_fps,
                        "stage": "completed",
                    }
                )
                try:
                    accepted = db.finish_processing_run(
                        run_id,
                        status="completed",
                        diagnostics_json=result.diagnostics_json,
                        geometry_snapshot_json=result.geometry_snapshot_json,
                        progress=progress,
                        worker_id=worker_id,
                    )
                    if accepted is not True:
                        logger.error("Worker %s lost claim before finishing run %d", worker_id, run_id)
                        _evict_attempt_state()
                    else:
                        annotated_url = (
                            f"/api/videos/{video_id}/annotated/{run_id}"
                            if result.annotated_video_ready else None
                        )
                        tracker.mark_completed(
                            annotated_ready=result.annotated_video_ready,
                            annotated_url=annotated_url,
                        )
                        _processing_jobs[video_id] = {
                            "state": "done", "error": None, "run_id": run_id,
                            "tracker": tracker, "viewer_mode": job.get("viewer_mode") or "background",
                            "result": result,
                        }
                        try:
                            db.insert_video_history_event(
                                video_id,
                                "processing_completed",
                                run_id=run_id,
                                detail={
                                    "detection_records": result.detection_records,
                                    "violation_candidates": result.violation_candidates,
                                    "annotated_video_ready": result.annotated_video_ready,
                                    "model_identifier": result.model_identifier,
                                },
                            )
                        except Exception:
                            logger.exception("Failed to write completion history for run %d", run_id)
                except Exception:
                    logger.exception(
                        "Processing run %d row write failed after a successful pipeline; "
                        "video %d terminal write failed.",
                        run_id,
                        video_id,
                    )
                    try:
                        failed_write = db.finish_processing_run(
                            run_id,
                            status="failed",
                            error_message="Failed to write completed processing result.",
                            diagnostics_json=result.diagnostics_json,
                            geometry_snapshot_json=result.geometry_snapshot_json,
                            worker_id=worker_id,
                        )
                        if failed_write is True:
                            tracker.set_error("Failed to write completed processing result.")
                            _processing_jobs[video_id] = {
                                "state": "error", "error": tracker.snapshot().get("error"),
                                "run_id": run_id, "tracker": tracker,
                                "viewer_mode": job.get("viewer_mode") or "background",
                            }
                        else:
                            _evict_attempt_state()
                    except Exception:
                        logger.exception("Failed to record terminal write failure for run %d", run_id)
                        try:
                            current = db.get_processing_run(run_id)
                        except Exception:
                            current = None
                        # A history or terminal write exception is not proof of
                        # durable failure. Leave the current status recoverable.
                        _evict_attempt_state()
        finally:
            _stop_lease_thread()
            try:
                _finish_local_attempt(
                    video_id,
                    run_id,
                    attempt_token,
                    attempt_job,
                    cancel_event,
                    drop_job=False,
                )
            finally:
                # Always release the device, including on cancellation/failure.
                _gpu_slot.release(gpu_token)


# ---------------------------------------------------------------------------
# Motorcycle detail crop-scan worker (bounded, shared-GPU-reservation aware)
# ---------------------------------------------------------------------------
_detail_scanner: MotorcycleDetailScanner | None = None
_detail_scanner_lock = threading.Lock()
_detail_bootstrap_lock = threading.Lock()
_detail_bootstrap_done = False
# Set at import time when this process can never serve a request (the Flask
# development reloader parent, or an explicit operator opt-out), so no
# background thread is ever started twice for the same deployment.


def _background_workers_allowed() -> bool:
    """True when this process may own background workers.

    Flask's development reloader imports the app twice: the parent re-executes
    the module but never answers a request, so it must not start a worker
    thread. ``TAVIDM_DISABLE_BACKGROUND_WORKERS=1`` is the operator opt-out.
    """
    if os.environ.get("TAVIDM_DISABLE_BACKGROUND_WORKERS", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return False
    debug = os.environ.get("WERKZEUG_DEBUG") or os.environ.get("FLASK_DEBUG") or ""
    reloading = str(debug).strip().lower() in ("1", "true", "yes", "on")
    serving_child = os.environ.get("WERKZEUG_RUN_MAIN", "").strip().lower() == "true"
    return not (reloading and not serving_child)


_detail_workers_allowed = _background_workers_allowed()


def _detail_gpu_idle() -> bool:
    """Cheap hint: is the single GPU video-processing slot free right now?

    This is only a pre-filter. Mutual exclusion is enforced by the shared GPU
    reservation (``_gpu_slot``), which the crop scanner, the manual scan, the
    video worker, and every live camera frame all take.
    """
    with _queue_cv:
        return not _running_video_ids and not _process_queue


def _ensure_detail_scanner() -> MotorcycleDetailScanner:
    """Return the single background detail scanner, starting it once.

    Idempotent under repeated startup calls, tests, and the development
    reloader: the instance is created once and ``start()`` is a no-op while the
    thread is already alive. ``start()`` runs under the same lock as the
    creation so two concurrent callers cannot both spawn a thread.
    """
    global _detail_scanner
    with _detail_scanner_lock:
        if _detail_scanner is None:
            _detail_scanner = MotorcycleDetailScanner(
                idle_check=_detail_gpu_idle, gpu_slot=_gpu_slot
            )
        scanner = _detail_scanner
        if not scanner.is_alive():
            scanner.start()
    return scanner


def _detail_scanner_without_starting() -> MotorcycleDetailScanner:
    """Create the single scanner instance but do not start its thread yet.

    ``bootstrap_detail_queue`` uses this so the start-up recovery completes
    *before* the loop's first pass, which would otherwise perform the
    stale-only recovery and consume the one-shot recovery.
    """
    global _detail_scanner
    with _detail_scanner_lock:
        if _detail_scanner is None:
            _detail_scanner = MotorcycleDetailScanner(
                idle_check=_detail_gpu_idle, gpu_slot=_gpu_slot
            )
        return _detail_scanner


def bootstrap_detail_queue() -> MotorcycleDetailScanner | None:
    """Resume queued/abandoned motorcycle detail work after start-up.

    Performs the one-time recovery of ``scanning`` rows abandoned by a previous
    process (they were claimed by a process that no longer exists, so they are
    resumable immediately, not only after the stale window) and then starts the
    background scanner. Recovery strictly precedes ``start()`` so the loop's
    first ``run_once`` cannot perform the stale-only recovery first and consume
    the one-shot start-up pass. This makes queued work resume **without a newly
    enqueued video**. Runs at most once per process, in the process that
    actually serves requests, and never duplicates a worker thread.
    """
    global _detail_bootstrap_done
    with _detail_bootstrap_lock:
        if _detail_bootstrap_done or not _detail_workers_allowed:
            return _detail_scanner
        try:
            scanner = _detail_scanner_without_starting()
            recovered = scanner.recover_abandoned(include_recent=True)
            if recovered is None:
                # Retry on the next request; a stale-only fallback or DB error
                # cannot establish that recent abandoned rows were recovered.
                return None
            scanner = _ensure_detail_scanner()
        except Exception:  # pragma: no cover - defensive; never block startup
            logger.exception("failed to bootstrap the motorcycle detail scanner")
            return None
        _detail_bootstrap_done = True
        return scanner


@app.before_request
def _start_detail_scanner_on_first_request():
    """Start the detail scanner in the serving process only.

    The reloader parent imports this module but never answers a request, so
    hooking the first request keeps exactly one scanner thread alive per
    deployment (and none in a bare test process that never serves traffic).
    """
    if _detail_workers_allowed:
        bootstrap_detail_queue()


def stop_detail_scanner(timeout: float = 3.0) -> None:
    """Stop the detail scanner (tests and graceful shutdown)."""
    global _detail_scanner
    with _detail_scanner_lock:
        scanner = _detail_scanner
        _detail_scanner = None
    if scanner is not None:
        scanner.stop(timeout=timeout)


def _ensure_worker() -> None:
    """Ensure workers exist up to the supported administrator job limit."""
    global _worker_started, _worker_thread, _worker_threads
    with _worker_start_lock:
        _worker_shutdown.clear()
        _worker_threads = [thread for thread in _worker_threads if thread.is_alive()]
        existing = {thread.name for thread in _worker_threads}
        for index in (1, 2):
            name = f"tavidm-process-worker-{index}"
            if name in existing:
                continue
            thread = threading.Thread(
                target=_processing_worker,
                args=(name,),
                daemon=True,
                name=name,
            )
            _worker_threads.append(thread)
            thread.start()
        _worker_thread = _worker_threads[0] if _worker_threads else None
        _worker_started = True


def stop_processing_worker(timeout: float = 3.0) -> None:
    """Stop the background worker and join it.

    Production never needs this. Tests call it so the worker releases any
    SQLite handle before the temporary database directory is deleted.
    """
    global _worker_started, _worker_thread, _worker_threads, _running_video_id
    _worker_shutdown.set()
    with _queue_cv:
        _queue_cv.notify_all()
    threads = list(_worker_threads)
    for thread in threads:
        if thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=timeout)
    with _worker_start_lock:
        _worker_started = False
        _worker_thread = None
        _worker_threads = []
    _running_video_id = None
    _running_video_ids.clear()
    _local_attempt_tokens.clear()
    stop_detail_scanner(timeout=timeout)


def _enqueue_processing(video_id: int, enabled_violations: tuple[str, ...], run_id: int) -> bool:
    """Append a job. Returns True if it must wait behind another video."""
    with _queue_cv:
        _process_queue.append((video_id, enabled_violations, run_id))
        try:
            position = [entry[0] for entry in _process_queue].index(video_id) + 1
        except ValueError:
            position = 0
        slot_busy = any(
            vid != video_id and v.get("state") == "processing"
            for vid, v in _processing_jobs.items()
        )
        queued = slot_busy or position > 1 or _running_video_id is not None
        _queue_cv.notify_all()
    _ensure_worker()
    bootstrap_detail_queue()
    return queued


def _try_claim_enqueue(
    video_id: int,
    *,
    enabled: tuple[str, ...],
    viewer_mode: str,
    actor_user_id: int | None,
) -> tuple[str, int | None, bool | None, int | None]:
    """Atomically check duplicates and enqueue under the queue lock.

    Returns (status, run_id, queued, position) where status is
    'accepted' or 'already_busy'.
    """
    run_id = db.enqueue_processing_run(
        video_id,
        json.dumps(list(enabled)),
        viewer_mode=viewer_mode,
    )
    if run_id is None:
        return "already_busy", None, None, None
    with _queue_cv:
        tracker = ProgressTracker(run_id=run_id, video_id=video_id, viewer_mode=viewer_mode)
        position = db.processing_queue_position(video_id)
        queued = position != 0
        tracker.set_queued(queued, position=position)
        _processing_jobs[video_id] = {
            "state": "processing",
            "error": None,
            "run_id": run_id,
            "tracker": tracker,
            "viewer_mode": viewer_mode,
        }
        _process_queue.append((video_id, enabled, run_id))
        _queue_cv.notify_all()

    _ensure_worker()
    bootstrap_detail_queue()
    db.insert_video_history_event(
        video_id,
        "processing_queued",
        run_id=run_id,
        actor_user_id=actor_user_id,
        detail={
            "viewer_mode": viewer_mode,
            "enabled_violations": list(enabled),
            "queued": queued,
            "queue_position": position,
        },
    )
    return "accepted", run_id, queued, position


def _build_status_payload(video_id: int, row: dict) -> dict:
    job = _processing_jobs.get(video_id, {})
    tracker: ProgressTracker | None = job.get("tracker")
    run_id = job.get("run_id")
    latest = None
    if run_id:
        latest = db.get_processing_run(run_id)
    if latest is None:
        latest = db.get_latest_processing_run(video_id)
        if latest:
            run_id = latest["id"]

    current_result = None
    if hasattr(db, "get_current_completed_result_run"):
        current_result = db.get_current_completed_result_run(video_id)
    elif hasattr(db, "get_latest_completed_processing_run"):
        current_result = db.get_latest_completed_processing_run(video_id)

    # Annotated replay always follows the current completed result, never a
    # failed/queued/running later attempt.
    result_for_annotated = current_result
    annotated_ready = bool(result_for_annotated and result_for_annotated.get("annotated_video_ready"))
    annotated_url = (
        f"/api/videos/{video_id}/annotated/{result_for_annotated['id']}"
        if annotated_ready and result_for_annotated
        else None
    )

    if tracker is not None:
        payload = tracker.snapshot()
        payload["annotated_video_ready"] = annotated_ready or bool(payload.get("annotated_video_ready"))
        if annotated_url:
            payload["annotated_video_url"] = annotated_url
        elif not payload.get("annotated_video_url"):
            payload["annotated_video_url"] = None
        payload["current_result_run_id"] = current_result["id"] if current_result else None
        payload["latest_attempt_status"] = latest.get("status") if latest else None
    elif latest:
        class_counts = {}
        raw_cc = latest.get("class_counts_json")
        if raw_cc:
            try:
                class_counts = json.loads(raw_cc)
            except (TypeError, json.JSONDecodeError):
                class_counts = {}
        crossing_counts = {}
        raw_crossings = latest.get("crossing_counts_json")
        if raw_crossings:
            try:
                crossing_counts = json.loads(raw_crossings)
            except (TypeError, json.JSONDecodeError):
                crossing_counts = {}
        # When the latest attempt is not the current completed result, surface
        # attempt progress/error separately from completed-result annotations.
        attempt_is_current_completed = bool(
            current_result
            and latest
            and int(current_result["id"]) == int(latest["id"])
            and latest.get("status") == "completed"
        )
        if attempt_is_current_completed:
            display_counts = class_counts
            display_det = latest.get("detection_records") or 0
            display_tracks = latest.get("unique_tracks")
            display_cands = latest.get("violation_candidates") or 0
            display_crossing_counts = crossing_counts
            display_crossings = latest.get("vehicles_crossed")
        elif current_result and latest.get("status") in ("failed", "cancelled", "queued", "running"):
            display_counts = {}
            raw_crc = current_result.get("class_counts_json")
            if raw_crc:
                try:
                    display_counts = json.loads(raw_crc)
                except (TypeError, json.JSONDecodeError):
                    display_counts = {}
            display_det = current_result.get("detection_records") or 0
            display_tracks = current_result.get("unique_tracks")
            display_cands = current_result.get("violation_candidates") or 0
            display_crossing_counts = {}
            raw_current_crossings = current_result.get("crossing_counts_json")
            if raw_current_crossings:
                try:
                    display_crossing_counts = json.loads(raw_current_crossings)
                except (TypeError, json.JSONDecodeError):
                    display_crossing_counts = {}
            display_crossings = current_result.get("vehicles_crossed")
        else:
            display_counts = class_counts
            display_det = latest.get("detection_records") or 0
            display_tracks = latest.get("unique_tracks")
            display_cands = latest.get("violation_candidates") or 0
            display_crossing_counts = crossing_counts
            display_crossings = latest.get("vehicles_crossed")
        payload = {
            "run_id": latest.get("id"),
            "video_id": video_id,
            "state": job.get("state") or (
                "done" if latest.get("status") == "completed"
                else "error" if latest.get("status") == "failed"
                else "cancelled" if latest.get("status") == "cancelled"
                else "processing" if latest.get("status") in ("queued", "running")
                else None
            ),
            "stage": latest.get("stage") or (
                "completed" if latest.get("status") == "completed"
                else "failed" if latest.get("status") == "failed"
                else "cancelled" if latest.get("status") == "cancelled"
                else "queued" if latest.get("status") == "queued"
                else "processing"
            ),
            "queued": latest.get("status") == "queued",
            "queue_position": None,
            "frames_processed": latest.get("frames_processed") or 0,
            "total_frames": latest.get("total_frames"),
            "progress_percent": float(latest.get("progress_percent") or 0),
            "elapsed_sec": latest.get("elapsed_sec"),
            "processing_fps": latest.get("processing_fps"),
            "eta_sec": None,
            "detection_records": display_det,
            "unique_tracks": display_tracks,
            "class_counts": display_counts,
            "vehicles_crossed": display_crossings,
            "crossing_counts": display_crossing_counts,
            "violation_candidates": display_cands,
            "annotated_video_ready": annotated_ready,
            "annotated_video_url": annotated_url,
            "error": latest.get("error_message") or job.get("error"),
            "model_identifier": latest.get("model_identifier"),
            "viewer_mode": latest.get("viewer_mode"),
            "source_duration_sec": latest.get("source_duration_sec"),
            "started_at": latest.get("started_at"),
            "finished_at": latest.get("finished_at"),
            "diagnostics": [],
            "current_result_run_id": current_result["id"] if current_result else None,
            "latest_attempt_status": latest.get("status"),
        }
    else:
        payload = {
            "run_id": None,
            "video_id": video_id,
            "state": job.get("state"),
            "stage": None,
            "queued": False,
            "queue_position": None,
            "frames_processed": 0,
            "total_frames": None,
            "progress_percent": 0.0,
            "elapsed_sec": None,
            "processing_fps": None,
            "eta_sec": None,
            "detection_records": 0,
            "unique_tracks": None,
            "class_counts": {},
            "vehicles_crossed": None,
            "crossing_counts": {},
            "violation_candidates": 0,
            "annotated_video_ready": annotated_ready,
            "annotated_video_url": annotated_url,
            "error": job.get("error"),
            "model_identifier": None,
            "viewer_mode": None,
            "source_duration_sec": row.get("duration_sec"),
            "started_at": None,
            "finished_at": None,
            "diagnostics": [],
            "current_result_run_id": current_result["id"] if current_result else None,
            "latest_attempt_status": None,
        }

    queued = _is_processing_or_queued(video_id)
    position = _queue_position(video_id)
    payload["queued"] = queued and (position is None or position > 0) and job.get("state") != "done"
    if position is not None:
        payload["queue_position"] = position
    payload["video_status"] = row.get("status")
    payload["job_state"] = job.get("state") or payload.get("state")
    payload["job_error"] = job.get("error") or payload.get("error")
    payload["success"] = True
    if payload.get("run_id") is None and run_id is not None:
        payload["run_id"] = run_id
    return payload


def _enqueue_video_job(
    video_id: int,
    *,
    enabled: tuple[str, ...],
    viewer_mode: str = "background",
    actor_user_id: int | None = None,
) -> tuple[int, bool]:
    """Create run + queue atomically. Raises ValueError if already busy."""
    status, run_id, queued, _position = _try_claim_enqueue(
        video_id,
        enabled=enabled,
        viewer_mode=viewer_mode,
        actor_user_id=actor_user_id,
    )
    if status != "accepted" or run_id is None:
        raise ValueError("Video is already queued or processing.")
    return run_id, bool(queued)


@app.route("/api/videos/<int:video_id>/process", methods=["POST"])
@auth.role_required("enforcer")
def api_process_video(video_id: int):
    row = _accessible_video(video_id)
    if row is None:
        return jsonify({"success": False, "error": "Video not found."}), 404
    if _is_processing_or_queued(video_id):
        queued = video_id in [e[0] for e in _process_queue]
        return jsonify({
            "success": False,
            "error": "Video is already queued for processing." if queued
            else "Video is already being processed.",
            "queued": queued,
        }), 409
    if not row.get("annotation_id"):
        return jsonify({
            "success": False,
            "error": "Annotate traffic zones before processing this video.",
        }), 400

    payload = request.get_json(silent=True) or {}
    requested = payload.get("enabled_violations")
    viewer_mode = (payload.get("viewer_mode") or "background").strip().lower()
    if viewer_mode not in ("background", "watch_live"):
        viewer_mode = "background"
    try:
        if requested is None:
            enabled = load_enabled_violations()
        else:
            enabled = validate_enabled_violations(requested)
    except ViolationConfigError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400

    user = auth.current_user()
    try:
        run_id, queued = _enqueue_video_job(
            video_id,
            enabled=enabled,
            viewer_mode=viewer_mode,
            actor_user_id=user["id"] if user else None,
        )
    except ValueError:
        queued = video_id in [e[0] for e in _process_queue]
        return jsonify({
            "success": False,
            "error": "Video is already queued for processing." if queued
            else "Video is already being processed.",
            "queued": queued,
        }), 409

    if queued:
        message = "Processing queued for the next available account-safe slot."
    else:
        message = "Processing started."
    return jsonify({
        "success": True,
        "message": message,
        "queued": queued,
        "enabled_violations": list(enabled),
        "run_id": run_id,
        "viewer_mode": viewer_mode,
        "queue_position": _queue_position(video_id),
        "preview_url": f"/api/videos/{video_id}/process-preview",
    })


@app.route("/api/videos/<int:video_id>/process-cancel", methods=["POST"])
@auth.role_required("enforcer")
def api_cancel_processing(video_id: int):
    if _accessible_video(video_id) is None:
        return jsonify({"success": False, "error": "Video not found."}), 404
    payload = request.get_json(silent=True) or {}
    try:
        run_id = int(payload.get("run_id"))
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "A valid run_id is required."}), 400
    run = db.get_processing_run(run_id)
    if run and int(run.get("video_id") or -1) == video_id and run.get("status") == "cancelled":
        return jsonify({"success": True, "state": "cancelled", "run_id": run_id})
    latest = db.get_latest_processing_run(video_id) if hasattr(db, "get_latest_processing_run") else None
    if not run or int(run.get("video_id") or -1) != video_id or not latest or int(latest["id"]) != run_id:
        return jsonify({"success": False, "error": "The processing run is no longer current."}), 409
    job = _processing_jobs.get(video_id) or {}
    user = auth.current_user()
    state = db.request_processing_cancel(run_id)
    if state == "cancelled":
        with _queue_cv:
            _process_queue[:] = [entry for entry in _process_queue if entry[2] != run_id]
            tracker = job.get("tracker")
            if tracker:
                tracker.mark_cancelled()
            _processing_jobs[video_id] = {**job, "state": "cancelled", "error": None}
            previous = db.get_current_completed_result_run(video_id)
            db.update_video(video_id, status="processed" if previous else "ready")
            _queue_cv.notify_all()
        db.insert_video_history_event(
            video_id, "processing_cancelled", run_id=run_id,
            actor_user_id=user["id"] if user else None, detail={"was_queued": True},
        )
        return jsonify({"success": True, "state": "cancelled", "run_id": run_id})
    if state == "stopping":
        _processing_cancel_events.setdefault(run_id, threading.Event()).set()
        db.insert_video_history_event(
            video_id, "processing_cancel_requested", run_id=run_id,
            actor_user_id=user["id"] if user else None, detail={"was_queued": False},
        )
        return jsonify({"success": True, "state": "stopping", "run_id": run_id})
    return jsonify({"success": False, "error": "The processing run is no longer active."}), 409


@app.route("/api/videos/process-bulk", methods=["POST"])
@auth.role_required("enforcer")
def api_process_bulk():
    payload = request.get_json(silent=True) or {}
    video_ids = payload.get("video_ids") or []
    if not isinstance(video_ids, list) or not video_ids:
        return jsonify({"success": False, "error": "video_ids must be a non-empty list."}), 400
    requested = payload.get("enabled_violations")
    try:
        if requested is None:
            enabled = load_enabled_violations()
        else:
            enabled = validate_enabled_violations(requested)
    except ViolationConfigError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400

    user = auth.current_user()
    # Reject a mixed-owner batch before enqueueing any item; otherwise a caller
    # could trigger processing of another account's video in the same request.
    for raw_id in video_ids:
        try:
            requested_video_id = int(raw_id)
        except (TypeError, ValueError):
            continue
        existing_video = db.get_video(requested_video_id)
        if existing_video is not None and _accessible_video(requested_video_id, user) is None:
            return jsonify({"success": False, "error": "Video not found."}), 404
    accepted = []
    rejected = []
    already_queued = []
    for raw_id in video_ids:
        try:
            vid = int(raw_id)
        except (TypeError, ValueError):
            rejected.append({"video_id": raw_id, "reason": "Invalid video id."})
            continue
        row = db.get_video(vid)
        if row is None:
            rejected.append({"video_id": vid, "reason": "Video not found."})
            continue
        if not row.get("annotation_id"):
            rejected.append({"video_id": vid, "reason": "Missing zone annotation."})
            continue
        if row.get("status") not in ("ready", "processed"):
            rejected.append({"video_id": vid, "reason": f"Status '{row.get('status')}' is not ready."})
            continue
        status, run_id, queued, position = _try_claim_enqueue(
            vid,
            enabled=enabled,
            viewer_mode="background",
            actor_user_id=user["id"] if user else None,
        )
        if status == "already_busy":
            already_queued.append({"video_id": vid, "reason": "Already queued or processing."})
            continue
        accepted.append({
            "video_id": vid,
            "run_id": run_id,
            "queued": queued,
            "queue_position": position,
        })

    return jsonify({
        "success": True,
        "accepted": accepted,
        "rejected": rejected,
        "already_queued": already_queued,
        "enabled_violations": list(enabled),
    })


@app.route("/api/videos/<int:video_id>/process-status", methods=["GET"])
@auth.login_required
def api_process_status(video_id: int):
    row = _accessible_video(video_id)
    if row is None:
        return jsonify({"success": False, "error": "Video not found."}), 404
    return jsonify(_build_status_payload(video_id, row))


@app.route("/api/processing-jobs", methods=["GET"])
@auth.login_required
def api_processing_jobs():
    raw_limit = request.args.get("recent_limit", "20")
    raw_video_id = request.args.get("video_id")
    try:
        recent_limit = int(raw_limit)
        if recent_limit < 1:
            raise ValueError
        video_id = int(raw_video_id) if raw_video_id is not None else None
        if video_id is not None and video_id < 1:
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "Invalid processing-jobs query parameters."}), 400
    actor = auth.current_user()
    selected_uploader_id, error, status = _requested_uploader_id(
        request.args.get("uploader_id"), actor
    )
    if error:
        return jsonify({"success": False, "error": error}), status
    if video_id is not None and _accessible_video(video_id, actor) is None:
        return jsonify({"success": False, "error": "Video not found."}), 404
    scope = _account_video_scope(actor, uploader_id=selected_uploader_id)
    snapshot = build_processing_jobs_snapshot(
        recent_limit=min(recent_limit, 100), video_id=video_id, **scope
    )
    # Ownership is applied in the SQL query before LIMIT. Do not enumerate all
    # account videos here: that defeats the bounded recent-history query.
    can_stop = (actor or {}).get("role") in ("admin", "enforcer")
    for job in snapshot["active"]:
        job["can_stop"] = can_stop
    return jsonify(snapshot)


@app.route("/api/videos/<int:video_id>/process-preview")
@auth.login_required
def api_process_preview(video_id: int):
    """MJPEG of the latest annotated processing frame (same run — no extra inference)."""
    row = _accessible_video(video_id)
    if row is None:
        return jsonify({"success": False, "error": "Video not found."}), 404

    def _active() -> bool:
        job = _processing_jobs.get(video_id, {})
        if job.get("state") == "processing":
            return True
        # Keep streaming briefly after completion so the UI can show last frame.
        return job.get("state") in ("done", "error") and preview_hub.latest(video_id) is not None

    return Response(
        preview_hub.mjpeg_generator(video_id, is_active=_active),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/videos/<int:video_id>/media")
@auth.login_required
def api_video_media(video_id: int):
    row = _accessible_video(video_id)
    if row is None:
        return jsonify({"success": False, "error": "Video not found."}), 404
    return safe_media_response(
        row["filepath"],
        roots=[config.UPLOAD_FOLDER],
        request=request,
        download_name=row.get("filename") or f"video_{video_id}.mp4",
        as_attachment=False,
        mimetype="video/mp4",
    )


@app.route("/api/videos/<int:video_id>/annotated/<int:run_id>")
@auth.login_required
def api_annotated_video(video_id: int, run_id: int):
    row = _accessible_video(video_id)
    if row is None:
        return jsonify({"success": False, "error": "Video not found."}), 404
    run = db.get_processing_run(run_id)
    if run is None or int(run.get("video_id") or -1) != video_id:
        return jsonify({"success": False, "error": "Annotated run not found."}), 404
    if not run.get("annotated_video_ready"):
        return jsonify({"success": False, "error": "Annotated video is not ready."}), 404
    path = run.get("annotated_video_path") or str(annotated_final_path(run_id))
    as_attachment = request.args.get("download") in ("1", "true", "yes")
    mime = mime_for_annotated_path(path)
    return safe_media_response(
        path,
        roots=[config.ANNOTATED_FOLDER],
        request=request,
        download_name=download_name_for_annotated(row.get("filename"), run_id, path),
        as_attachment=as_attachment,
        mimetype=mime,
    )


@app.route("/api/videos/<int:video_id>/history")
@auth.login_required
def api_video_history(video_id: int):
    row = _accessible_video(video_id)
    if row is None:
        return jsonify({"success": False, "error": "Video not found."}), 404
    annotation = db.get_annotation_by_video(video_id)
    template = db.get_zone_template(row["template_id"]) if row.get("template_id") else None
    uploader = db.get_user(row["uploaded_by"]) if row.get("uploaded_by") else None
    runs = db.list_processing_runs(video_id)
    events = db.list_video_history_events(video_id)
    summary = db.detection_summary_for_video(video_id)
    current_run = None
    if hasattr(db, "get_current_completed_result_run"):
        current_run = db.get_current_completed_result_run(video_id)
    elif hasattr(db, "get_latest_completed_processing_run"):
        current_run = db.get_latest_completed_processing_run(video_id)
    latest_attempt = (
        db.get_latest_processing_run(video_id)
        if hasattr(db, "get_latest_processing_run")
        else None
    )
    enriched_runs = []
    for run in runs:
        enabled = []
        raw = run.get("enabled_violations_json")
        if raw:
            try:
                enabled = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                enabled = []
        enriched_runs.append({
            **run,
            "enabled_violations": enabled,
            "queued_at": run.get("queued_at"),
            "started_at": run.get("started_at"),
            "finished_at": run.get("finished_at"),
            "source_duration_sec": run.get("source_duration_sec"),
            "is_current_result": bool(
                current_run and int(current_run["id"]) == int(run["id"])
            ),
            "is_latest_attempt": bool(
                latest_attempt and int(latest_attempt["id"]) == int(run["id"])
            ),
        })
    return jsonify({
        "success": True,
        "video": _db_video_to_ui(row),
        "uploader": _user_to_ui(uploader) if uploader else None,
        "recorded_at": row.get("recorded_at"),
        "recording_time_known": bool(row.get("recorded_at")),
        "source_duration_sec": row.get("duration_sec"),
        "annotation": annotation,
        "template": _template_to_ui(template) if template else None,
        "processing_runs": enriched_runs,
        "history_events": events,
        "detection_summary": summary,
        "current_result_run_id": current_run["id"] if current_run else None,
        "latest_attempt_run_id": latest_attempt["id"] if latest_attempt else None,
        "latest_attempt_status": latest_attempt.get("status") if latest_attempt else None,
    })


@app.route("/api/videos/<int:video_id>/remove-results", methods=["POST"])
@auth.role_required("enforcer")
def api_remove_results(video_id: int):
    if _accessible_video(video_id) is None:
        return jsonify({"success": False, "error": "Video not found."}), 404
    user = auth.current_user()
    try:
        result = remove_processing_results(
            video_id,
            is_busy=_is_processing_or_queued,
            actor_user_id=user["id"] if user else None,
        )
    except VideoLifecycleError as exc:
        return jsonify({"success": False, "error": str(exc)}), exc.status_code
    _processing_jobs.pop(video_id, None)
    preview_hub.clear(video_id)
    return jsonify(result)


@app.route("/api/videos/<int:video_id>", methods=["DELETE"])
@auth.role_required("admin")
def api_delete_video(video_id: int):
    payload = request.get_json(silent=True) or {}
    confirm = payload.get("confirm_filename")
    if not isinstance(confirm, str) or not confirm.strip():
        return jsonify({
            "success": False,
            "error": "Filename confirmation is required for permanent deletion.",
        }), 400
    user = auth.current_user()
    try:
        result = delete_video_permanently(
            video_id,
            is_busy=_is_processing_or_queued,
            actor_user_id=user["id"] if user else None,
            expected_filename=confirm,
            allow_confirmed_dependents=payload.get("delete_confirmed_dependents") is True,
        )
    except VideoLifecycleError as exc:
        return jsonify({"success": False, "error": str(exc)}), exc.status_code
    with _uploaded_frame_jobs_lock:
        _uploaded_frame_jobs.pop(video_id, None)
        # A preview can be published after the lifecycle service collected paths.
        # Either this post-commit cleanup or the worker's post-write check sees it.
        try:
            frame_path_for_video(video_id).unlink(missing_ok=True)
        except OSError:
            logger.exception("Could not remove reference frame for deleted video %s", video_id)
            warning = "The video was deleted, but its reference frame could not be cleaned up."
            result["cleanup_warning"] = " ".join(filter(None, (result.get("cleanup_warning"), warning)))
    _processing_jobs.pop(video_id, None)
    preview_hub.clear(video_id)
    return jsonify(result)


@app.route("/api/upload-processing-analytics")
@auth.login_required
def api_upload_processing_analytics():
    period = request.args.get("period", "today")
    start = request.args.get("start")
    end = request.args.get("end")
    actor = auth.current_user()
    selected_uploader_id, error, status = _requested_uploader_id(request.args.get("uploader_id"), actor)
    if error:
        return jsonify({"success": False, "error": error}), status
    scope = _account_video_scope(actor, uploader_id=selected_uploader_id)
    try:
        data = build_upload_processing_analytics(period, start=start, end=end, **scope)
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    return jsonify({"success": True, "analytics": data})


# ---------------------------------------------------------------------------
# Review queue APIs
# ---------------------------------------------------------------------------

@app.route("/api/review-queue", methods=["GET"])
@auth.role_required("enforcer")
def api_review_queue():
    actor = auth.current_user()
    selected_uploader_id, error, status = _requested_uploader_id(request.args.get("uploader_id"), actor)
    if error:
        return jsonify({"success": False, "error": error}), status
    selected_video_id, error, status = _requested_accessible_video_id(request.args.get("video_id"), actor)
    if error:
        return jsonify({"success": False, "error": error}), status
    scope = _account_video_scope(actor, uploader_id=selected_uploader_id)
    status = request.args.get("status", "pending")
    decision = request.args.get("decision")
    page = max(1, _int_query_arg("page", 1))
    per_page = min(100, max(1, _int_query_arg("per_page", 50)))
    videos = _video_name_map(**scope)
    if decision:
        from core.review_decision_service import REVIEW_DECISIONS

        if decision not in REVIEW_DECISIONS:
            return jsonify({"success": False, "error": "Unknown review decision."}), 400
        rows, total = db.list_review_queue_by_decision(
            decision, page=page, per_page=per_page,
            video_id=selected_video_id, **scope
        )
    else:
        rows, total = db.list_review_queue(
            status=status, page=page, per_page=per_page,
            video_id=selected_video_id, **scope
        )
    last_page = max(1, (total + per_page - 1) // per_page)
    if page > last_page:
        page = last_page
        if decision:
            rows, total = db.list_review_queue_by_decision(
                decision, page=page, per_page=per_page,
                video_id=selected_video_id, **scope
            )
        else:
            rows, total = db.list_review_queue(
                status=status, page=page, per_page=per_page,
                video_id=selected_video_id, **scope
            )
    return jsonify({
        "success": True,
        "items": [_review_to_ui(r, videos) for r in rows],
        "total": total,
        "page": page,
        "per_page": per_page,
    })


def _pending_detail_plate_source(row: dict) -> tuple[str, int] | None:
    from core.pickup_review_handoff import PICKUP_HANDOFF_MARKER

    if row.get("status") != "pending":
        return None
    reason = row.get("reason_log") or ""
    if reason.startswith(PICKUP_HANDOFF_MARKER):
        factors = _detail_json(row.get("contributing_factors_json"), {})
        pickup = factors.get("pickup_review") if isinstance(factors, dict) else None
        candidate_id = pickup.get("candidate_id") if isinstance(pickup, dict) else None
        if type(candidate_id) is int and candidate_id > 0:
            return "pickup", candidate_id
    match = re.search(r"\[motorcycle_detail_candidate:([0-9]+)\]", reason)
    if match:
        return "motorcycle", int(match[1])
    return None


@app.route("/api/review-queue/<int:review_id>/plate-details", methods=["GET", "POST"])
@auth.role_required("enforcer")
def api_review_plate_details(review_id: int):
    """Load OCR evidence or start an attempt from saved review evidence."""
    if request.method == "POST":
        origin = request.headers.get("Origin")
        if (origin is not None and origin != request.host_url.rstrip("/")) or request.headers.get("Sec-Fetch-Site") == "cross-site":
            return jsonify({"success": False, "error": "Cross-site request refused."}), 403
    row = db.get_review_item(review_id)
    if row is None or not _accessible_video_link(row.get("video_id")):
        return jsonify({"success": False, "error": "Review item not found."}), 404
    rescan_note = None
    try:
        from core.plate_review import machine_result_for_review
        from core.plate_runtime import (
            LEGACY_DETAIL_FRAME_SKIP, get_runtime, queue_detail_review_ocr,
            queue_saved_review_ocr, saved_review_vehicle_crop,
        )

        machine = machine_result_for_review(review_id)
        source = _pending_detail_plate_source(row)
        pending = row.get("status") == "pending"
        runtime = get_runtime() if pending else None
        crop = saved_review_vehicle_crop(row) if runtime is not None and not source else None
        can_queue = source is not None and (
            machine["state"] == "none"
            or (
                machine["state"] == "no_candidate_detected"
                and LEGACY_DETAIL_FRAME_SKIP in machine["quality_rejections"]
            )
        )
        payload = request.get_json(silent=True) if request.method == "POST" else None
        manual = isinstance(payload, dict) and "rescan_from" in payload
        rescan_from = payload["rescan_from"] if manual else None
        current_rescan = (
            manual and runtime is not None and rescan_from == machine["attempt_id"]
            and machine["state"] not in ("queued", "processing")
        )
        if source and request.method == "POST" and (
            (not manual and can_queue) or current_rescan
        ):
            kind, candidate_id = source
            getter = db.get_pickup_detail_candidate if kind == "pickup" else db.get_motorcycle_detail_candidate
            lead = getter(candidate_id)
            if lead:
                queue_detail_review_ocr(db, review_id, lead, kind=kind, rescan_from=rescan_from)
            else:
                source = None
                crop = saved_review_vehicle_crop(row) if runtime is not None else None
                if crop and current_rescan:
                    rescan_note = queue_saved_review_ocr(db, review_id, rescan_from=rescan_from)
            machine = machine_result_for_review(review_id)
            if machine["state"] == "none":
                machine["state"] = "disabled" if runtime is None else "unavailable"
        elif crop and request.method == "POST" and current_rescan:
            rescan_note = queue_saved_review_ocr(db, review_id, rescan_from=rescan_from)
            machine = machine_result_for_review(review_id)
        if runtime is not None and not (source or crop):
            rescan_note = "No saved vehicle crop is available for this review."
        can_rescan = bool((source or crop) and runtime is not None and machine["state"] not in ("queued", "processing"))
    except Exception:  # noqa: BLE001 - optional OCR must not block core review
        can_queue = False
        can_rescan = False
        app.logger.exception("plate machine payload unavailable for review %s", review_id)
        machine = {
            "experimental": True,
            "state": "unavailable",
            "outcome_is_ambiguous": True,
            "eligible_for_confirmation": False,
            "candidates": [],
            "notes": "Experimental local OCR payload unavailable.",
        }
    choice = None
    try:
        event = db.get_review_plate_choice(review_id)
        detail = json.loads(event.get("detail_json") or "{}") if event else {}
        if detail.get("pending_review_plate_choice"):
            choice = {
                "accepted_plate_text": detail.get("accepted_plate_text"),
                "verified_by": event.get("actor_user_id"),
            }
    except Exception:  # noqa: BLE001 - optional plate review must not block core review
        app.logger.exception("pending plate choice unavailable for review %s", review_id)
    return jsonify({
        "success": True,
        "plate_machine": machine,
        "plate_ocr_can_queue": can_queue and request.method == "GET",
        "plate_ocr_can_rescan": can_rescan,
        "plate_ocr_rescan_note": rescan_note,
        "review_plate_choice": choice,
    })


@app.route("/api/navigation-counts", methods=["GET"])
@auth.login_required
def api_navigation_counts():
    """Refresh account-scoped sidebar badges when a browser tab becomes active."""
    actor = auth.current_user()
    role = (actor or {}).get("role")
    counts = {"review_queue": 0, "motorcycle_detail_review": 0, "pickup_detail_review": 0}
    if role in ("admin", "enforcer"):
        scope = _account_video_scope(actor)
        counts["review_queue"] = int(db.count_review_pending(**scope))
        counts["motorcycle_detail_review"] = int(db.count_motorcycle_detail_pending(**scope))
        counts["pickup_detail_review"] = int(db.count_pickup_detail_pending(**scope))
    return jsonify({"success": True, "counts": counts})


@app.route("/api/review-queue/<int:review_id>/confirm", methods=["POST"])
@auth.login_required
def api_confirm_review(review_id: int):
    user = auth.current_user()
    review_row = db.get_review_item(review_id)
    if review_row is None or not _accessible_video_link(review_row.get("video_id"), user):
        return jsonify({"success": False, "error": "Review item not found."}), 404
    try:
        from core.case_review_service import CaseReviewError
        from core.review_decision_service import (
            DECISION_CONFIRM,
            LEGACY_CONFIRM_KEY,
            LEGACY_CONFIRM_REASON,
            ReviewDecisionConflict,
            ReviewDecisionError,
            apply_review_decision,
        )

        # Legacy confirm is confirm-proposed. The actor is the session user.
        result = apply_review_decision(
            db,
            review_id,
            user["id"],
            decision=DECISION_CONFIRM,
            reason=LEGACY_CONFIRM_REASON,
            idempotency_key=LEGACY_CONFIRM_KEY,
        )
        return jsonify({"success": True, **result})
    except TemporalEvidenceNotReady as exc:
        return jsonify({"success": False, "error": str(exc)}), 409
    except ReviewDecisionConflict as exc:
        return jsonify({"success": False, "error": str(exc)}), 409
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ReviewDecisionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except (CaseReviewError, ValueError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 404


@app.route("/api/review-queue/<int:review_id>/dismiss", methods=["POST"])
@auth.role_required("enforcer")
def api_dismiss_review(review_id: int):
    user = auth.current_user()
    review_row = db.get_review_item(review_id)
    if review_row is None or not _accessible_video_link(review_row.get("video_id"), user):
        return jsonify({"success": False, "error": "Review item not found."}), 404
    try:
        from core.case_review_service import CaseReviewError
        from core.review_decision_service import (
            DECISION_NO_VIOLATION,
            LEGACY_DISMISS_KEY,
            LEGACY_DISMISS_REASON,
            ReviewDecisionConflict,
            ReviewDecisionError,
            apply_review_decision,
        )

        # Legacy dismiss is no-violation. It does not invent a reviewer narrative.
        result = apply_review_decision(
            db,
            review_id,
            user["id"],
            decision=DECISION_NO_VIOLATION,
            reason=LEGACY_DISMISS_REASON,
            idempotency_key=LEGACY_DISMISS_KEY,
        )
        return jsonify({"success": True, **result})
    except ReviewDecisionConflict as exc:
        return jsonify({"success": False, "error": str(exc)}), 409
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ReviewDecisionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except (CaseReviewError, ValueError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 404


def _decision_to_ui(row: dict[str, Any]) -> dict[str, Any]:
    from core.review_decision_service import disposition_label

    decision = row.get("decision") or ""
    return {
        "id": row.get("id"),
        "review_id": row.get("review_id"),
        "decision": decision,
        "disposition_label": disposition_label(decision) if decision else "",
        "original_violation_type": row.get("original_violation_type"),
        "queue_violation_type": row.get("queue_violation_type"),
        "selected_canonical_rule": row.get("selected_canonical_rule"),
        "reason": row.get("reason"),
        "reviewer_user_id": row.get("reviewer_user_id"),
        "reviewer_username": row.get("reviewer_username"),
        "decided_at": row.get("decided_at"),
        "review_status": row.get("review_status"),
    }


@app.route("/api/review-queue/decisions", methods=["GET"])
@auth.role_required("enforcer")
def api_review_decisions():
    actor = auth.current_user()
    selected_uploader_id, error, status = _requested_uploader_id(
        request.args.get("uploader_id"), actor
    )
    if error:
        return jsonify({"success": False, "error": error}), status
    limit = min(50, max(1, _int_query_arg("limit", 20)))
    rows = db.list_recent_review_decisions(
        limit, **_account_video_scope(actor, uploader_id=selected_uploader_id)
    )
    return jsonify({
        "success": True,
        "decisions": [_decision_to_ui(row) for row in rows],
    })


@app.route("/api/review-queue/<int:review_id>/decision", methods=["POST"])
@auth.login_required
def api_review_decision(review_id: int):
    """Additive decision transport. Existing confirm and dismiss routes stay."""
    from core.case_review_service import CaseReviewError
    from core.review_decision_service import (
        ReviewDecisionConflict,
        ReviewDecisionError,
        apply_review_decision,
    )

    user = auth.current_user()
    review_row = db.get_review_item(review_id)
    if review_row is None or not _accessible_video_link(review_row.get("video_id"), user):
        return jsonify({"success": False, "error": "Review item not found."}), 404
    payload = request.get_json(silent=True) or {}
    if "reviewer_user_id" in payload or "reviewed_by" in payload:
        return jsonify({
            "success": False,
            "error": "Reviewer identity is taken from the authenticated session.",
        }), 400
    try:
        result = apply_review_decision(
            db,
            review_id,
            user["id"],
            decision=str(payload.get("decision") or ""),
            reason=str(payload.get("reason") or ""),
            selected_canonical_rule=payload.get("selected_canonical_rule"),
            idempotency_key=payload.get("idempotency_key"),
        )
        return jsonify({"success": True, **result})
    except TemporalEvidenceNotReady as exc:
        return jsonify({"success": False, "error": str(exc)}), 409
    except ReviewDecisionConflict as exc:
        return jsonify({"success": False, "error": str(exc)}), 409
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ReviewDecisionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except (CaseReviewError, ValueError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 404


@app.route("/api/review-queue/<int:review_id>/plate", methods=["POST"])
@auth.role_required("admin")
def api_verify_review_plate(review_id: int):
    """Save an explicit admin plate verification before case materialization."""
    user = auth.current_user()
    payload = request.get_json(silent=True) or {}
    if any(key in payload for key in ("reviewer_user_id", "verified_by", "ocr_raw", "machine_provenance")):
        return jsonify({"success": False, "error": "Reviewer and machine evidence are server-derived."}), 400
    if str(payload.get("plate_status") or "") != "verified_readable":
        return jsonify({"success": False, "error": "Only a complete human-verified plate can be saved here."}), 400
    try:
        from core.case_review_service import CaseReviewError, stage_review_plate_choice

        result = stage_review_plate_choice(
            db,
            review_id,
            user["id"],
            accepted_plate_text=payload.get("accepted_plate_text") or "",
            candidate_id=payload.get("candidate_id"),
        )
        return jsonify({"success": True, **result})
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except (CaseReviewError, ValueError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


# ---------------------------------------------------------------------------
# Motorcycle detail review (SEPARATE queue — no case-confirm action)
# ---------------------------------------------------------------------------
# This workspace records observations or dismisses a flag. It intentionally
# exposes no confirm / case-creation endpoint: the crop scan may supply evidence
# or a review flag, but it can never declare, confirm, or create a violation.


def _detail_scan_gate() -> dict[str, Any]:
    """Non-loading view of the designated detail checkpoint (validated at scan time)."""
    from core.motorcycle_detail_contract import SUPPORTED_DETAIL_CONTRACTS
    from core.motorcycle_detail_scan import designated_weights_path

    path = designated_weights_path()
    exists = bool(path and Path(path).is_file())
    supported = [
        {
            "version": spec.version,
            "model_kind": spec.model_kind,
            "identity_prefix": spec.identity_prefix,
            "classes": list(spec.classes),
        }
        for spec in SUPPORTED_DETAIL_CONTRACTS
    ]
    # ``contract`` stays the original three-class gate field. Both accepted
    # contracts are advertised on ``supported_contracts`` so older clients that
    # read ``gate.contract`` still see md-detail-3c-v1.
    return {
        "configured": bool(path),
        "path": path or None,
        "exists": exists,
        "contract": {
            "version": supported[0]["version"],
            "model_kind": supported[0]["model_kind"],
            "classes": supported[0]["classes"],
        },
        "supported_contracts": supported,
    }


def _detail_json(raw: Any, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return default


def _detail_stored_path(row: dict[str, Any], kind: str, index: int) -> str | None:
    """Resolve an evidence kind+index against the stored row (never the client)."""
    frames = _detail_json(row.get("frames_json"), [])
    frame = None
    if isinstance(frames, list):
        for entry in frames:
            if isinstance(entry, dict) and int(entry.get("index") or 0) == index:
                frame = entry
                break
    if kind in ("scene", "crop"):
        return (frame or {}).get(f"{kind}_path") or None
    if kind == "overlay":
        observations = _detail_json(row.get("observations_json"), {})
        entries = observations.get("frames") or [] if isinstance(observations, dict) else []
        for entry in entries:
            if isinstance(entry, dict) and int(entry.get("index") or 0) == index:
                return entry.get("overlay_path") or None
    return None


def _detail_frames_to_ui(row: dict[str, Any]) -> list[dict[str, Any]]:
    frames = _detail_json(row.get("frames_json"), [])
    observations = _detail_json(row.get("observations_json"), {})
    overlays: dict[int, Any] = {}
    if isinstance(observations, dict):
        for entry in observations.get("frames") or []:
            if isinstance(entry, dict):
                overlays[int(entry.get("index") or 0)] = entry.get("overlay_path")
    out: list[dict[str, Any]] = []
    for frame in list(frames)[:2]:
        if not isinstance(frame, dict):
            continue
        index = int(frame.get("index") or 1)
        out.append(
            {
                "index": index,
                "frame_number": frame.get("frame_number"),
                "timestamp_sec": frame.get("timestamp_sec"),
                "crop": frame.get("crop"),
                "score": frame.get("score"),
                "detection_bbox": frame.get("detection_bbox"),
                "rider_bbox": frame.get("rider_bbox"),
                "scan_scale_x": frame.get("scan_scale_x"),
                "scan_scale_y": frame.get("scan_scale_y"),
                "scene_url": (
                    url_for(
                        "api_motorcycle_detail_evidence",
                        candidate_id=row["id"],
                        kind="scene",
                        index=index,
                    )
                    if frame.get("scene_path")
                    else None
                ),
                "crop_url": (
                    url_for(
                        "api_motorcycle_detail_evidence",
                        candidate_id=row["id"],
                        kind="crop",
                        index=index,
                    )
                    if frame.get("crop_path")
                    else None
                ),
                "overlay_url": (
                    url_for(
                        "api_motorcycle_detail_evidence",
                        candidate_id=row["id"],
                        kind="overlay",
                        index=index,
                    )
                    if overlays.get(index)
                    else None
                ),
            }
        )
    return out

def _motorcycle_detail_can_confirm(
    row: dict[str, Any], linked_review: dict[str, Any] | None,
    current_run: dict[str, Any] | None = None,
) -> bool:
    if (not linked_review or linked_review.get("status") != "pending"
            or linked_review.get("violation_type") != "No Helmet"
            or row.get("scan_state") != "ready"
            or row.get("human_outcome") not in ("pending", "reviewed")
            or row.get("processing_run_id") is None):
        return False
    try:
        observations = _detail_json(row.get("observations_json"), {})
        association = _detail_json(row.get("association_json"), {})
        scan = observations.get("scan") or {}
        if scan.get("contract") != "md-detail-4c-v1":
            return False
        helmet = association.get("helmet") or {}
        if helmet.get("state") != "uncovered_head":
            return False
        frames = observations.get("frames") or []
        positives = [
            detection
            for frame in frames if isinstance(frame, dict)
            for detection in (frame.get("detections") or [])
            if isinstance(detection, dict)
            and detection.get("class_label") == "no_helmet"
            and not detection.get("evidence_limited")
        ]
        if len(positives) < 2:
            return False
        current = current_run
        if current is None:
            current = db.get_current_completed_result_run(int(row["video_id"]))
        return bool(current and int(current.get("id") or 0) == int(row["processing_run_id"]))
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def _motorcycle_saved_scene(row: dict[str, Any]) -> Path | None:
    """Find the private scene that matches the candidate's selected source frame."""
    frames = _detail_json(row.get("frames_json"), [])
    if not isinstance(frames, list):
        return None
    root = Path(config.BASE_DIR) / config.EVIDENCE_FOLDER / "detail"
    for frame in frames:
        if not isinstance(frame, dict) or frame.get("frame_number") != row.get("frame_number"):
            continue
        stored = frame.get("scene_path")
        if not isinstance(stored, str) or not stored:
            continue
        try:
            scene = resolve_under_roots(Path(config.BASE_DIR) / stored, [root])
            if scene.stat().st_size > 0:
                return scene
        except (MediaPathError, OSError, RuntimeError):
            continue
    return None


def _motorcycle_is_current_result(row: dict[str, Any]) -> bool:
    run = db.get_current_completed_result_run(row["video_id"]) if row.get("video_id") else None
    return bool(run and run["id"] == row.get("processing_run_id"))


def _motorcycle_promotion_clip(row: dict[str, Any], scene: Path) -> str | None:
    from core.temporal_evidence import save_source_evidence_clip

    video = _accessible_video(row["video_id"])
    source = _private_file_path((video or {}).get("filepath"), [config.UPLOAD_FOLDER])
    if source is None or not source.is_file():
        return None
    frame_number = int(row["frame_number"])
    destination = scene.with_name(
        f"review_clip_{row['processing_run_id']}_{row['id']}_f{frame_number}.mp4"
    )
    return save_source_evidence_clip(source, destination, frame_number)


def _motorcycle_detail_to_ui(
    row: dict[str, Any], videos: dict[int, dict], linked_reviews: list[dict[str, Any]] | None = None,
    current_run: dict[str, Any] | None = None,
) -> dict[str, Any]:
    observations = _detail_json(row.get("observations_json"), {})
    association = _detail_json(row.get("association_json"), {})
    uncertainty = _detail_json(row.get("uncertainty_json"), [])
    video_id = row.get("video_id")
    linked_reviews = linked_reviews or []
    linked_review = next((review for review in linked_reviews if review["status"] == "pending"), None)
    if linked_review is None and linked_reviews:
        linked_review = linked_reviews[0]
    no_helmet_review = next(
        (review for review in linked_reviews if review["violation_type"] == "No Helmet"), None
    )
    run = current_run
    if run is None and video_id and hasattr(db, "get_current_completed_result_run"):
        run = db.get_current_completed_result_run(int(video_id))
    annotated_url = (
        f"/api/videos/{video_id}/annotated/{row['processing_run_id']}"
        if run and row.get("processing_run_id")
        and int(run.get("id") or 0) == int(row["processing_run_id"])
        and run.get("annotated_video_ready")
        else None
    )
    can_review_saved_evidence = bool(
        run and run["id"] == row.get("processing_run_id")
        and (linked_review is None or linked_review.get("status") == "pending")
        and _motorcycle_saved_scene(row) is not None
    )
    return {
        "id": row["id"],
        "display_id": f"MD-{row['id']:05d}",
        "video_id": row.get("video_id"),
        "video_name": _source_label(row.get("video_id"), videos),
        "track_id": row.get("track_id"),
        "occurrence_index": row.get("occurrence_index"),
        "occurrence_key": row.get("occurrence_key"),
        "selector_version": row.get("selector_version"),
        "processing_run_id": row.get("processing_run_id"),
        "scan_state": row.get("scan_state"),
        "human_outcome": row.get("human_outcome"),
        "frame_number": row.get("frame_number"),
        "timestamp_sec": row.get("timestamp_sec"),
        "frame_score": row.get("frame_score"),
        "score_breakdown": _detail_json(row.get("score_breakdown_json"), {}),
        "detection_bbox": _detail_json(row.get("detection_bbox_json"), {}),
        "frames": _detail_frames_to_ui(row),
        "observations": observations if isinstance(observations, dict) else {},
        "association": association if isinstance(association, dict) else {},
        "uncertainty": uncertainty if isinstance(uncertainty, list) else [],
        "scan_model": row.get("scan_model"),
        "scan_class_map": _detail_json(row.get("scan_class_map_json"), []),
        "scan_attempts": row.get("scan_attempts"),
        "scan_error": row.get("scan_error"),
        "reviewer_notes": row.get("reviewer_notes"),
        "reviewed_at": row.get("reviewed_at"),
        "reviewer_name": row.get("reviewer_full_name") or row.get("reviewer_username"),
        "review_revision": motorcycle_detail_review_revision(row),
        "queued_at": row.get("created_at"),
        "source_video_url": f"/api/videos/{video_id}/media" if video_id in videos else None,
        "annotated_video_url": annotated_url,
        "linked_review_id": linked_review.get("id") if linked_review else None,
        "linked_review_status": linked_review.get("status") if linked_review else None,
        "can_review_saved_evidence": can_review_saved_evidence,
        "can_confirm": _motorcycle_detail_can_confirm(row, no_helmet_review, run),
        "case_action": "confirm_no_helmet" if _motorcycle_detail_can_confirm(row, no_helmet_review, run) else None,
    }


def _motorcycle_detail_page_context(rows: list[dict[str, Any]]) -> tuple[dict[int, list[dict]], dict[int, dict]]:
    candidate_ids = [int(row["id"]) for row in rows]
    review_links = db.list_motorcycle_detail_linked_reviews(candidate_ids)
    video_ids = sorted({int(row["video_id"]) for row in rows if row.get("video_id") is not None})
    current_runs = {
        video_id: db.get_current_completed_result_run(video_id)
        for video_id in video_ids
        if hasattr(db, "get_current_completed_result_run")
    }
    return review_links, current_runs


def _pickup_detail_to_ui(
    row: dict[str, Any], videos: dict[int, dict], handoff: dict[str, Any] | None
) -> dict[str, Any]:
    from core.pickup_review_handoff import SENDABLE_OUTCOMES

    frames = _detail_json(row.get("frames_json"), [])
    association = _detail_json(row.get("association_json"), {})
    video_id = row.get("video_id")
    out_frames = []
    for frame in frames[:2] if isinstance(frames, list) else []:
        if not isinstance(frame, dict):
            continue
        index = int(frame.get("index") or 1)
        out_frames.append({
            "index": index,
            "frame_number": frame.get("frame_number"),
            "timestamp_sec": frame.get("timestamp_sec"),
            "scene_url": f"/api/pickup-detail-review/{row['id']}/evidence/scene?index={index}",
            "crop_url": f"/api/pickup-detail-review/{row['id']}/evidence/crop?index={index}",
            "pickup_bbox": frame.get("pickup_bbox"),
            "person_bbox": frame.get("person_bbox"),
        })
    return {
        "id": int(row["id"]),
        "display_id": f"PU-{int(row['id']):05d}",
        "video_id": video_id,
        "video_name": _source_label(video_id, videos),
        "source_video_url": f"/api/videos/{video_id}/media" if video_id in videos else None,
        "pickup_track_id": row.get("pickup_track_id"),
        "person_track_id": row.get("person_track_id"),
        "occurrence_key": row.get("occurrence_key"),
        "processing_run_id": row.get("processing_run_id"),
        "frame_number": row.get("frame_number"),
        "timestamp_sec": row.get("timestamp_sec"),
        "episode_start_sec": row.get("episode_start_sec"),
        "frame_count": row.get("frame_count"),
        "human_outcome": row.get("human_outcome"),
        "sent_to_review": handoff,
        "can_send": (
            handoff is None and row.get("human_outcome") in SENDABLE_OUTCOMES
            and video_id in videos and row.get("processing_run_id") is not None
        ),
        "violation_review_url": url_for("review_queue", video_id=video_id) if video_id in videos else None,
        "association": association if isinstance(association, dict) else {},
        "frames": out_frames,
        "reviewer_notes": row.get("reviewer_notes"),
        "reviewed_at": row.get("reviewed_at"),
        "reviewer_name": row.get("reviewer_full_name") or row.get("reviewer_username"),
        "updated_at": row.get("updated_at"),
    }


@app.route("/pickup-detail-review")
@auth.role_required("enforcer")
def pickup_detail_review():
    actor = auth.current_user()
    selected_uploader_id, error, status = _requested_uploader_id(
        request.args.get("uploader_id"), actor
    )
    if error:
        return error, status
    scope = _account_video_scope(actor, uploader_id=selected_uploader_id)
    outcome = request.args.get("outcome", "pending")
    if outcome not in ("pending", "reviewed", "dismissed", "uncertain", "all"):
        return "Unknown pickup review outcome.", 400
    page = max(1, _int_query_arg("page", 1))
    per_page = min(100, max(1, _int_query_arg("per_page", 20)))
    rows, total = db.list_pickup_detail_candidates(
        human_outcome=None if outcome == "all" else outcome,
        page=page,
        per_page=per_page,
        **scope,
    )
    last_page = max(1, (total + per_page - 1) // per_page)
    if page > last_page:
        page = last_page
        rows, total = db.list_pickup_detail_candidates(
            human_outcome=None if outcome == "all" else outcome,
            page=page,
            per_page=per_page,
            **scope,
        )
    videos = _video_name_map(**scope)
    handoffs = db.list_pickup_detail_handoffs([row["id"] for row in rows])
    return render_template(
        "pickup_detail_review.html",
        pickup_items=[_pickup_detail_to_ui(row, videos, handoffs.get(row["id"])) for row in rows],
        pickup_total=total,
        pickup_page=page,
        pickup_per_page=per_page,
        pickup_outcome=outcome,
        pickup_pending=db.count_pickup_detail_pending(**scope),
        uploader_accounts=db.list_users() if _is_admin_actor(actor) else [],
        selected_uploader_id=selected_uploader_id,
    )


@app.route("/api/pickup-detail-review", methods=["GET"])
@auth.role_required("enforcer")
def api_pickup_detail_list():
    actor = auth.current_user()
    selected_uploader_id, error, status = _requested_uploader_id(
        request.args.get("uploader_id"), actor
    )
    if error:
        return jsonify({"success": False, "error": error}), status
    outcome = request.args.get("outcome", "pending")
    if outcome not in ("pending", "reviewed", "dismissed", "uncertain", "all"):
        return jsonify({"success": False, "error": "Unknown pickup review outcome."}), 400
    page = max(1, _int_query_arg("page", 1))
    per_page = min(100, max(1, _int_query_arg("per_page", 50)))
    scope = _account_video_scope(actor, uploader_id=selected_uploader_id)
    rows, total = db.list_pickup_detail_candidates(
        human_outcome=None if outcome == "all" else outcome,
        page=page,
        per_page=per_page,
        **scope,
    )
    videos = _video_name_map(**scope)
    handoffs = db.list_pickup_detail_handoffs([row["id"] for row in rows])
    return jsonify({
        "success": True,
        "items": [_pickup_detail_to_ui(row, videos, handoffs.get(row["id"])) for row in rows],
        "total": total,
        "page": page,
        "per_page": per_page,
        "pending": db.count_pickup_detail_pending(**scope),
    })


@app.route("/api/pickup-detail-review/<int:candidate_id>/evidence/<kind>")
@auth.role_required("enforcer")
def api_pickup_detail_evidence(candidate_id: int, kind: str):
    if kind not in ("scene", "crop"):
        return jsonify({"success": False, "error": "Evidence not found."}), 404
    row = db.get_pickup_detail_candidate(candidate_id)
    if row is None or not _accessible_video_link(row.get("video_id")):
        return jsonify({"success": False, "error": "Evidence not found."}), 404
    try:
        index = int(request.args.get("index", "1"))
    except ValueError:
        return jsonify({"success": False, "error": "Evidence not found."}), 404
    frames = _detail_json(row.get("frames_json"), [])
    frame = next((item for item in frames if isinstance(item, dict) and int(item.get("index") or 0) == index), None) if isinstance(frames, list) else None
    stored = (frame or {}).get(f"{kind}_path")
    if not stored:
        return jsonify({"success": False, "error": "Evidence not found."}), 404
    path = Path(str(stored))
    if not path.is_absolute():
        path = Path(config.BASE_DIR) / path
    root = (Path(config.EVIDENCE_FOLDER) / "pickup_detail").resolve()
    try:
        path = path.resolve()
        path.relative_to(root)
    except (OSError, ValueError):
        return jsonify({"success": False, "error": "Evidence not found."}), 404
    if not path.is_file():
        return jsonify({"success": False, "error": "Evidence not found."}), 404
    return _evidence_media_response(str(path))


@app.route("/api/pickup-detail-review/<int:candidate_id>/send", methods=["POST"])
@auth.role_required("enforcer")
def api_send_pickup_to_review(candidate_id: int):
    from core.pickup_review_handoff import PickupHandoffConflict, PickupHandoffNotFound, send_pickup_to_review
    from core.plate_runtime import queue_detail_review_ocr

    origin = request.headers.get("Origin")
    if (origin is not None and origin != request.host_url.rstrip("/")) or request.headers.get("Sec-Fetch-Site") == "cross-site":
        return jsonify({"success": False, "error": "Send pickup evidence from the Pickup Review page."}), 403
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or payload.get("approved") is not True:
        return jsonify({"success": False, "error": "Approve sending this lead to Violation Review."}), 400
    expected_outcome = payload.get("expected_outcome")
    expected_run_id = payload.get("expected_processing_run_id")
    if not isinstance(expected_outcome, str) or type(expected_run_id) is not int or expected_run_id < 1:
        return jsonify({"success": False, "error": "Reload this lead before sending it."}), 400
    notes = payload.get("notes")
    if notes is not None and (not isinstance(notes, str) or len(notes.strip()) > 2000):
        return jsonify({"success": False, "error": "Reviewer notes must be at most 2000 characters."}), 400
    try:
        result = send_pickup_to_review(
            db, candidate_id, int(auth.current_user()["id"]),
            expected_outcome=expected_outcome, expected_processing_run_id=expected_run_id, notes=notes,
        )
    except PickupHandoffNotFound as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except PickupHandoffConflict as exc:
        return jsonify({"success": False, "error": str(exc)}), 409
    if result["review_status"] == "pending":
        queue_detail_review_ocr(db, result["review_id"], db.get_pickup_detail_candidate(candidate_id), kind="pickup")
    return jsonify({"success": True, **result}), 200 if result["idempotent"] else 201


@app.delete("/api/pickup-detail-review/<int:candidate_id>")
@auth.role_required("admin")
def api_delete_pickup_detail(candidate_id: int):
    origin = request.headers.get("Origin")
    if (origin is not None and origin != request.host_url.rstrip("/")) or request.headers.get("Sec-Fetch-Site") == "cross-site":
        return jsonify({"success": False, "error": "Delete pickup leads from the Pickup Review page."}), 403
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or payload.get("confirm_id") != f"PU-{candidate_id:05d}":
        return jsonify({"success": False, "error": "Type the exact pickup lead ID to confirm deletion."}), 400
    expected_outcome = payload.get("expected_outcome")
    expected_run = payload.get("expected_processing_run_id")
    if (
        expected_outcome not in ("pending", "reviewed", "dismissed", "uncertain")
        or "expected_processing_run_id" not in payload
        or (expected_run is not None and (type(expected_run) is not int or expected_run < 1))
    ):
        return jsonify({"success": False, "error": "Reload this lead before deleting it."}), 400
    result = db.delete_pickup_detail_candidate(
        candidate_id, actor_user_id=auth.current_user()["id"],
        expected_outcome=expected_outcome, expected_processing_run_id=expected_run,
    )
    if result == "missing":
        return jsonify({"success": False, "error": "Pickup lead not found."}), 404
    if result == "stale":
        return jsonify({"success": False, "error": "This lead changed. Reload it before deleting."}), 409
    return jsonify({"success": True})


@app.route("/api/pickup-detail-review/<int:candidate_id>/outcome", methods=["POST"])
@auth.role_required("enforcer")
def api_pickup_detail_outcome(candidate_id: int):
    row = db.get_pickup_detail_candidate(candidate_id, include_deleted=False)
    if row is None or not _accessible_video_link(row.get("video_id")):
        return jsonify({"success": False, "error": "Pickup candidate not found."}), 404
    payload = request.get_json(silent=True) or {}
    outcome = str(payload.get("outcome") or "").strip().lower()
    notes = payload.get("notes")
    expected = payload.get("expected_outcome", row.get("human_outcome"))
    if outcome not in ("reviewed", "uncertain", "dismissed"):
        return jsonify({"success": False, "error": "Outcome must be reviewed, uncertain, or dismissed."}), 400
    if expected not in ("pending", "reviewed", "uncertain", "dismissed"):
        return jsonify({"success": False, "error": "Invalid expected outcome."}), 400
    if notes is not None and (not isinstance(notes, str) or len(notes.strip()) > 2000):
        return jsonify({"success": False, "error": "Reviewer notes must be at most 2000 characters."}), 400
    saved = db.record_pickup_detail_review(
        candidate_id=candidate_id,
        outcome=outcome,
        reviewed_by=int(auth.current_user()["id"]),
        notes=notes,
        expected_outcome=expected,
    )
    if not saved:
        return jsonify({"success": False, "error": "This lead changed; reload it before deciding."}), 409
    updated = db.get_pickup_detail_candidate(candidate_id) or {}
    return jsonify({
        "success": True,
        "id": candidate_id,
        "outcome": updated.get("human_outcome"),
        "reviewed_at": updated.get("reviewed_at"),
        "reviewer_name": updated.get("reviewer_full_name") or updated.get("reviewer_username"),
        "reviewer_notes": updated.get("reviewer_notes"),
    })


@app.route("/motorcycle-detail-review")
@auth.role_required("enforcer")
def motorcycle_detail_review():
    actor = auth.current_user()
    selected_uploader_id, error, status = _requested_uploader_id(request.args.get("uploader_id"), actor)
    if error:
        return error, status
    scope = _account_video_scope(actor, uploader_id=selected_uploader_id)
    videos = _video_name_map(**scope)
    page = max(1, _int_query_arg("page", 1))
    per_page = min(100, max(1, _int_query_arg("per_page", 50)))
    outcome = request.args.get("outcome", "pending")
    if outcome not in ("pending", "reviewed", "dismissed", "uncertain", "all"):
        outcome = "pending"
    rows, total = db.list_motorcycle_detail_candidates(
        human_outcome=None if outcome == "all" else outcome,
        page=page,
        per_page=per_page,
        **scope,
    )
    last_page = max(1, (total + per_page - 1) // per_page)
    if page > last_page:
        page = last_page
        rows, total = db.list_motorcycle_detail_candidates(
            human_outcome=None if outcome == "all" else outcome,
            page=page,
            per_page=per_page,
            **scope,
        )
    review_links, current_runs = _motorcycle_detail_page_context(rows)
    return render_template(
        "motorcycle_detail_review.html",
        detail_items=[
            _motorcycle_detail_to_ui(r, videos, review_links.get(r["id"]), current_runs.get(r.get("video_id")))
            for r in rows
        ],
        detail_total=total,
        detail_page=page,
        detail_per_page=per_page,
        detail_outcome=outcome,
        detail_counts=db.count_motorcycle_detail_by_state(**scope),
        detail_gate=_detail_scan_gate(),
        uploader_accounts=db.list_users() if _is_admin_actor(actor) else [],
        selected_uploader_id=selected_uploader_id,
    )


@app.route("/api/motorcycle-detail-review", methods=["GET"])
@auth.role_required("enforcer")
def api_motorcycle_detail_list():
    actor = auth.current_user()
    selected_uploader_id, error, status = _requested_uploader_id(request.args.get("uploader_id"), actor)
    if error:
        return jsonify({"success": False, "error": error}), status
    scope = _account_video_scope(actor, uploader_id=selected_uploader_id)
    page = max(1, _int_query_arg("page", 1))
    per_page = min(100, max(1, _int_query_arg("per_page", 50)))
    scan_state = request.args.get("scan_state") or None
    outcome = request.args.get("outcome") or None
    if outcome == "all":
        outcome = None
    if scan_state is not None and scan_state not in ("queued", "scanning", "ready", "failed"):
        return jsonify({"success": False, "error": "Unknown scan state."}), 400
    if outcome is not None and outcome not in ("pending", "reviewed", "dismissed", "uncertain"):
        return jsonify({"success": False, "error": "Unknown outcome."}), 400
    videos = _video_name_map(**scope)
    rows, total = db.list_motorcycle_detail_candidates(
        scan_state=scan_state, human_outcome=outcome, page=page, per_page=per_page, **scope
    )
    review_links, current_runs = _motorcycle_detail_page_context(rows)
    return jsonify(
        {
            "success": True,
            "items": [
                _motorcycle_detail_to_ui(r, videos, review_links.get(r["id"]), current_runs.get(r.get("video_id")))
                for r in rows
            ],
            "total": total,
            "page": page,
            "per_page": per_page,
            "counts": db.count_motorcycle_detail_by_state(**scope),
            "gate": _detail_scan_gate(),
        }
    )


@app.route("/api/motorcycle-detail-review/<int:candidate_id>", methods=["GET"])
@auth.role_required("enforcer")
def api_motorcycle_detail_candidate(candidate_id: int):
    row = db.get_motorcycle_detail_candidate(candidate_id)
    if row is None or not _accessible_video_link(row.get("video_id")):
        return jsonify({"success": False, "error": "Detail candidate not found."}), 404
    videos = _video_name_map(**_account_video_scope())
    current_run = (
        db.get_current_completed_result_run(int(row["video_id"]))
        if row.get("video_id") and hasattr(db, "get_current_completed_result_run")
        else None
    )
    return jsonify({
        "success": True,
        "item": _motorcycle_detail_to_ui(
            row, videos, db.list_motorcycle_detail_linked_reviews([candidate_id]).get(candidate_id), current_run
        ),
    })


@app.route("/api/motorcycle-detail-review/<int:candidate_id>/evidence/<kind>")
@auth.role_required("enforcer")
def api_motorcycle_detail_evidence(candidate_id: int, kind: str):
    if kind not in ("scene", "crop", "overlay"):
        return jsonify({"success": False, "error": "Evidence not found."}), 404
    row = db.get_motorcycle_detail_candidate(candidate_id)
    if row is None or not _accessible_video_link(row.get("video_id")):
        return jsonify({"success": False, "error": "Evidence not found."}), 404
    try:
        index = int(request.args.get("index", "1"))
    except ValueError:
        return jsonify({"success": False, "error": "Evidence not found."}), 404
    stored = _detail_stored_path(row, kind, index)
    if not stored:
        return jsonify({"success": False, "error": "Evidence not found."}), 404
    return _evidence_media_response(stored)


@app.route("/api/motorcycle-detail-review/<int:candidate_id>/outcome", methods=["POST"])
@auth.role_required("enforcer")
def api_motorcycle_detail_outcome(candidate_id: int):
    """Record a human outcome. There is intentionally no confirm transition."""
    payload = request.get_json(silent=True) or {}
    outcome = str(payload.get("outcome") or "").strip().lower()
    notes = payload.get("notes")
    expected_outcome = payload.get("expected_outcome")
    expected_revision = payload.get("expected_revision")
    if outcome not in ("reviewed", "dismissed", "uncertain"):
        return jsonify(
            {
                "success": False,
                "error": "Outcome must be reviewed, dismissed, or uncertain.",
            }
        ), 400
    if expected_outcome is not None and expected_outcome not in ("pending", "reviewed", "dismissed", "uncertain"):
        return jsonify({"success": False, "error": "Invalid expected outcome."}), 400
    if expected_revision is not None and (
        not isinstance(expected_revision, str)
        or len(expected_revision) != 64
        or any(char not in "0123456789abcdef" for char in expected_revision)
    ):
        return jsonify({"success": False, "error": "Invalid review revision."}), 400
    candidate = db.get_motorcycle_detail_candidate(candidate_id)
    if candidate is None or not _accessible_video_link(candidate.get("video_id")):
        return jsonify({"success": False, "error": "Detail candidate not found."}), 404
    try:
        saved_snapshot = db.record_motorcycle_detail_review(
            candidate_id=candidate_id,
            outcome=outcome,
            reviewed_by=auth.current_user()["id"],
            notes=notes if isinstance(notes, str) else None,
            expected_outcome=expected_outcome,
            expected_revision=expected_revision,
            return_snapshot=True,
        )
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    if saved_snapshot is False:
        return jsonify({
            "success": False,
            "error": "This observation was updated by another reviewer. Reload it before making another change.",
        }), 409
    # Keep every response field on the snapshot returned before the write lock
    # was released; a later review may already have superseded it.
    updated = saved_snapshot if isinstance(saved_snapshot, dict) else {}
    return jsonify({
        "success": True,
        "id": candidate_id,
        "outcome": updated.get("human_outcome", outcome),
        "reviewed_at": updated.get("reviewed_at"),
        "reviewer_name": updated.get("reviewer_full_name") or updated.get("reviewer_username"),
        "reviewer_notes": updated.get("reviewer_notes"),
        "review_revision": motorcycle_detail_review_revision(updated),
    })


@app.route("/api/motorcycle-detail-review/<int:candidate_id>/confirm-no-helmet", methods=["POST"])
@auth.role_required("enforcer")
def api_motorcycle_detail_confirm_no_helmet(candidate_id: int):
    """Create a No Helmet case only after an explicit human evidence decision."""
    from core.case_review_service import CaseReviewError
    from core.plate_runtime import queue_detail_review_ocr
    from core.review_decision_service import (
        DECISION_CONFIRM, ReviewDecisionConflict, ReviewDecisionError, apply_review_decision,
    )

    row = db.get_motorcycle_detail_candidate(candidate_id)
    if row is None or not _accessible_video_link(row.get("video_id")):
        return jsonify({"success": False, "error": "Detail candidate not found."}), 404
    linked_reviews = db.list_motorcycle_detail_linked_reviews([candidate_id]).get(candidate_id, [])
    linked = next(
        (review for review in linked_reviews if review["violation_type"] == "No Helmet"),
        linked_reviews[0] if linked_reviews else None,
    )
    payload = request.get_json(silent=True) or {}
    reason = payload.get("reason")
    if payload.get("human_confirmed") is not True:
        return jsonify({"success": False, "error": "Explicitly confirm that the reviewed video evidence shows a No Helmet violation."}), 400
    if not isinstance(reason, str) or not reason.strip() or len(reason.strip()) > 2000:
        return jsonify({"success": False, "error": "Enter a reviewer reason (up to 2000 characters) before confirming this case."}), 400
    if row.get("scan_state") != "ready" or row.get("human_outcome") != "reviewed":
        return jsonify({"success": False, "error": "Record the observation as reviewed and wait for its evidence scan before creating a case."}), 409
    reviewer_id = int(auth.current_user()["id"])
    if not db.can_confirm_case(reviewer_id):
        return jsonify({"success": False, "error": "Your account does not have case-confirmation authority."}), 403
    if linked is None:
        # A human reviewer may confirm directly from the candidate's stored
        # source-frame evidence. The model's helmet label/association is not
        # treated as proof; the explicit human decision and reason are saved
        # by the ordinary review-decision service below.
        frames = _detail_json(row.get("frames_json"), [])
        evidence_path = None
        if isinstance(frames, list):
            for frame in frames:
                if isinstance(frame, dict) and frame.get("scene_path"):
                    evidence_path = str(frame["scene_path"])
                    break
        if (not evidence_path or row.get("video_id") is None
                or row.get("processing_run_id") is None):
            return jsonify({"success": False, "error": "This candidate has no stored source-frame evidence. Reprocess or choose a candidate with evidence before confirming."}), 409
        try:
            score = float(row.get("frame_score") or 0.5)
        except (TypeError, ValueError):
            score = 0.5
        score = min(1.0, max(0.0, score))
        marker = f"[motorcycle_detail_candidate:{int(candidate_id)}]"
        try:
            review_id = db.insert_review_queue(
                video_id=int(row["video_id"]),
                track_id=int(row["track_id"]),
                violation_type="No Helmet",
                confidence=score,
                frame_number=int(row.get("frame_number") or 0),
                timestamp_sec=float(row.get("timestamp_sec") or 0.0),
                evidence_path=evidence_path,
                reason_log=f"{marker} [human_confirmed_motorcycle_detail] Reviewer-confirmed from stored source-frame evidence.",
                vehicle_class="motorcycle",
                processing_run_id=int(row["processing_run_id"]) if row.get("processing_run_id") is not None else None,
            )
            linked = db.get_review_item(review_id)
        except (KeyError, TypeError, ValueError) as exc:
            return jsonify({"success": False, "error": f"Could not create the linked review record: {exc}"}), 409
    if not linked or linked.get("status") != "pending":
        return jsonify({"success": False, "error": "The linked review item is no longer pending."}), 409
    if linked.get("violation_type") != "No Helmet":
        return jsonify({"success": False, "error": "Resolve the linked proposal in Violation Review."}), 409
    try:
        result = apply_review_decision(
            db,
            int(linked["id"]),
            reviewer_id,
            decision=DECISION_CONFIRM,
            reason=reason,
            idempotency_key=f"motorcycle-detail:{candidate_id}:confirm-no-helmet",
        )
        queue_detail_review_ocr(db, linked["id"], row, kind="motorcycle")
        return jsonify({"success": True, "review_id": linked["id"], **result})
    except TemporalEvidenceNotReady as exc:
        return jsonify({"success": False, "error": str(exc)}), 409
    except ReviewDecisionConflict as exc:
        return jsonify({"success": False, "error": str(exc)}), 409
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ReviewDecisionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except (CaseReviewError, ValueError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 404


@app.route("/api/motorcycle-detail-review/<int:candidate_id>/decision", methods=["POST"])
@auth.role_required("enforcer")
def api_motorcycle_detail_decision(candidate_id: int):
    """Record a human-selected motorcycle disposition through the review queue."""
    from core.case_review_service import CaseReviewError
    from core.plate_runtime import queue_detail_review_ocr
    from core.detection_config import (
        VIOLATION_NO_HELMET,
        VIOLATION_NO_SIDE_MIRROR,
        VIOLATION_SUBSTANDARD_HELMET,
    )
    from core.review_decision_service import (
        DECISION_CONFIRM,
        DECISION_CORRECT,
        DECISION_NO_VIOLATION,
        ReviewDecisionConflict,
        ReviewDecisionError,
        apply_review_decision,
    )

    choices = {
        "no_helmet": ("No Helmet", VIOLATION_NO_HELMET),
        "no_side_mirror": ("No Side Mirror", VIOLATION_NO_SIDE_MIRROR),
        "nut_shell_helmet": ("Substandard / Nut-Shell Helmet", VIOLATION_SUBSTANDARD_HELMET),
        "no_violation": ("No Violation", None),
    }
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"success": False, "error": "Choose an outcome and explicitly confirm the evidence decision."}), 400
    submitted = payload.get("choices", [str(payload.get("choice") or "").strip()])
    if (not isinstance(submitted, list) or not submitted or len(submitted) > len(choices)
            or any(not isinstance(choice, str) or choice not in choices for choice in submitted)
            or payload.get("human_confirmed") is not True):
        return jsonify({"success": False, "error": "Choose an outcome and explicitly confirm the evidence decision."}), 400
    selected_choices = list(dict.fromkeys(submitted))
    if "no_violation" in selected_choices and len(selected_choices) > 1:
        return jsonify({"success": False, "error": "Choose No Violation by itself."}), 400
    expected_outcome = payload.get("expected_outcome")
    expected_revision = payload.get("expected_revision")
    if expected_outcome not in ("pending", "reviewed", "dismissed", "uncertain"):
        return jsonify({"success": False, "error": "Reload the candidate before recording a decision."}), 400
    if (not isinstance(expected_revision, str) or len(expected_revision) != 64
            or any(char not in "0123456789abcdef" for char in expected_revision)):
        return jsonify({"success": False, "error": "Reload the candidate before recording a decision."}), 400

    row = db.get_motorcycle_detail_candidate(candidate_id)
    if row is None or not _accessible_video_link(row.get("video_id")):
        return jsonify({"success": False, "error": "Detail candidate not found."}), 404
    reviewer_id = int(auth.current_user()["id"])
    choice = selected_choices[0]
    label = ", ".join(choices[key][0] for key in selected_choices)
    selected_rules = [choices[key][1] for key in selected_choices if choices[key][1] is not None]
    selected_rule = choices[choice][1]
    send_to_review = payload.get("send_to_review") is True
    if len(selected_choices) > 1 and not send_to_review:
        return jsonify({"success": False, "error": "Send multiple proposed violations to Violation Review."}), 400
    review_saved_evidence = send_to_review or selected_rule is None
    if not review_saved_evidence and row.get("scan_state") != "ready":
        return jsonify({"success": False, "error": "Wait for the evidence scan before confirming a case."}), 409
    if review_saved_evidence:
        origin = request.headers.get("Origin")
        if (origin is not None and origin != request.host_url.rstrip("/")) or request.headers.get("Sec-Fetch-Site") == "cross-site":
            return jsonify({"success": False, "error": "Send motorcycle evidence from Motorcycle Detail Review."}), 403
    if send_to_review and selected_rule is None:
        return jsonify({"success": False, "error": "Choose a proposed violation to send to Violation Review."}), 400
    if selected_rule is not None and not db.can_confirm_case(reviewer_id):
        return jsonify({"success": False, "error": "Your account does not have case-confirmation authority."}), 403
    note = "Reviewer selected: " + label
    frames = _detail_json(row.get("frames_json"), [])
    evidence_path = next((frame.get("scene_path") for frame in frames
                          if isinstance(frame, dict) and frame.get("scene_path")), None) if isinstance(frames, list) else None
    clip_path = None
    if (send_to_review and row.get("human_outcome") == expected_outcome
            and motorcycle_detail_review_revision(row) == expected_revision
            and _motorcycle_is_current_result(row)):
        scene = _motorcycle_saved_scene(row)
        if scene is not None:
            # Decode/encode before taking the review write lock.
            clip_path = _motorcycle_promotion_clip(row, scene)
    try:
        # Candidate outcome, linked queue item, and final case/no-case decision
        # share the SQLite write transaction; a failed decision rolls back all
        # three so the UI cannot say "reviewed" without recording the choice.
        with db.review_write_transaction():
            if review_saved_evidence:
                if not _motorcycle_is_current_result(row):
                    raise ReviewDecisionConflict("This observation needs evidence from the current completed run.")
                evidence_path = _motorcycle_saved_scene(row)
                if evidence_path is None:
                    raise ReviewDecisionConflict("The saved source frame for this observation is unavailable.")
            snapshot = db.record_motorcycle_detail_review(
                candidate_id=candidate_id,
                outcome="reviewed",
                reviewed_by=reviewer_id,
                notes=note,
                expected_outcome=expected_outcome,
                expected_revision=expected_revision,
                return_snapshot=True,
            )
            if snapshot is False:
                raise ReviewDecisionConflict("This observation changed in another review. Reload it before deciding.")
            linked_reviews = db.list_motorcycle_detail_linked_reviews([candidate_id]).get(candidate_id, [])
            if linked_reviews and all(review["status"] != "pending" for review in linked_reviews):
                raise ReviewDecisionConflict("The linked reviews are already closed.")
            by_rule = {}
            for linked in linked_reviews:
                by_rule.setdefault(linked["violation_type"], linked)
            targets = []
            insert_rules = []
            if send_to_review:
                insert_rules = selected_rules
            elif not linked_reviews:
                insert_rules = [VIOLATION_NO_HELMET]
            elif selected_rule is None:
                targets = linked_reviews
            else:
                targets = [by_rule.get(selected_rule, linked_reviews[0])]

            for rule in insert_rules:
                if rule in by_rule:
                    linked = by_rule[rule]
                    if clip_path and not (linked["evidence_clip_path"] or linked["evidence_sequence_dir"]):
                        db.update_review_temporal_evidence(
                            linked["id"], evidence_clip_path=clip_path, only_if_unfinalized=True,
                        )
                    targets.append(linked)
                    continue
                if not evidence_path or row.get("video_id") is None or row.get("processing_run_id") is None:
                    raise ReviewDecisionConflict("This candidate has no stored source-frame evidence.")
                score = min(1.0, max(0.0, float(row.get("frame_score") or 0.5)))
                review_id = db.insert_review_queue(
                    video_id=int(row["video_id"]),
                    track_id=int(row["track_id"]),
                    violation_type=rule,
                    confidence=score,
                    frame_number=int(row.get("frame_number") or 0),
                    timestamp_sec=float(row.get("timestamp_sec") or 0.0),
                    evidence_path=str(evidence_path),
                    evidence_clip_path=clip_path,
                    reason_log=f"[motorcycle_detail_candidate:{candidate_id}] [human_review_choice] Candidate evidence submitted for explicit human classification.",
                    vehicle_class="motorcycle",
                    processing_run_id=int(row["processing_run_id"]),
                )
                targets.append(db.get_review_item(review_id))
            if any(not linked or linked["status"] != "pending" for linked in targets):
                raise ReviewDecisionConflict("At least one linked review is already closed. Check Violation Review.")

            result = {}
            if not send_to_review:
                revision = motorcycle_detail_review_revision(snapshot)
                for linked in targets:
                    decision = DECISION_NO_VIOLATION if selected_rule is None else (
                        DECISION_CONFIRM if selected_rule == linked["violation_type"] else DECISION_CORRECT
                    )
                    result = apply_review_decision(
                        db, int(linked["id"]), reviewer_id, decision=decision,
                        reason=f"Motorcycle Detail Review: reviewer inspected the evidence and selected {label}.",
                        selected_canonical_rule=selected_rule if decision == DECISION_CORRECT else None,
                        idempotency_key=f"motorcycle-detail:{candidate_id}:{revision}:{choice}",
                    )
        review_ids = [linked["id"] for linked in targets]
        if selected_rule is not None:
            for review_id in review_ids:
                queue_detail_review_ocr(db, review_id, row, kind="motorcycle")
        if send_to_review:
            return jsonify({
                "success": True, "review_id": review_ids[0], "review_ids": review_ids,
                "review_status": "pending",
                "review_url": url_for("review_queue", video_id=row["video_id"]),
                "proposed_rule": targets[0]["violation_type"], "proposed_rules": selected_rules,
                "creates_case": False,
            })
        return jsonify({"success": True, "choice": choice, "label": label,
                        **result, "review_id": review_ids[0], "review_ids": review_ids})
    except TemporalEvidenceNotReady as exc:
        return jsonify({"success": False, "error": str(exc)}), 409
    except ReviewDecisionConflict as exc:
        return jsonify({"success": False, "error": str(exc)}), 409
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ReviewDecisionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except (CaseReviewError, ValueError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 404


@app.route("/api/motorcycle-detail-review/scan-now", methods=["POST"])
@auth.role_required("enforcer")
def api_motorcycle_detail_scan_now():
    """Run exactly one bounded scan batch while the GPU reservation is free.

    ``_detail_gpu_idle()`` is a cheap pre-filter for the common case; the
    shared reservation inside ``run_once`` is authoritative, so a live camera
    frame or a queued video job that starts in between produces 409 (the
    waiting time is bounded, so the request cannot block a worker thread).
    """
    if not _detail_gpu_idle():
        return jsonify(
            {"success": False, "error": "Video processing is using the GPU slot."}
        ), 409
    # One-shot batch on a throwaway scanner: no extra thread competes with the
    # background worker (claims are atomic, but one inference slot is enough).
    scanner = MotorcycleDetailScanner(
        idle_check=_detail_gpu_idle,
        gpu_slot=_gpu_slot,
        slot_owner=f"detail-scan-manual:{id(request)}",
        gpu_wait_sec=DETAIL_SCAN_MANUAL_GPU_WAIT_SEC,
    )
    try:
        report = scanner.run_once()
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("manual detail scan batch failed")
        return jsonify({"success": False, "error": str(exc)}), 500
    if report.get("skipped") == "gpu_slot_busy":
        return jsonify(
            {
                "success": False,
                "error": "GPU is busy with another inference pass; try again shortly.",
                "report": report,
                "gate": _detail_scan_gate(),
            }
        ), 409
    return jsonify({"success": True, "report": report, "gate": _detail_scan_gate()})

@app.route("/api/cases/<int:violation_id>", methods=["GET"])
@auth.login_required
def api_get_case(violation_id: int):
    actor = auth.current_user()
    row = db.get_violation(violation_id)
    if row is None or not _accessible_video_link(row.get("video_id"), actor):
        return jsonify({"success": False, "error": "Case not found."}), 404
    videos = _video_name_map(**_account_video_scope(actor))
    ui = _violation_to_ui(row, videos)
    ui["case_actions"] = _case_actions_for_user(auth.current_user())
    ui["policy_records"] = db.get_case_policy_records(violation_id)
    ui["plate_verification"] = db.get_plate_verification(violation_id)
    ui["actions"] = db.get_case_actions(violation_id)
    from core.recurrence_policy import (
        evaluate_recurrence_eligibility,
        load_active_recurrence_policy_context,
        summarize_recurrence,
    )

    policy_ctx = load_active_recurrence_policy_context(db)
    evaluation = evaluate_recurrence_eligibility(
        db,
        violation_id=violation_id,
        lookback_days=policy_ctx["lookback_days"],
        policy_version_id=policy_ctx["policy_version_id"],
        lookback_policy_active=policy_ctx["lookback_policy_active"],
    )
    ui["recurrence"] = summarize_recurrence(evaluation)
    return jsonify({"success": True, "case": ui})


def _case_access_or_404(violation_id: int, actor: dict[str, Any] | None = None):
    row = db.get_violation(violation_id)
    if row is None or not _accessible_video_link(row.get("video_id"), actor):
        return None
    return row


@app.route("/api/cases/<int:violation_id>/plate", methods=["POST"])
@auth.role_required("admin")
def api_verify_plate(violation_id: int):
    case_row = db.get_violation(violation_id)
    if case_row is None or not _accessible_video_link(case_row.get("video_id")):
        return jsonify({"success": False, "error": "Case not found."}), 404
    user = auth.current_user()
    payload = request.get_json(silent=True) or {}
    # Never trust client-supplied reviewer id or verification flag.
    try:
        from core.case_review_service import CaseReviewError, verify_plate_identity
        from core.plate_review import PlateReviewError, manifest_provenance_for_verification, resolve_candidate

        # A machine candidate id is a lookup key only. OCR text, crop reference,
        # and provenance come from the server-owned manifest for THIS case, so a
        # spoofed candidate id or a cross-case reference cannot contribute text.
        candidate_id = payload.get("candidate_id")
        machine_provenance = None
        # Machine metadata is accepted only after resolving candidate_id below;
        # client supplied OCR/provenance fields are never authority.
        ocr_raw = None
        ocr_confidence = None
        evidence_crop_ref = None
        candidate_reference = None
        if candidate_id:
            resolved = resolve_candidate(
                db,
                violation_id,
                str(candidate_id),
                review_id=payload.get("review_id"),
            )
            ocr_raw = resolved.get("ocr_raw")
            ocr_confidence = resolved.get("ocr_scalar_score")
            crop_ref = resolved.get("plate_crop_ref") or {}
            evidence_crop_ref = crop_ref.get("stored_path") or evidence_crop_ref
            candidate_reference = f"{resolved.get('attempt_id')}:{resolved.get('candidate_id')}"
            machine_provenance = manifest_provenance_for_verification(resolved)

        result = verify_plate_identity(
            db,
            violation_id,
            user["id"],
            plate_status=str(payload.get("plate_status") or ""),
            accepted_plate_text=payload.get("accepted_plate_text"),
            candidate_ocr_raw=ocr_raw,
            candidate_reference=candidate_reference,
            evidence_crop_ref=evidence_crop_ref,
            ocr_confidence=ocr_confidence,
            review_id=payload.get("review_id"),
            machine_provenance=machine_provenance,
        )
        return jsonify({"success": True, **result})
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except PlateReviewError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except (CaseReviewError, ValueError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.route("/api/cases/<int:violation_id>/event-time", methods=["POST"])
@auth.login_required
def api_confirm_event_time(violation_id: int):
    user = auth.current_user()
    case_row = db.get_violation(violation_id)
    if case_row is None or not _accessible_video_link(case_row.get("video_id"), user):
        return jsonify({"success": False, "error": "Case not found."}), 404
    payload = request.get_json(silent=True) or {}
    try:
        from core.case_review_service import CaseReviewError, persist_event_time_review

        result = persist_event_time_review(
            db,
            violation_id,
            user["id"],
            user_entry_raw=payload.get("event_time") or payload.get("user_entry_raw"),
            user_entry_timezone=payload.get("timezone"),
            correction_raw=payload.get("correction"),
            video_relative_sec=payload.get("video_relative_sec"),
        )
        return jsonify({"success": True, **result})
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except (CaseReviewError, ValueError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.route("/api/cases/<int:violation_id>/confirm-case", methods=["POST"])
@auth.login_required
def api_confirm_case(violation_id: int):
    user = auth.current_user()
    case_row = db.get_violation(violation_id)
    if case_row is None or not _accessible_video_link(case_row.get("video_id"), user):
        return jsonify({"success": False, "error": "Case not found."}), 404
    try:
        ok = db.confirm_case(violation_id, user["id"])
        return jsonify({"success": True, "case_confirmed": ok})
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.route("/api/cases/<int:violation_id>/dismiss", methods=["POST"])
@auth.login_required
def api_dismiss_case(violation_id: int):
    user = auth.current_user()
    case_row = db.get_violation(violation_id)
    if case_row is None or not _accessible_video_link(case_row.get("video_id"), user):
        return jsonify({"success": False, "error": "Case not found."}), 404
    payload = request.get_json(silent=True) or {}
    try:
        db.dismiss_violation_case(violation_id, int(user["id"]), payload.get("reason") or "")
        return jsonify({"success": True, "status": "dismissed"})
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.route("/api/cases/<int:violation_id>/notice-printed", methods=["POST"])
@auth.login_required
def api_notice_printed(violation_id: int):
    user = auth.current_user()
    case_row = db.get_violation(violation_id)
    if case_row is None or not _accessible_video_link(case_row.get("video_id"), user):
        return jsonify({"success": False, "error": "Case not found."}), 404
    payload = request.get_json(silent=True) or {}
    try:
        ok = db.confirm_notice_printed(
            violation_id,
            user["id"],
            document_reference=payload.get("document_reference"),
        )
        return jsonify({"success": True, "notice_printed": ok})
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.route("/api/cases/notice-printed/batch", methods=["POST"])
@auth.login_required
def api_notice_printed_batch():
    user = auth.current_user()
    payload = request.get_json(silent=True) or {}
    membership = payload.get("violation_ids") or []
    if not isinstance(membership, list) or not membership:
        return jsonify({"success": False, "error": "violation_ids required"}), 400
    actor = auth.current_user()
    for value in membership:
        try:
            row = db.get_violation(int(value))
        except (TypeError, ValueError):
            row = None
        if row is None or not _accessible_video_link(row.get("video_id"), actor):
            return jsonify({"success": False, "error": "Case not found."}), 404
    result = db.record_print_batch(
        [int(v) for v in membership],
        user["id"],
        document_reference=payload.get("document_reference"),
    )
    return jsonify({"success": result["all_succeeded"], **result})


@app.route("/api/cases/<int:violation_id>/printable", methods=["GET"])
@auth.role_required("enforcer")
def api_printable_record(violation_id: int):
    """Return a printable review/citation record. Preview does not attest printing."""
    actor = auth.current_user()
    row = db.get_violation(violation_id)
    if row is None or not _accessible_video_link(row.get("video_id"), actor):
        return jsonify({"success": False, "error": "Case not found."}), 404
    videos = _video_name_map(**_account_video_scope(actor))
    ui = _violation_to_ui(row, videos)
    document_kind = "official_notice_draft" if ui["printable_as_official"] else "review_material"
    return jsonify(
        {
            "success": True,
            "document_kind": document_kind,
            "notice_printed": ui["notice_printed"],
            "attestation_required": True,
            "preview_is_not_printed": True,
            "record": ui,
        }
    )


@app.route("/api/policy/versions", methods=["GET"])
@auth.login_required
def api_list_policy_versions():
    active = db.get_active_legal_policy_version()
    return jsonify(
        {
            "success": True,
            "active": active,
            "offense_suggestions_enabled": db.offense_suggestions_enabled_for_active_policy(),
        }
    )


@app.route("/api/policy/versions", methods=["POST"])
@auth.login_required
def api_propose_policy_version():
    user = auth.current_user()
    payload = request.get_json(silent=True) or {}
    version = str(payload.get("version") or "").strip()
    if not version:
        return jsonify({"success": False, "error": "version required"}), 400
    try:
        vid = db.propose_legal_policy_version(
            version=version,
            created_by=user["id"],
            lookback_days=int(payload.get("lookback_days") or 365),
            schedule_json=payload.get("schedule_json") or {},
            detail_json=payload.get("detail_json") or {
                "offense_suggestions_enabled": False,
            },
        )
        return jsonify({"success": True, "policy_version_id": vid})
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.route("/api/policy/versions/<int:version_id>/approve", methods=["POST"])
@auth.login_required
def api_approve_policy_version(version_id: int):
    user = auth.current_user()
    try:
        db.approve_legal_policy_version(version_id, approved_by=user["id"])
        return jsonify({"success": True})
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.route("/api/policy/versions/<int:version_id>/reject", methods=["POST"])
@auth.login_required
def api_reject_policy_version(version_id: int):
    user = auth.current_user()
    payload = request.get_json(silent=True) or {}
    try:
        # Rejection uses propose authority or approve grant; enforce active user.
        if not (db.can_propose_policy(user["id"]) or db.can_approve_policy(user["id"])):
            raise PermissionError("Lacks policy rejection authority")
        db.reject_legal_policy_version(
            version_id, user["id"], reason=payload.get("reason")
        )
        return jsonify({"success": True})
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


# ---------------------------------------------------------------------------
# Report APIs
# ---------------------------------------------------------------------------

@app.route("/api/reports/video-groups", methods=["GET"])
@auth.role_required("enforcer")
def api_report_video_groups():
    actor = auth.current_user()
    selected_uploader_id, error, status = _requested_uploader_id(
        request.args.get("uploader_id"), actor
    )
    if error:
        return jsonify({"success": False, "error": error}), status

    filters: dict[str, Any] = {}
    source_type = request.args.get("source_type", "").strip()
    if source_type:
        if source_type not in ("video", "live"):
            return jsonify({"success": False, "error": "Invalid report source type."}), 400
        filters["source_type"] = source_type
    violation_type = request.args.get("violation_type", "").strip()
    if violation_type:
        if violation_type not in CANONICAL_VIOLATIONS:
            return jsonify({"success": False, "error": "Invalid violation type filter."}), 400
        filters["violation_type"] = violation_type
    selected_status = request.args.get("status", "").strip()
    if selected_status:
        if selected_status not in STATUSES:
            return jsonify({"success": False, "error": "Invalid status filter."}), 400
        filters["status"] = selected_status
    for key in ("date_from", "date_to"):
        value = request.args.get(key, "").strip()
        if value:
            try:
                date.fromisoformat(value)
            except ValueError:
                return jsonify({"success": False, "error": f"Invalid {key} date."}), 400
            filters[key] = value

    groups = db.report_videos_with_cases(
        filters,
        owner_user_id=(actor["id"] if actor.get("role") != "admin" else None),
        uploader_id=selected_uploader_id,
    )
    for group in groups:
        group["violation_types"] = [
            value for value in str(group.get("violation_types") or "").split(",") if value
        ]
    return jsonify({"success": True, "groups": groups, "total": len(groups)})


@app.route("/api/reports/preview", methods=["GET"])
@auth.role_required("enforcer")
def api_report_video_preview():
    source_type = request.args.get("source_type", "video").strip() or "video"
    if source_type not in ("video", "live"):
        return jsonify({"success": False, "error": "Invalid report source type."}), 400
    raw_video_id = request.args.get("video_id", "")
    try:
        video_id = None if source_type == "live" else int(raw_video_id)
        page = int(request.args.get("page", "1"))
        per_page = int(request.args.get("per_page", "25"))
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "Invalid video or pagination value."}), 400
    if (video_id is not None and video_id <= 0) or page < 1 or not 1 <= per_page <= 100:
        return jsonify({"success": False, "error": "Invalid video or pagination value."}), 400

    selected_uploader_id, error, status = _requested_uploader_id(
        request.args.get("uploader_id")
    )
    if error:
        return jsonify({"success": False, "error": error}), status

    filters: dict[str, Any] = {}
    filters["source_type"] = source_type
    violation_type = request.args.get("violation_type", "").strip()
    if violation_type:
        if violation_type not in CANONICAL_VIOLATIONS:
            return jsonify({"success": False, "error": "Invalid violation type filter."}), 400
        filters["violation_type"] = violation_type
    selected_status = request.args.get("status", "").strip()
    if selected_status:
        if selected_status not in STATUSES:
            return jsonify({"success": False, "error": "Invalid status filter."}), 400
        filters["status"] = selected_status
    for key in ("date_from", "date_to"):
        value = request.args.get(key, "").strip()
        if value:
            try:
                date.fromisoformat(value)
            except ValueError:
                return jsonify({"success": False, "error": f"Invalid {key} date."}), 400
            filters[key] = value

    actor = auth.current_user()
    preview_kwargs = {
        "page": page,
        "per_page": per_page,
        "owner_user_id": (actor["id"] if actor.get("role") != "admin" else None),
        "uploader_id": selected_uploader_id,
    }
    preview = (
        reports_core.preview_live(filters, **preview_kwargs)
        if source_type == "live"
        else reports_core.preview_video(video_id, filters, **preview_kwargs)
    )
    if preview is None:
        # A missing video and another account's video have the same response.
        return jsonify({"success": False, "error": "Video not found."}), 404
    return jsonify({"success": True, **preview})


@app.route("/api/reports", methods=["GET"])
@auth.role_required("enforcer")
def api_list_reports():
    actor = auth.current_user()
    visibility = request.args.get("visibility", "all")
    if visibility not in {"all", "mine"}:
        return jsonify({"success": False, "error": "Invalid report history filter."}), 400
    rows = db.list_reports(generated_by=actor["id"]) if visibility == "mine" else db.list_reports()
    return jsonify({"success": True, "reports": [_report_to_ui(r) for r in rows]})


@app.route("/api/reports", methods=["POST"])
@auth.role_required("enforcer")
def api_generate_report():
    payload = request.get_json(silent=True) or {}
    report_format = (payload.get("format") or "pdf").lower()
    filters = {
        key: payload.get(key)
        for key in ("date_from", "date_to", "violation_type", "status", "video_id", "source_type")
        if payload.get(key)
    }
    user = auth.current_user()
    selected_uploader_id = None
    if user.get("role") == "admin":
        selected_uploader_id, error, status = _requested_uploader_id(
            payload.get("uploader_id"), user
        )
        if error:
            return jsonify({"success": False, "error": error}), status
    else:
        # Source ownership is always session-derived, never accepted from filters.
        selected_uploader_id = None
    try:
        row = reports_core.generate_report(
            report_format=report_format,
            filters=filters,
            title=(payload.get("title") or "").strip() or None,
            generated_by=user["id"],
            owner_user_id=(user["id"] if user.get("role") != "admin" else None),
            uploader_id=selected_uploader_id,
        )
    except reports_core.ReportTooLargeError as exc:
        return jsonify({
            "success": False,
            "error": str(exc),
            "total_cases": exc.total_cases,
            "max_rows": reports_core._MAX_ROWS,
        }), 413
    except reports_core.ReportLogoError as exc:
        return jsonify({"success": False, "error": str(exc)}), 503
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    return jsonify({"success": True, "report": _report_to_ui(row)})


@app.route("/api/reports/<int:report_id>/download", methods=["GET"])
@auth.role_required("enforcer")
def api_download_report(report_id: int):
    row = db.get_report(report_id)
    if row is None:
        return jsonify({"success": False, "error": "Report not found."}), 404
    roots = [config.REPORTS_FOLDER, Path(config.BASE_DIR) / "static" / "reports"]
    file_path = _private_file_path(row.get("file_path"), roots)
    if file_path is None:
        return jsonify({"success": False, "error": "Report file is missing."}), 404
    allowed_roots = [
        Path(root).resolve() if Path(root).is_absolute() else (Path(config.BASE_DIR) / root).resolve()
        for root in roots
    ]
    return safe_media_response(
        file_path,
        roots=allowed_roots,
        request=request,
        download_name=file_path.name,
        as_attachment=True,
    )


# ---------------------------------------------------------------------------
# Settings + user management APIs (admin)
# ---------------------------------------------------------------------------

@app.route("/api/settings", methods=["GET"])
@auth.role_required("admin")
def api_get_settings():
    from core.video_processor import load_rule_parameters

    return jsonify(
        {
            "success": True,
            "settings": load_rule_parameters(),
            "processing_limits": db.get_processing_limits(),
            "upload_limit_mb": effective_upload_limit_mb(),
            "upload_ceiling_mb": config.MAX_UPLOAD_MB,
            "enabled_violations": list(load_enabled_violations()),
            "violation_catalog": violation_catalog_for_ui(),
            "violation_groups": violation_groups_for_ui(),
        }
    )


@app.route("/api/settings", methods=["POST"])
@auth.role_required("admin")
def api_save_settings():
    from core.detection_config import DEFAULT_RULE_PARAMETERS
    from core.rule_parameter_validation import (
        RuleParameterValidationError,
        validate_processing_limits,
        validate_rule_parameters,
    )

    payload = request.get_json(silent=True) or {}
    raw_values = {key: payload[key] for key in DEFAULT_RULE_PARAMETERS if key in payload}
    try:
        values = validate_rule_parameters(raw_values) if raw_values else {}
        processing_limits = validate_processing_limits(
            payload,
            current=db.get_processing_limits(),
        )
        if UPLOAD_LIMIT_KEY in payload:
            values[UPLOAD_LIMIT_KEY] = parse_upload_limit(payload[UPLOAD_LIMIT_KEY])
    except (RuleParameterValidationError, UploadError) as exc:
        # Atomic rejection: do not write partial parameter updates.
        return jsonify({"success": False, "error": str(exc)}), 400

    if "enabled_violations" in payload:
        raw = payload.get("enabled_violations")
        if not isinstance(raw, list):
            return jsonify({"success": False, "error": "enabled_violations must be a list."}), 400
        try:
            enabled = save_enabled_violations(raw)
        except ViolationConfigError as exc:
            return jsonify({"success": False, "error": str(exc)}), 400
    else:
        enabled = load_enabled_violations()

    if not values and not processing_limits and "enabled_violations" not in payload:
        return jsonify({"success": False, "error": "No recognized settings provided."}), 400
    settings_to_save = {**values, **processing_limits}
    if settings_to_save:
        db.set_settings(settings_to_save)
    return jsonify(
        {
            "success": True,
            "message": "Settings saved.",
            "enabled_violations": list(enabled),
            "settings": settings_to_save,
            "processing_limits": db.get_processing_limits(),
            "upload_limit_mb": effective_upload_limit_mb(),
        }
    )


@app.route("/api/users", methods=["GET"])
@auth.role_required("admin")
def api_list_users():
    return jsonify({"success": True, "users": [_user_to_ui(u) for u in db.list_users()]})


@app.route("/api/users", methods=["POST"])
@auth.role_required("admin")
def api_create_user():
    payload = request.get_json(silent=True) or {}
    username = (payload.get("username") or "").strip()
    password = payload.get("password") or ""
    role = payload.get("role") or "enforcer"
    is_active = payload.get("is_active", True)
    if not username or not password:
        return jsonify({"success": False, "error": "Username and password are required."}), 400
    if not isinstance(is_active, bool):
        return jsonify({"success": False, "error": "is_active must be true or false."}), 400
    if role not in auth.ROLES:
        return jsonify({"success": False, "error": f"Role must be one of: {', '.join(auth.ROLES)}."}), 400
    if db.get_user_by_username(username):
        return jsonify({"success": False, "error": "Username already exists."}), 400
    try:
        user_id = db.create_user(
            username,
            auth.hash_password(password),
            role=role,
            full_name=(payload.get("full_name") or "").strip() or None,
            is_active=is_active,
        )
    except sqlite3.IntegrityError:
        # The preflight lookup improves the common message, while the unique
        # constraint remains authoritative for simultaneous account requests.
        return jsonify({"success": False, "error": "Username already exists."}), 400
    return jsonify({"success": True, "user": _user_to_ui(db.get_user(user_id))})


@app.route("/api/users/<int:user_id>", methods=["PUT"])
@auth.role_required("admin")
def api_update_user(user_id: int):
    if db.get_user(user_id) is None:
        return jsonify({"success": False, "error": "User not found."}), 404
    payload = request.get_json(silent=True) or {}
    role = payload.get("role")
    if role is not None and role not in auth.ROLES:
        return jsonify({"success": False, "error": f"Role must be one of: {', '.join(auth.ROLES)}."}), 400
    password = payload.get("password")
    db.update_user(
        user_id,
        full_name=payload.get("full_name"),
        role=role,
        password_hash=auth.hash_password(password) if password else None,
        is_active=payload.get("is_active"),
    )
    return jsonify({"success": True, "user": _user_to_ui(db.get_user(user_id))})


@app.route("/api/users/<int:user_id>/access", methods=["GET"])
@auth.role_required("admin")
def api_user_access(user_id: int):
    user = db.get_user(user_id)
    if user is None:
        return jsonify({"success": False, "error": "User not found."}), 404
    return jsonify({"success": True, "access": _user_access_to_ui(user)})


@app.route("/api/users/<int:user_id>/access", methods=["PUT"])
@auth.role_required("admin")
def api_update_user_access(user_id: int):
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or set(payload) - {"grants", "revokes"}:
        return jsonify({"success": False, "error": "Expected only grants and revokes."}), 400
    grants = payload.get("grants", [])
    revokes = payload.get("revokes", [])
    if not isinstance(grants, list) or not isinstance(revokes, list) or not (grants or revokes):
        return jsonify({"success": False, "error": "Provide a non-empty grants or revokes list."}), 400
    actor = auth.current_user()
    try:
        db.update_user_policy_permissions(
            user_id,
            actor["id"],
            grants=grants,
            revokes=revokes,
        )
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    user = db.get_user(user_id)
    if user is None:
        return jsonify({"success": False, "error": "User not found."}), 404
    return jsonify({"success": True, "access": _user_access_to_ui(user)})


# ---------------------------------------------------------------------------
# Camera (RTSP live stream) APIs
# ---------------------------------------------------------------------------

@app.route("/api/cameras", methods=["GET"])
@auth.login_required
def api_list_cameras():
    include_url = _is_admin_actor()
    cameras = [
        {**_camera_to_ui(c, include_connection_url=include_url),
         "stream_status": _camera_status_to_ui(c["id"])}
        for c in db.list_cameras()
    ]
    return jsonify({"success": True, "cameras": cameras})


@app.route("/api/cameras", methods=["POST"])
@auth.role_required("admin")
def api_create_camera():
    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "").strip()
    rtsp_url = (payload.get("rtsp_url") or "").strip()
    if not name or not rtsp_url:
        return jsonify({"success": False, "error": "Camera name and RTSP URL are required."}), 400
    try:
        zones_json = dumps_zones(payload.get("zones_json") or {})
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    camera_id = db.create_camera(
        name=name,
        rtsp_url=rtsp_url,
        location=(payload.get("location") or "").strip() or None,
        zones_json=zones_json,
    )
    return jsonify({"success": True, "camera": _camera_to_ui(db.get_camera(camera_id), include_connection_url=True)})


@app.route("/api/cameras/<int:camera_id>", methods=["PUT"])
@auth.role_required("admin")
def api_update_camera(camera_id: int):
    current_camera = db.get_camera(camera_id)
    if current_camera is None:
        return jsonify({"success": False, "error": "Camera not found."}), 404
    payload = request.get_json(silent=True) or {}
    expected_scene = None
    if "expected_zones_json" in payload:
        try:
            expected_scene = dumps_zones(payload.get("expected_zones_json") or {})
        except ValueError as exc:
            return jsonify({"success": False, "error": str(exc)}), 400
    zones_json = None
    if "zones_json" in payload:
        try:
            zones_json = dumps_zones(payload.get("zones_json") or {})
        except ValueError as exc:
            return jsonify({"success": False, "error": str(exc)}), 400
    updated = db.update_camera(
        camera_id,
        name=payload.get("name"),
        location=payload.get("location"),
        rtsp_url=payload.get("rtsp_url"),
        zones_json=zones_json,
        is_active=payload.get("is_active"),
        expected_zones_json=expected_scene,
    )
    if not updated:
        if db.get_camera(camera_id) is None:
            return jsonify({"success": False, "error": "Camera not found."}), 404
        return jsonify({"success": False, "error": "Camera scene changed since this editor opened. Reload it and review the current scene before saving."}), 409
    stream_manager.restart(camera_id)  # active workers pick up the new configuration
    return jsonify({"success": True, "camera": _camera_to_ui(db.get_camera(camera_id), include_connection_url=True)})


@app.route("/api/cameras/<int:camera_id>", methods=["DELETE"])
@auth.role_required("admin")
def api_delete_camera(camera_id: int):
    if db.get_camera(camera_id) is None:
        return jsonify({"success": False, "error": "Camera not found."}), 404
    stream_manager.stop(camera_id)
    db.delete_camera(camera_id)
    return jsonify({"success": True})


@app.route("/api/cameras/<int:camera_id>/stream")
@auth.login_required
def api_camera_stream(camera_id: int):
    try:
        worker = stream_manager.start(camera_id)
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    return Response(
        mjpeg_generator(worker),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/cameras/<int:camera_id>/stream-status")
@auth.login_required
def api_camera_stream_status(camera_id: int):
    status = _camera_status_to_ui(camera_id)
    return jsonify({"success": True, **status})


@app.route("/api/cameras/<int:camera_id>/annotation-frame")
@auth.login_required
def api_camera_annotation_frame(camera_id: int):
    if db.get_camera(camera_id) is None:
        return jsonify({"success": False, "error": "Camera not found."}), 404
    worker = stream_manager.get(camera_id)
    frame = worker.latest_raw_jpeg() if worker else None
    if frame is None:
        return jsonify({"success": False, "error": "Start the camera and wait for a frame."}), 409
    return Response(frame, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.route("/api/cameras/<int:camera_id>/stop", methods=["POST"])
@auth.role_required("enforcer")
def api_camera_stop(camera_id: int):
    stream_manager.stop(camera_id)
    return jsonify({"success": True})


if __name__ == "__main__":
    is_development = os.environ.get("TAVIDM_ENV", "development").strip().lower() == "development"
    debug_enabled = is_development and os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(debug=debug_enabled, port=5000)
