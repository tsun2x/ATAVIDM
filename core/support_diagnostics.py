"""Small, privacy-conscious support export; no request data or free-text logs."""
import json
import logging
import re
import sqlite3
from collections import deque
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from database.sqlite_adapter import get_db_path

logger = logging.getLogger(__name__)
_CCTV_LIMIT = 240
_CCTV_EVENTS = frozenset({
    "started", "connected", "disconnected", "reconnected", "sample",
    "detector_error", "open_failed", "worker_error", "stopped",
})
_CCTV_COUNTS = ("decoded_frames", "inferred_frames", "published_frames", "gpu_skipped_frames")
_CCTV_AGES = ("last_decoded_age_sec", "last_inferred_age_sec", "last_published_age_sec")

_events = deque(maxlen=500)
_lock = Lock()

# Endpoint names are code-defined, never user-supplied paths or query strings.
_TRACKED = frozenset({
    "api_upload_video", "api_save_annotation", "api_process_video",
    "api_process_bulk", "api_cancel_processing",
    "api_confirm_review", "api_review_decision", "api_confirm_case",
    "api_camera_stream", "api_camera_stream_status", "api_camera_stop",
    "reports", "api_report_video_preview", "review_queue", "pickup_detail_review",
    "api_pickup_detail_list", "motorcycle_detail_review",
    "api_motorcycle_detail_list", "api_motorcycle_detail_scan_now",
})


def record_request(endpoint, status, view_args=None):
    if endpoint not in _TRACKED:
        return
    event = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "action": endpoint, "http_status": int(status)}
    camera_id = (view_args or {}).get("camera_id")
    if type(camera_id) is int and camera_id > 0:
        event["camera_id"] = camera_id
    video_id = (view_args or {}).get("video_id")
    if isinstance(video_id, int) and not isinstance(video_id, bool) and video_id > 0:
        event["video_id"] = video_id
    review_id = (view_args or {}).get("review_id")
    if isinstance(review_id, int) and not isinstance(review_id, bool) and review_id > 0:
        event["review_id"] = review_id
    with _lock:
        _events.append(event)


def recent_activity():
    with _lock:
        return list(_events)


def _cctv_path():
    db_path = Path(get_db_path())
    return db_path.with_name(db_path.name + ".cctv-diagnostics.db")


def record_cctv_activity(camera_id, session_id, event, activity):
    if type(camera_id) is not int or camera_id <= 0:
        return
    if event not in _CCTV_EVENTS or not re.fullmatch(r"[0-9a-f]{32}", session_id):
        return
    record = {
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "camera_id": camera_id,
        "session_id": session_id,
        "event": event,
    }
    for key in _CCTV_COUNTS:
        value = activity.get(key)
        if type(value) is int and 0 <= value:
            record[key] = value
    for key in _CCTV_AGES:
        value = activity.get(key)
        if type(value) in (float, int) and 0 <= value <= 10**9:
            record[key] = value
    try:
        path = _cctv_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        # Keep camera diagnostics in an independent journal so support writes
        # do not contend with review and rule writes in the application DB.
        with closing(sqlite3.connect(path, timeout=0.25)) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)"
            )
            latest = conn.execute(
                "INSERT INTO events(payload) VALUES (?)", (json.dumps(record),)
            ).lastrowid
            conn.execute("DELETE FROM events WHERE id <= ?", (latest - _CCTV_LIMIT,))
    except (OSError, sqlite3.Error):
        logger.warning("Could not save CCTV support diagnostics")


def recent_cctv_activity():
    path = _cctv_path()
    if not path.is_file():
        return []
    try:
        with closing(sqlite3.connect(path, timeout=0.25)) as conn:
            rows = conn.execute(
                "SELECT payload FROM events ORDER BY id DESC LIMIT ?", (_CCTV_LIMIT,)
            ).fetchall()
        return [json.loads(row[0]) for row in reversed(rows)]
    except (OSError, sqlite3.Error, ValueError):
        logger.warning("Could not read CCTV support diagnostics")
        return []
