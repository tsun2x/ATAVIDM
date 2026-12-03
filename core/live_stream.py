"""Live CCTV (RTSP) stream processing (manuscript Ch1 Scope, Ch3 Data Source).

Each active camera runs one background worker: RTSP capture -> YOLOv8m +
ByteTrack -> rule engine -> evidence + review queue, and keeps the latest
annotated frame available as JPEG for the Live Monitor MJPEG feed.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from typing import Any

import cv2

logger = logging.getLogger(__name__)

from core.detection_config import (
    VIOLATION_NO_SIDE_MIRROR,
    VIOLATION_TRUCK_BAN,
    confidence_band,
)
from core import support_diagnostics
from core.detector import Detector, DetectorError, enforce_object_class_contract
from core.evidence import save_evidence_snapshot, save_vehicle_crop
from core.frame_annotate import TrajectoryOverlay, annotate_frame
from core.gpu_inference_slot import PRIORITY_LIVE_FRAME, gpu_inference_slot
from core.model_capability import extract_model_class_names
from core.scene_annotation import load_scene_annotation
from core.temporal_evidence import EVIDENCE_POST_SEC, EVIDENCE_PRE_SEC, TemporalEvidenceBuffer
from core.tracker import TrackState
from core.motorcycle_detail import MotorcycleDetailCollector
from core.pickup_detail_review import PickupDetailCollector
from core.pickup_person_scan import PickupPersonCropScanner
from core.video_processor import (
    _apply_finalized_episode,
    _detail_collection_enabled,
    _pickup_detail_collection_enabled,
    _pickup_person_scan_enabled,
    load_rule_parameters,
)
from core.violation_config import load_enabled_violations
from core.violation_engine import RuleDiagnostics, RuleEngineState, evaluate_detection_rules
from database import db


_LIVE_EVIDENCE_FPS = 5
_SUPPORT_SAMPLE_INTERVAL_SEC = 120


def _open_camera_capture(url: str) -> cv2.VideoCapture:
    if not url.lower().startswith(("rtsp://", "rtsps://")):
        return cv2.VideoCapture(url)
    # Open/read timeouts are open-only properties on the FFmpeg backend.
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
    ])


def _live_evidence_buffer(camera_id: int, session_id: str) -> TemporalEvidenceBuffer:
    return TemporalEvidenceBuffer(
        source_key=f"camera_{camera_id}", run_id=session_id, fps=_LIVE_EVIDENCE_FPS,
        max_frames=int(EVIDENCE_PRE_SEC * _LIVE_EVIDENCE_FPS) + 2, live_capture=True,
    )


def _finalize_live_evidence(
    buffer: TemporalEvidenceBuffer, timestamp_sec: float, *, closing: bool = False,
) -> None:
    try:
        episodes = buffer.finalize_all(timestamp_sec) if closing else buffer.finalize_due(timestamp_sec)
        for episode in episodes:
            _apply_finalized_episode(episode)
    except Exception:
        logger.exception("Could not finalize CCTV evidence for %s", buffer.source_key)
        try:
            buffer.abort()
        except OSError:
            logger.exception("Could not clean up unfinished CCTV evidence for %s", buffer.source_key)


def live_capability_diagnostics(capabilities: dict[str, Any]) -> list[str]:
    """Visible fail-closed prerequisites for live-only time/evidence gates."""
    notes = []
    for rule in (VIOLATION_TRUCK_BAN, VIOLATION_NO_SIDE_MIRROR):
        capability = capabilities.get(rule)
        if capability is not None and not capability.automatic_evaluation and capability.notes:
            notes.append(capability.notes)
    return notes


def live_review_evidence_fields(event: Any) -> dict[str, Any]:
    """Keep live review confidence fields aligned with uploaded-video events."""
    return {
        "detection_confidence": event.detection_confidence,
        "violation_confidence": event.violation_confidence,
        "evidence_sufficiency": event.evidence_sufficiency,
        "contributing_factors_json": json.dumps(event.contributing_factors),
        "unavailable_factors_json": json.dumps(list(event.unavailable_factors)),
    }


def _consume_live_diagnostics(
    target: list[str], seen: set[str], state: RuleEngineState, revision: int
) -> int:
    new_notes, revision = state.diagnostics.since(revision)
    for note in live_capability_diagnostics(state.capability) + new_notes:
        if note in seen:
            continue
        seen.add(note)
        target.append(note)
        if len(target) > RuleDiagnostics.MAX_ITEMS:
            seen.discard(target.pop(0))
    return revision


class LiveStreamWorker(threading.Thread):
    def __init__(self, camera: dict[str, Any]) -> None:
        super().__init__(daemon=True, name=f"camera-{camera['id']}")
        self.camera = camera
        self.evidence_source_key = f"camera_{camera['id']}_run_{uuid.uuid4().hex[:12]}"
        self.scene_document = load_scene_annotation(camera.get("zones_json"))
        self.rule_scene = self.scene_document.to_rule_context()
        self.zones = dict(self.rule_scene.legacy_zones)
        try:
            self.trajectory_overlay = TrajectoryOverlay(trace_length=30)
        except Exception:
            logger.exception(
                "camera %s trajectory overlay unavailable; continuing without track trails",
                camera.get("id"),
            )
            self.trajectory_overlay = None
        self._stop_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._latest_raw_jpeg: bytes | None = None
        self._last_decoded_at: float | None = None
        self._last_inferred_at: float | None = None
        self._last_published_at: float | None = None
        self._decoded_frames = 0
        self._inferred_frames = 0
        self._published_frames = 0
        self._gpu_skipped_frames = 0
        self._support_session_id = uuid.uuid4().hex
        self.status = "starting"
        self.error: str | None = None
        self.diagnostics: list[str] = []
        self._diagnostic_seen: set[str] = set()

    def stop(self) -> None:
        self._stop_event.set()

    @property
    def stop_requested(self) -> bool:
        return self._stop_event.is_set()

    def latest_jpeg(self) -> bytes | None:
        with self._frame_lock:
            return self._latest_jpeg

    def latest_raw_jpeg(self) -> bytes | None:
        with self._frame_lock:
            return self._latest_raw_jpeg

    def _annotate(self, frame: Any, tracked: list[dict[str, Any]]) -> Any:
        try:
            return annotate_frame(
                frame,
                tracked,
                scene=self.scene_document,
                trajectory_overlay=self.trajectory_overlay,
            )
        except Exception:
            if self.trajectory_overlay is None:
                raise
            logger.exception(
                "camera %s trajectory overlay failed; retrying without track trails",
                self.camera.get("id"),
            )
            self.trajectory_overlay = None
            return annotate_frame(frame, tracked, scene=self.scene_document)

    def _publish(self, frame: Any) -> None:
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self._frame_lock:
                self._latest_jpeg = buffer.tobytes()
                self._last_published_at = time.monotonic()
                self._published_frames += 1

    def frame_activity(self) -> dict[str, float | int | None]:
        """Ages use the worker's monotonic clock and count only newly published images."""
        with self._frame_lock:
            now = time.monotonic()
            def age(timestamp: float | None) -> float | None:
                return None if timestamp is None else round(now - timestamp, 2)

            return {
                "last_decoded_age_sec": age(self._last_decoded_at),
                "last_inferred_age_sec": age(self._last_inferred_at),
                "last_published_age_sec": age(self._last_published_at),
                "decoded_frames": self._decoded_frames,
                "inferred_frames": self._inferred_frames,
                "published_frames": self._published_frames,
                "gpu_skipped_frames": self._gpu_skipped_frames,
            }

    def _record_support_activity(self, event: str) -> None:
        support_diagnostics.record_cctv_activity(
            self.camera["id"], self._support_session_id, event, self.frame_activity()
        )

    def run(self) -> None:
        self._record_support_activity("started")
        try:
            self._run_stream()
        except Exception:
            self._record_support_activity("worker_error")
            raise
        else:
            if self.status == "stopped":
                self._record_support_activity("stopped")

    def _run_stream(self) -> None:  # noqa: C901 — single sequential pipeline loop
        params = load_rule_parameters()
        enabled_violations = load_enabled_violations()
        try:
            detector = Detector()
            detector.load()
        except DetectorError as exc:
            self.status = "error"
            self.error = str(exc)
            self._record_support_activity("detector_error")
            return

        # Class-roster contract before the capture loop: a 15-class
        # object-roster checkpoint must expose the exact declared ID->name order.
        try:
            enforce_object_class_contract(detector)
        except DetectorError as exc:
            self.status = "error"
            self.error = str(exc)
            self._record_support_activity("detector_error")
            return

        model_classes = extract_model_class_names(detector)
        gpu_slot = gpu_inference_slot()
        started = time.monotonic()

        # Experimental local plate OCR (disabled by default). The collector
        # samples at most two frames per second for at most two seconds after a
        # review observation exists, and all detector/OCR calls run on a
        # background worker: never on the live frame path and never inside the
        # vehicle GPU reservation above.
        plate_collector = None
        plate_runtime = None
        live_session_id = f"{uuid.uuid4().hex}_{self.camera['id']}"
        try:
            from core.plate_runtime import get_runtime

            plate_runtime = get_runtime()
            if plate_runtime is not None:
                plate_collector = plate_runtime.new_collector(
                    source="camera",
                    run_key=f"camera_{self.camera['id']}",
                    live_session_id=live_session_id,
                )
        except Exception:  # noqa: BLE001 - the experiment must never break a stream
            logger.exception("plate OCR collector unavailable; continuing without plate OCR")
            plate_collector = None

        cap = _open_camera_capture(self.camera["rtsp_url"])
        if not cap.isOpened():
            if plate_collector is not None:
                plate_collector.flush("stream_start_failed")
            cap.release()
            self.status = "error"
            self.error = f"Cannot open stream for camera {self.camera['id']}."
            self._record_support_activity("open_failed")
            return

        track_state = TrackState(stationary_px=float(params["stationary_px"]))
        rule_state = RuleEngineState()
        rule_diagnostic_revision = 0
        frame_skip = max(int(params["frame_skip"]), 1)
        conf_threshold = float(params["confidence_threshold"])
        frame_number = -1
        last_raw_snapshot = 0.0
        motorcycle_collector = None
        pickup_collector = None
        pickup_person_scanner = None
        persisted_motorcycle_candidates = 0
        persisted_pickup_candidates = 0
        evidence_buffer = _live_evidence_buffer(self.camera["id"], live_session_id)
        last_decoded_sec = 0.0
        next_sample_sec = 0.0
        next_support_sample_at = time.monotonic() + _SUPPORT_SAMPLE_INTERVAL_SEC
        support_disconnected = False

        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                if now >= next_support_sample_at:
                    self._record_support_activity("sample")
                    next_support_sample_at = now + _SUPPORT_SAMPLE_INTERVAL_SEC
                ok, frame = cap.read()
                if not ok or frame is None:
                    self.status = "reconnecting"
                    with self._frame_lock:
                        self._latest_jpeg = None
                        self._latest_raw_jpeg = None
                    if not support_disconnected:
                        self._record_support_activity("disconnected")
                        support_disconnected = True
                    cap.release()
                    _finalize_live_evidence(evidence_buffer, last_decoded_sec, closing=True)
                    if plate_collector is not None:
                        plate_collector.flush("stream_reconnected")
                    time.sleep(2)
                    if self.stop_requested:
                        break
                    cap = _open_camera_capture(self.camera["rtsp_url"])
                    if cap.isOpened():
                        # New session identity isolates all post-reconnect
                        # observations from pending crops in the old session.
                        live_session_id = f"{uuid.uuid4().hex}_{self.camera['id']}"
                        evidence_buffer = _live_evidence_buffer(self.camera["id"], live_session_id)
                        next_sample_sec = 0.0
                        if plate_runtime is not None:
                            try:
                                plate_collector = plate_runtime.new_collector(
                                    source="camera",
                                    run_key=f"camera_{self.camera['id']}",
                                    live_session_id=live_session_id,
                                )
                            except Exception:  # noqa: BLE001 - OCR cannot stop live tracking
                                logger.exception("plate collector unavailable after camera reconnect")
                                plate_collector = None
                    continue

                with self._frame_lock:
                    self._last_decoded_at = time.monotonic()
                    self._decoded_frames += 1
                self.status = "live"
                if self._decoded_frames == 1:
                    self._record_support_activity("connected")
                elif support_disconnected:
                    self._record_support_activity("reconnected")
                support_disconnected = False
                frame_number += 1
                timestamp_sec = time.monotonic() - started
                last_decoded_sec = timestamp_sec
                sampled = timestamp_sec >= next_sample_sec - 1e-6
                if sampled:
                    self._buffer_evidence_frame(evidence_buffer, frame, frame_number, timestamp_sec)
                    next_sample_sec = timestamp_sec + 1 / _LIVE_EVIDENCE_FPS
                _finalize_live_evidence(evidence_buffer, timestamp_sec)
                if frame_number % frame_skip != 0:
                    continue

                if motorcycle_collector is None:
                    frame_h, frame_w = frame.shape[:2]
                    source_run_key = f"camera_{self.camera['id']}_{live_session_id}"
                    motorcycle_collector = MotorcycleDetailCollector(
                        video_id=None,
                        run_key=source_run_key,
                        frame_w=frame_w,
                        frame_h=frame_h,
                        processing_run_id=None,
                        enabled=_detail_collection_enabled(),
                    )
                    pickup_collector = PickupDetailCollector(
                        video_id=None,
                        run_key=source_run_key,
                        frame_w=frame_w,
                        frame_h=frame_h,
                        processing_run_id=None,
                        enabled=_pickup_detail_collection_enabled(),
                    )
                    pickup_person_scanner = PickupPersonCropScanner(
                        enabled=_pickup_detail_collection_enabled()
                        and _pickup_person_scan_enabled(),
                    )

                # Lowest-priority user of the single GPU: never wait and never
                # queue. This reservation covers both the main frame detector
                # and the optional pickup-crop person pass; if other work holds
                # the device, this frame is skipped.
                with gpu_slot.reservation(
                    f"live-frame:camera-{self.camera['id']}",
                    timeout=0.0,
                    priority=PRIORITY_LIVE_FRAME,
                ) as acquired:
                    if not acquired:
                        with self._frame_lock:
                            self._gpu_skipped_frames += 1
                        continue
                    raw = detector.track_frame(frame, conf=conf_threshold, timestamp_sec=timestamp_sec)
                    with self._frame_lock:
                        self._last_inferred_at = time.monotonic()
                        self._inferred_frames += 1
                    tracked = track_state.update(raw, now=timestamp_sec)
                    pickup_person_detections = pickup_person_scanner.scan(
                        frame, tracked, timestamp_sec=timestamp_sec
                    )
                pickup_review_tracked = [*tracked, *pickup_person_detections]
                motorcycle_collector.observe(
                    frame, tracked, frame_number=frame_number, timestamp_sec=timestamp_sec
                )
                pickup_collector.observe(
                    frame, pickup_review_tracked,
                    frame_number=frame_number, timestamp_sec=timestamp_sec
                )
                motorcycle_candidates = motorcycle_collector.candidates()
                if len(motorcycle_candidates) > persisted_motorcycle_candidates:
                    persisted_motorcycle_candidates += motorcycle_collector.persist_new()
                pickup_candidates = pickup_collector.candidates()
                if len(pickup_candidates) > persisted_pickup_candidates:
                    persisted_pickup_candidates += pickup_collector.persist_new()
                snapshot_time = time.monotonic()
                if snapshot_time - last_raw_snapshot >= 1.0:
                    ok_snapshot, snapshot = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if ok_snapshot:
                        with self._frame_lock:
                            self._latest_raw_jpeg = snapshot.tobytes()
                        last_raw_snapshot = snapshot_time
                self._publish(self._annotate(frame, pickup_review_tracked))

                events = evaluate_detection_rules(
                    tracked, rule_state, frame_number,
                    zones=self.zones, params={**params, "_live_mode": True},
                    enabled_violations=enabled_violations,
                    now_sec=timestamp_sec,
                    scene=self.rule_scene,
                    model_classes=model_classes,
                    history=track_state.history_view(now=timestamp_sec),
                )
                rule_diagnostic_revision = _consume_live_diagnostics(
                    self.diagnostics, self._diagnostic_seen, rule_state,
                    rule_diagnostic_revision,
                )
                by_track = {int(d["track_id"]): d for d in tracked}
                if events and not sampled:
                    self._buffer_evidence_frame(evidence_buffer, frame, frame_number, timestamp_sec)
                for event in events:
                    det = by_track.get(event.track_id)
                    evidence_path = None
                    vehicle_evidence_path = None
                    if det is not None:
                        evidence_path = save_evidence_snapshot(
                            frame, det, event.violation_type,
                            source_key=self.evidence_source_key,
                            frame_number=event.frame_number,
                            violation_confidence=event.violation_confidence,
                            detection_confidence=event.detection_confidence,
                        )
                        vehicle_evidence_path = save_vehicle_crop(
                            frame, det,
                            source_key=self.evidence_source_key,
                            frame_number=event.frame_number,
                        )
                    review_id = db.insert_review_queue(
                        video_id=None,
                        track_id=event.track_id,
                        violation_type=event.violation_type,
                        confidence=event.confidence,
                        **live_review_evidence_fields(event),
                        frame_number=event.frame_number,
                        evidence_path=evidence_path,
                        vehicle_evidence_path=vehicle_evidence_path,
                        plate_status="not_attempted",
                        reason_log=(
                            f"[{confidence_band(event.confidence)}] "
                            f"[camera:{self.camera['name']}] "
                            f"[camera_id:{self.camera['id']}] {event.reason_log}"
                        ),
                        vehicle_class=event.vehicle_class,
                        timestamp_sec=event.timestamp_sec,
                        evidence_pre_sec=EVIDENCE_PRE_SEC,
                        evidence_post_sec=EVIDENCE_POST_SEC,
                        episode_start_sec=event.timestamp_sec,
                    )
                    try:
                        evidence_buffer.begin_episode(
                            violation_type=event.violation_type,
                            track_id=event.track_id,
                            confirmed_at_sec=event.timestamp_sec,
                            still_path=evidence_path,
                            vehicle_crop_path=vehicle_evidence_path,
                            review_id=review_id,
                            track_identity_epoch=det.get("track_identity_epoch") if det is not None else None,
                        )
                        # Live clips use a fixed post-roll, including for sustained rules.
                        evidence_buffer.end_episode(event.violation_type, event.track_id, event.timestamp_sec)
                    except Exception:
                        logger.exception("Could not start CCTV evidence for review %s", review_id)
                    if plate_collector is not None and det is not None:
                        plate_collector.register(
                            review_id=int(review_id),
                            track_id=event.track_id,
                            identity_epoch=det.get("track_identity_epoch"),
                            violation_type=event.violation_type,
                            frame_number=event.frame_number,
                            timestamp_sec=event.timestamp_sec,
                        )
                if plate_collector is not None:
                    plate_collector.observe(frame, frame_number, timestamp_sec, tracked)
        finally:
            _finalize_live_evidence(evidence_buffer, last_decoded_sec, closing=True)
            if motorcycle_collector is not None:
                try:
                    motorcycle_collector.wrap_up()
                    persisted_motorcycle_candidates += motorcycle_collector.persist_new()
                    logger.info(
                        "camera %s motorcycle detail candidates persisted: %d",
                        self.camera["id"], persisted_motorcycle_candidates,
                    )
                except Exception:
                    logger.exception("camera %s motorcycle review persistence failed", self.camera["id"])
            if pickup_collector is not None:
                try:
                    persisted_pickup_candidates += pickup_collector.persist_new()
                    logger.info(
                        "camera %s pickup detail candidates persisted: %d",
                        self.camera["id"], persisted_pickup_candidates,
                    )
                except Exception:
                    logger.exception("camera %s pickup review persistence failed", self.camera["id"])
            if plate_collector is not None:
                plate_collector.flush("stream_stopped")
            cap.release()
            if self._gpu_skipped_frames:
                logger.info(
                    "camera %s skipped %d frame(s) while the GPU was reserved",
                    self.camera["id"],
                    self._gpu_skipped_frames,
                )
            self.status = "stopped"


    @staticmethod
    def _buffer_evidence_frame(
        buffer: TemporalEvidenceBuffer, frame: Any, frame_number: int, timestamp_sec: float,
    ) -> None:
        try:
            buffer.push(frame, frame_number, timestamp_sec, finalize_due=False)
        except (OSError, cv2.error):
            logger.exception("Could not buffer CCTV frame for %s", buffer.source_key)


class StreamManager:
    """Singleton registry of running camera workers."""

    def __init__(
        self,
        restart_timeout_seconds: float = 10.0,
        restart_thread_factory: Any = None,
    ) -> None:
        self._workers: dict[int, LiveStreamWorker] = {}
        self._restart_states: dict[int, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._restart_timeout_seconds = max(0.1, float(restart_timeout_seconds))
        self._restart_thread_factory = restart_thread_factory or threading.Thread

    def start(self, camera_id: int) -> LiveStreamWorker:
        with self._lock:
            worker = self._workers.get(camera_id)
            if worker is not None and worker.is_alive():
                # A stopping worker remains the sole worker until it exits.
                return worker
            if worker is not None:
                self._workers.pop(camera_id, None)
                # This request is an explicit stream start and may race with the
                # restart waiter. The lock ensures only this path starts a worker.
                self._restart_states.pop(camera_id, None)
            camera = db.get_camera(camera_id)
            if camera is None:
                raise ValueError(f"Camera {camera_id} not found.")
            worker = LiveStreamWorker(camera)
            self._workers[camera_id] = worker
            try:
                worker.start()
            except Exception:
                if self._workers.get(camera_id) is worker:
                    self._workers.pop(camera_id, None)
                raise
            return worker

    def restart(self, camera_id: int) -> bool:
        """Restart an active worker after its bounded shutdown, without blocking the request."""
        with self._lock:
            worker = self._workers.get(camera_id)
            if worker is None or not worker.is_alive():
                return False
            current = self._restart_states.get(camera_id)
            if current and current.get("status") == "stopping":
                # A repeated config save can use the pending restart; the waiter
                # will read the latest camera row once the old worker exits.
                return True
            if worker.stop_requested and not (current and current.get("status") == "error"):
                # An explicit Stop already won this race. Do not restart it.
                return False

            token = uuid.uuid4().hex
            self._restart_states[camera_id] = {"token": token, "status": "stopping", "error": None}
            worker.stop()
            waiter = self._restart_thread_factory(
                target=self._finish_restart,
                args=(camera_id, worker, token),
                name=f"camera-{camera_id}-restart",
                daemon=True,
            )
            try:
                waiter.start()
            except Exception as exc:
                self._restart_states[camera_id] = {
                    "token": token,
                    "status": "error",
                    "error": f"Could not schedule camera restart: {exc}",
                }
                return False
            return True

    def _finish_restart(self, camera_id: int, worker: LiveStreamWorker, token: str) -> None:
        try:
            worker.join(timeout=self._restart_timeout_seconds)
        except Exception as exc:
            wait_error = f"Could not wait for camera worker shutdown: {exc}"
        else:
            wait_error = None

        with self._lock:
            state = self._restart_states.get(camera_id)
            if state is None or state.get("token") != token:
                return
            if wait_error:
                state.update(status="error", error=wait_error)
                return
            if worker.is_alive():
                state.update(
                    status="error",
                    error=f"Camera worker did not stop within {self._restart_timeout_seconds:g} seconds; retry after it exits.",
                )
                return
            if self._workers.get(camera_id) is not worker:
                self._restart_states.pop(camera_id, None)
                return

            self._workers.pop(camera_id, None)
            replacement = None
            try:
                camera = db.get_camera(camera_id)
                if camera is None:
                    self._restart_states[camera_id] = {
                        "token": token,
                        "status": "error",
                        "error": "Camera was removed before its stream could restart.",
                    }
                    return
                replacement = LiveStreamWorker(camera)
                self._workers[camera_id] = replacement
                replacement.start()
            except Exception as exc:
                if replacement is not None and self._workers.get(camera_id) is replacement:
                    self._workers.pop(camera_id, None)
                self._restart_states[camera_id] = {
                    "token": token,
                    "status": "error",
                    "error": f"Could not restart camera stream: {exc}",
                }
                return
            self._restart_states.pop(camera_id, None)

    def stop(self, camera_id: int) -> None:
        with self._lock:
            # Explicit Stop cancels any delayed restart scheduled by a save.
            self._restart_states.pop(camera_id, None)
            worker = self._workers.get(camera_id)
            if worker is not None:
                # Publish stop_requested before releasing the same lock used by
                # restart(), so an explicit stop cannot lose this race.
                worker.stop()

    def get(self, camera_id: int) -> LiveStreamWorker | None:
        with self._lock:
            return self._workers.get(camera_id)

    def status(self, camera_id: int) -> dict[str, Any]:
        with self._lock:
            worker = self._workers.get(camera_id)
            restart = self._restart_states.get(camera_id)
        if restart and restart.get("status") == "error":
            return {
                "running": bool(worker and worker.is_alive()),
                "status": "error",
                "error": restart.get("error"),
                "diagnostics": list(worker.diagnostics) if worker else [],
            }
        if restart and restart.get("status") == "stopping":
            return {
                "running": bool(worker and worker.is_alive()),
                "status": "stopping",
                "error": None,
                "diagnostics": list(worker.diagnostics) if worker else [],
            }
        if worker is None:
            return {
                "running": False,
                "status": "stopped",
                "error": None,
                "diagnostics": [],
            }
        return {
            "running": worker.is_alive(),
            "status": "stopping" if worker.is_alive() and worker.stop_requested else worker.status,
            "error": worker.error,
            "diagnostics": list(worker.diagnostics),
            "frame_activity": worker.frame_activity(),
        }


stream_manager = StreamManager()


def mjpeg_generator(worker: LiveStreamWorker):
    """Yield multipart JPEG frames for the Live Monitor feed."""
    while worker.is_alive():
        jpeg = worker.latest_jpeg()
        if jpeg is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            )
        time.sleep(0.05)
