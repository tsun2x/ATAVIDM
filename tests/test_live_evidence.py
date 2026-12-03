from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core import live_stream, plate_runtime, support_diagnostics, temporal_evidence
from core.violation_engine import ViolationEvent


@pytest.mark.parametrize(("last_frame", "expected_last", "ending"), [
    (27, 24, "normal"), (15, 15, "stop"), (15, 15, "reconnect"), (27, 24, "codec_failure"),
])
def test_live_event_saves_playable_clip_with_available_post_roll(
    monkeypatch, test_db, tmp_path, last_frame, expected_last, ending
):
    # Live reviews used to contain a still but no clip at any point.
    worker = live_stream.LiveStreamWorker({"id": 7, "name": "Gate", "rtsp_url": "rtsp://test"})
    now = 0.0

    class Capture:
        def isOpened(self):
            return True

        def read(self):
            nonlocal now
            frame_num = int(now * 4)
            now += 0.25
            if frame_num == 0:
                assert worker.status == "starting"
            if ending == "reconnect":
                if frame_num == last_frame + 1:
                    assert worker.latest_jpeg() is not None
                    return False, None
                if frame_num in (last_frame + 2, last_frame + 3):
                    assert worker.status == "reconnecting"
                    assert worker.latest_jpeg() is None
                    if frame_num == last_frame + 2:
                        return False, None
            stop_frame = last_frame + 6 if ending == "reconnect" else last_frame
            if frame_num == stop_frame:
                worker.stop()
            return True, np.full((48, 64, 3), frame_num * 4, dtype=np.uint8)

        def release(self):
            pass

    class Detector:
        def load(self):
            pass

        def track_frame(self, frame, *, conf, timestamp_sec):
            return [{"track_id": 9, "class_label": "motorcycle", "confidence": 0.9,
                     "bbox_x": 8, "bbox_y": 8, "bbox_w": 24, "bbox_h": 24,
                     "timestamp_sec": timestamp_sec}]

    original_capture = live_stream.cv2.VideoCapture
    monkeypatch.setattr(live_stream.cv2, "VideoCapture", lambda *_args: Capture())
    monkeypatch.setattr(live_stream, "time", SimpleNamespace(monotonic=lambda: now, sleep=lambda _: None))
    monkeypatch.setattr(live_stream, "Detector", Detector)
    monkeypatch.setattr(live_stream, "enforce_object_class_contract", lambda _detector: None)
    monkeypatch.setattr(live_stream, "extract_model_class_names", lambda _detector: ("motorcycle",))
    monkeypatch.setattr(live_stream, "load_rule_parameters", lambda: {
        "stationary_px": 8.0, "frame_skip": 1, "confidence_threshold": 0.6,
    })
    monkeypatch.setattr(live_stream, "load_enabled_violations", lambda: ("Counterflow",))
    monkeypatch.setattr(live_stream, "_detail_collection_enabled", lambda: False)
    monkeypatch.setattr(live_stream, "_pickup_detail_collection_enabled", lambda: False)
    monkeypatch.setattr(live_stream, "save_evidence_snapshot", lambda *_a, **_k: None)
    monkeypatch.setattr(live_stream, "save_vehicle_crop", lambda *_a, **_k: None)
    monkeypatch.setattr(plate_runtime, "get_runtime", lambda: None)
    monkeypatch.setattr(temporal_evidence, "EVIDENCE_FOLDER", tmp_path)

    if ending == "codec_failure":
        monkeypatch.setattr(temporal_evidence.cv2, "VideoWriter", lambda *_: SimpleNamespace(
            isOpened=lambda: False, release=lambda: None,
        ))

    def emit(_tracked, _state, frame_number, *, now_sec, **_kwargs):
        if frame_number != 12:
            return []
        return [ViolationEvent("Counterflow", 9, 0.9, frame_number, now_sec, "wrong way")]

    monkeypatch.setattr(live_stream, "evaluate_detection_rules", emit)
    worker.run()

    history = support_diagnostics.recent_cctv_activity()
    events = ["started", "connected"]
    if ending == "reconnect":
        events.extend(["disconnected", "reconnected"])
    assert [entry["event"] for entry in history] == [*events, "stopped"]
    assert len({entry["session_id"] for entry in history}) == 1
    expected_decoded = last_frame + (5 if ending == "reconnect" else 1)
    assert history[-1]["decoded_frames"] == expected_decoded
    assert history[-1]["inferred_frames"] == expected_decoded
    assert history[-1]["published_frames"] == expected_decoded

    rows, total = test_db.list_review_queue()
    assert total == 1 and rows[0]["video_id"] is None
    if ending != "codec_failure":
        assert rows[0]["evidence_clip_path"], "CCTV review has no saved video clip"
    sequence = Path(rows[0]["evidence_sequence_dir"])
    frames = sorted(sequence.glob("frame_*_n*.jpg"))
    assert int(frames[0].stem.split("_n")[-1]) == 0
    assert int(frames[-1].stem.split("_n")[-1]) == expected_last
    if ending == "codec_failure":
        assert rows[0]["evidence_clip_path"] is None
        assert rows[0]["episode_end_sec"] is not None
        return
    clip_path = Path(rows[0]["evidence_clip_path"])
    assert clip_path.is_file()
    capture = original_capture(str(clip_path))
    try:
        assert capture.get(live_stream.cv2.CAP_PROP_FPS) == pytest.approx(4.0, abs=0.01)
        decoded = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            decoded.append(frame)
        assert len(decoded) == len(frames)
    finally:
        capture.release()
