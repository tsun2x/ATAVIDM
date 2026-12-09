import json
import subprocess
import sys

from core import support_diagnostics


def test_support_export_is_admin_only_and_excludes_private_data(client, monkeypatch):
    import app as application

    route = "/api/support/diagnostics"
    assert client.get(route).status_code == 401
    monkeypatch.setattr(application.auth, "current_user", lambda: {"id": 1, "role": "enforcer"})
    assert client.get(route).status_code == 403
    monkeypatch.setattr(application.auth, "current_user", lambda: {"id": 1, "role": "admin", "username": "test", "full_name": "Test"})
    settings = client.get("/settings")
    assert settings.status_code == 200
    assert b"Download diagnostics" in settings.data
    assert b"No Loading/Unloading Zone and a Boarding/alighting activity region" in settings.data
    assert client.get("/review-queue").status_code == 200
    monkeypatch.setattr(application.db, "support_processing_summary", lambda: [{
        "id": 7, "video_id": 4, "status": "completed", "stage": "password-secret",
        "class_counts_json": json.dumps({"truck": 2, "rtsp://password-secret": 1}),
        "diagnostics_json": json.dumps({"model_classes": ["person", "motorcycle", "password-secret"],
                                        "notes": ["password-secret"],
                                        "counterflow": {"observations": {"outside_lane": 8,
                                                                         "heading_unavailable": "password-secret",
                                                                         "password-secret": 6},
                                                        "longest_opposite_sec": 2.75,
                                                        "required_duration_sec": 4.0},
                                        "illegal_terminal_scene": {"has_no_loading_zone": True,
                                                                   "has_activity_region": False,
                                                                   "private": "password-secret"},
                                        "pickup_person_scan": {
                                            "enabled": True, "loaded": False,
                                            "disabled_reason": "password-secret",
                                            "weights": "password-secret",
                                            "failure_code": "model_load_failed",
                                            "weights_source": "password-secret",
                                            "counters": {"frames_scanned": 8, "crops_scanned": 11,
                                                         "decision_kept": 3, "password-secret": 1},
                                            "collector": {"enabled": True, "candidates": 1, "persisted": 0,
                                                          "crop_decisions": ["password-secret"]},
                                        },
                                        "frame_coverage": {"decoded_frames": 8, "inference_frames": 4,
                                                           "advertised_frames": "password-secret",
                                                           "private": "password-secret"}}),
        "has_error": 1, "motorcycle_detail_count": 0, "pickup_detail_count": 0,
    }])
    support_diagnostics.record_request("api_process_video", 200)
    support_diagnostics.record_request("api_camera_stream", 200, {"camera_id": 2, "rtsp_url": "rtsp://password-secret"})
    support_diagnostics.record_request("api_confirm_review", 409, {"review_id": 23})
    support_diagnostics.record_request("rtsp://password-secret", 500)
    support_diagnostics.record_cctv_activity(
        2, "a" * 32, "started", {"decoded_frames": 0, "rtsp_url": "rtsp://password-secret"}
    )
    response = client.get(route)
    assert response.status_code == 200
    assert "attachment" in response.headers["Content-Disposition"]
    assert response.headers["Cache-Control"] == "no-store"
    assert b"password-secret" not in response.data
    data = response.get_json()
    event, = data["recent_cctv_activity"]
    assert event["camera_id"] == 2
    assert event["event"] == "started"
    assert event["decoded_frames"] == 0
    assert data["recent_processing_runs"][0]["class_counts"] == {"truck": 2}
    assert data["recent_processing_runs"][0]["frame_coverage"] == {"decoded_frames": 8, "inference_frames": 4}
    assert data["recent_processing_runs"][0]["model_classes"] == ["person", "motorcycle"]
    assert data["recent_processing_runs"][0]["counterflow"] == {
        "observations": {"outside_lane": 8}, "longest_opposite_sec": 2.75, "required_duration_sec": 4.0,
    }
    assert data["recent_processing_runs"][0]["illegal_terminal_scene"] == {
        "has_no_loading_zone": True, "has_activity_region": False,
    }
    assert data["recent_processing_runs"][0]["pickup_review"] == {
        "scanner_enabled": True, "scanner_loaded": False, "scanner_failed": True,
        "scanner_failure_code": "model_load_failed",
        "frames_scanned": 8, "crops_scanned": 11, "decision_kept": 3,
        "collector_enabled": True, "candidates": 1, "persisted": 0,
    }
    assert any(event["action"] == "api_process_video" for event in data["recent_activity"])
    assert any(event["action"] == "review_queue" for event in data["recent_activity"])
    assert any(event["action"] == "api_camera_stream" and event.get("camera_id") == 2
               for event in data["recent_activity"])
    confirm = next(
        event for event in data["recent_activity"]
        if event["action"] == "api_confirm_review" and event.get("review_id") == 23
    )
    assert confirm["http_status"] == 409
    assert confirm["review_id"] == 23
    assert len(response.data) < 200_000


def test_summary_reads_recent_run_counts(test_db):
    video_id = test_db.insert_video(filename="private.mp4", filepath="private-path", status="ready")
    run_id = test_db.create_processing_run(video_id, "[]")
    rows = test_db.support_processing_summary()
    assert rows[0]["id"] == run_id
    assert rows[0]["video_id"] == video_id
    assert rows[0]["motorcycle_detail_count"] == 0
    assert rows[0]["pickup_detail_count"] == 0
    assert "private" not in json.dumps(rows)


def test_activity_is_bounded():
    for _ in range(600):
        support_diagnostics.record_request("api_process_video", 200)
    assert len(support_diagnostics.recent_activity()) == 500


def test_cctv_activity_survives_a_new_process_and_stays_bounded(test_db_path, monkeypatch):
    monkeypatch.setattr(support_diagnostics, "_CCTV_LIMIT", 3)
    session = "b" * 32
    support_diagnostics.record_cctv_activity(2, session, "started", {})
    support_diagnostics.record_cctv_activity(2, session, "disconnected", {"decoded_frames": 45})
    support_diagnostics.record_cctv_activity(2, session, "reconnected", {"decoded_frames": 46})
    support_diagnostics.record_cctv_activity(2, session, "stopped", {"decoded_frames": 55})
    support_diagnostics.record_cctv_activity(2, "rtsp://secret", "stopped", {})

    result = subprocess.check_output([
        sys.executable, "-c",
        "import json; from core.support_diagnostics import recent_cctv_activity; "
        "print(json.dumps(recent_cctv_activity()))",
    ], text=True)
    events = json.loads(result)
    assert [event["event"] for event in events] == ["disconnected", "reconnected", "stopped"]
    assert [event["decoded_frames"] for event in events] == [45, 46, 55]
    assert all(event["session_id"] == session for event in events)
