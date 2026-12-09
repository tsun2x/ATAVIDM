"""Pickup review APIs and handoff to the standard review queue."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def isolated_bootstrap_password(monkeypatch):
    """Use disposable bootstrap credentials for the temporary test database."""
    monkeypatch.setenv("TAVIDM_BOOTSTRAP_ADMIN_PASSWORD", "PickupTestPass#2046")


@pytest.fixture
def pickup_candidate(test_db, enforcer_client, tmp_path, monkeypatch):
    import config

    evidence_root = tmp_path / "evidence"
    monkeypatch.setattr(config, "EVIDENCE_FOLDER", str(evidence_root))
    monkeypatch.setattr("core.evidence.EVIDENCE_FOLDER", str(evidence_root))
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    source = uploads / "pickup-review-api.mp4"
    source.write_bytes(b"test source video")
    monkeypatch.setattr(config, "UPLOAD_FOLDER", str(uploads))
    user = test_db.get_user_by_username("enforcer_test")
    video_id = test_db.insert_video(
        source.name, str(source), status="processed",
        uploaded_by=user["id"],
    )
    run_id = test_db.create_processing_run(video_id, "[]")
    test_db.finish_processing_run(run_id)
    run_dir = evidence_root / "pickup_detail" / f"run_{run_id}" / "pickup_1_g1_person_2_g1"
    run_dir.mkdir(parents=True)
    scene = run_dir / "scene_f1.jpg"
    crop = run_dir / "crop_f1.jpg"
    assert cv2.imwrite(str(scene), np.zeros((64, 64, 3), dtype=np.uint8))
    assert cv2.imwrite(str(crop), np.zeros((32, 32, 3), dtype=np.uint8))
    payload = {
        "video_id": video_id,
        "run_key": f"run_{run_id}",
        "processing_run_id": run_id,
        "pickup_track_id": 1,
        "person_track_id": 2,
        "pickup_identity_epoch": 1,
        "person_identity_epoch": 1,
        "occurrence_key": "pickup_1_g1_person_2_g1",
        "selector_version": "pickup-review-1",
        "timestamp_sec": 2.0,
        "episode_start_sec": 0.0,
        "frame_number": 20,
        "source_width": 64,
        "source_height": 64,
        "frame_count": 5,
        "frames_json": json.dumps([{
            "index": 1, "frame_number": 20, "timestamp_sec": 2.0,
            "scene_path": str(scene), "crop_path": str(crop),
        }]),
        "association_json": json.dumps({
            "state": "shared_motion_candidate", "evidence_source": "main_detector_and_bytetrack",
            "cargo_region_visible": None, "lower_body_visible": None, "observations": [],
        }),
        "size_bytes": 12,
    }
    candidate_id = test_db.upsert_pickup_detail_candidate(**payload)
    return enforcer_client, test_db, video_id, candidate_id


def test_enforcer_page_and_api_show_review_lead(pickup_candidate):
    client, _db, _video_id, candidate_id = pickup_candidate
    page = client.get("/pickup-detail-review")
    assert page.status_code == 200
    assert b"Evidence leads only" in page.data
    assert b"Cargo area visible: unknown" in page.data
    assert b"Not a pickup" in page.data
    result = client.get("/api/pickup-detail-review").get_json()
    assert result["total"] == 1
    assert result["items"][0]["id"] == candidate_id
    assert result["items"][0]["association"]["evidence_source"] == "main_detector_and_bytetrack"


def test_uncertain_bed_lead_shows_full_observation_interval(pickup_candidate):
    client, db, _video_id, candidate_id = pickup_candidate
    with db.db_session() as conn:
        conn.execute(
            "UPDATE pickup_detail_candidates SET association_json = ? WHERE id = ?",
            (json.dumps({
                "state": "moving_with_pickup_bed_uncertain",
                "observations": [{"timestamp_sec": 0.0}, {"timestamp_sec": 3.2}],
            }), candidate_id),
        )

    page = client.get("/pickup-detail-review")
    assert page.status_code == 200
    assert "Person moving with pickup · bed location uncertain" in page.get_data(as_text=True)
    assert "#t=0,3.2" in page.get_data(as_text=True)
    assert db.get_pickup_detail_candidate(candidate_id)["human_outcome"] == "pending"


def test_enforcer_sees_shared_live_camera_pickup_lead(pickup_candidate):
    client, db, _video_id, _candidate_id = pickup_candidate
    candidate_id = db.upsert_pickup_detail_candidate(
        video_id=None,
        run_key="camera_3_session_abc",
        processing_run_id=None,
        pickup_track_id=17,
        person_track_id=18,
        pickup_identity_epoch=1,
        person_identity_epoch=1,
        occurrence_key="camera_3_pickup_17_person_18",
        selector_version="pickup-review-1",
        timestamp_sec=4.0,
        episode_start_sec=1.0,
        frame_number=40,
        source_width=640,
        source_height=480,
        frame_count=3,
        frames_json="[]",
        association_json=json.dumps({"evidence_source": "main_detector_and_bytetrack"}),
        size_bytes=0,
    )

    response = client.get("/api/pickup-detail-review")

    assert response.status_code == 200
    item = next(row for row in response.get_json()["items"] if row["id"] == candidate_id)
    assert item["video_id"] is None
    assert item["video_name"] == "Live Camera"


def test_evidence_is_served_from_private_pickup_path_only(pickup_candidate):
    client, _db, _video_id, candidate_id = pickup_candidate
    response = client.get(
        f"/api/pickup-detail-review/{candidate_id}/evidence/scene?index=1"
    )
    assert response.status_code == 200
    assert response.data[:2] == b"\xff\xd8"
    assert client.get(
        f"/api/pickup-detail-review/{candidate_id}/evidence/scene?index=2"
    ).status_code == 404


def test_human_outcome_does_not_create_ordinary_review_case(pickup_candidate):
    client, db, _video_id, candidate_id = pickup_candidate
    response = client.post(
        f"/api/pickup-detail-review/{candidate_id}/outcome",
        json={"outcome": "reviewed", "expected_outcome": "pending", "notes": "checked source"},
    )
    assert response.status_code == 200
    assert response.get_json()["outcome"] == "reviewed"
    with db.db_session() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM violations").fetchone()["n"] == 0
        assert conn.execute("SELECT COUNT(*) AS n FROM review_queue").fetchone()["n"] == 0

    stale = client.post(
        f"/api/pickup-detail-review/{candidate_id}/outcome",
        json={"outcome": "uncertain", "expected_outcome": "pending"},
    )
    assert stale.status_code == 409


def test_api_filters_candidates_by_the_signed_in_video_owner(pickup_candidate):
    client, db, _video_id, _candidate_id = pickup_candidate
    owner_id = db.create_user("pickup_foreign_owner", "hash", role="viewer")
    video_id = db.insert_video(
        "foreign-pickup.mp4", "/tmp/foreign-pickup.mp4", status="processed", uploaded_by=owner_id
    )
    foreign_id = db.upsert_pickup_detail_candidate(
        video_id=video_id, run_key="run_9", processing_run_id=9,
        pickup_track_id=4, person_track_id=5, pickup_identity_epoch=1,
        person_identity_epoch=1, occurrence_key="foreign", selector_version="pickup-review-1",
        timestamp_sec=2, episode_start_sec=0, frame_number=20,
        source_width=64, source_height=64, frame_count=3,
        frames_json="[]", association_json="{}", size_bytes=0,
    )
    payload = client.get("/api/pickup-detail-review?outcome=all").get_json()
    assert payload["total"] == 1
    assert all(item["id"] != foreign_id for item in payload["items"])
    assert client.get(
        f"/api/pickup-detail-review/{foreign_id}/evidence/scene"
    ).status_code == 404
    assert client.post(f"/api/pickup-detail-review/{foreign_id}/send", json={
        "approved": True, "expected_outcome": "pending", "expected_processing_run_id": 9,
    }).status_code == 404


def test_invalid_outcome_and_viewer_are_rejected(pickup_candidate, test_db):
    client, _db, _video_id, candidate_id = pickup_candidate
    response = client.post(
        f"/api/pickup-detail-review/{candidate_id}/outcome", json={"outcome": "confirmed"}
    )
    assert response.status_code == 400

    import bcrypt
    from database import db
    from app import app

    password = "pickup-viewer-pass"
    db.create_user("pickup_viewer", bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode(), role="viewer")
    viewer = app.test_client()
    viewer.post("/login", data={"username": "pickup_viewer", "password": password})
    assert viewer.get("/pickup-detail-review").status_code in (302, 403)
    response = viewer.post(f"/api/pickup-detail-review/{candidate_id}/send", json={
        "approved": True, "expected_outcome": "pending",
        "expected_processing_run_id": test_db.get_pickup_detail_candidate(candidate_id)["processing_run_id"],
    })
    assert response.status_code == 403
    sent = _send_pickup(client, test_db, candidate_id)
    assert sent.status_code == 201
    decision = viewer.post(f"/api/review-queue/{sent.json['review_id']}/decision", json={
        "decision": "confirm_proposed", "reason": "Unauthorized account tried to confirm.",
    })
    assert decision.status_code == 403
    assert test_db.get_review_item(sent.json["review_id"])["status"] == "pending"


def _send_pickup(client, db, candidate_id, **overrides):
    lead = db.get_pickup_detail_candidate(candidate_id)
    return client.post(f"/api/pickup-detail-review/{candidate_id}/send", json={
        "approved": True, "expected_outcome": "pending",
        "expected_processing_run_id": lead["processing_run_id"],
        "notes": "Check the passenger position against the source video.",
        **overrides,
    })


@pytest.mark.parametrize("kind", ["pickup", "motorcycle"])
def test_pending_detail_review_can_queue_and_rescan_ocr_from_its_saved_lead(
    pickup_candidate, monkeypatch, tmp_path, kind,
):
    client, db, video_id, candidate_id = pickup_candidate
    monkeypatch.setenv("TAVIDM_PLATE_OCR_EVIDENCE_ROOT", str(tmp_path / "plate"))
    submissions = []
    monkeypatch.setattr("core.plate_runtime.queue_detail_review_ocr", lambda *args, **kwargs: None)
    if kind == "pickup":
        sent = _send_pickup(client, db, candidate_id)
        assert sent.status_code == 201
        review_id = sent.json["review_id"]
    else:
        candidate_id = db.upsert_motorcycle_detail_candidate(
            video_id=video_id, processing_run_id=9, run_key="run_9", track_id=7,
            occurrence_index=1, occurrence_key="t7g1", selector_version="test",
            frame_number=10, timestamp_sec=1.0, frame_score=0.5,
            score_breakdown_json="{}", frame_count=1, frames_json="[]",
            source_width=640, source_height=480,
        )
        review_id = db.insert_review_queue(
            video_id=video_id, track_id=7, frame_number=10, timestamp_sec=1.0,
            violation_type="No Side Mirror", vehicle_class="motorcycle", confidence=0.0,
            reason_log=f"[motorcycle_detail_candidate:{candidate_id}] Evidence sent for review.",
            processing_run_id=9,
        )

    def submit(adapter, queued_review_id, lead, *, kind, rescan_from=None):
        submissions.append((queued_review_id, lead["id"], kind, rescan_from))

    monkeypatch.setattr("core.plate_runtime.queue_detail_review_ocr", submit)
    monkeypatch.setattr("core.plate_runtime.get_runtime", lambda: None)
    url = f"/api/review-queue/{review_id}/plate-details"
    response = client.get(url)
    assert response.json["plate_ocr_can_queue"] is True, response.json
    assert submissions == []
    assert client.post(url, headers={"Origin": "https://other.example"}).status_code == 403
    assert submissions == []
    response = client.post(url, json={"candidate_id": candidate_id + 1})
    assert response.status_code == 200
    assert submissions == [(review_id, candidate_id, kind, None)]

    monkeypatch.setattr("core.plate_runtime.get_runtime", lambda: object())
    monkeypatch.setattr("core.plate_review.machine_result_for_review", lambda _id: {
        "state": "candidate_found", "attempt_id": "current-attempt", "quality_rejections": [],
    })
    assert client.get(url).json["plate_ocr_can_rescan"] is True
    assert client.post(url, json={"rescan_from": "stale-attempt"}).status_code == 200
    assert submissions == [(review_id, candidate_id, kind, None)]
    assert client.post(url, json={"rescan_from": "current-attempt"}).status_code == 200
    assert submissions[-1] == (review_id, candidate_id, kind, "current-attempt")


def test_send_creates_one_pending_review_with_private_evidence_and_audit(pickup_candidate):
    from core.detection_config import VIOLATION_CARGO_PASSENGERS

    client, db, video_id, candidate_id = pickup_candidate
    assert b"Send to Violation Review" in client.get("/pickup-detail-review").data
    lead = db.get_pickup_detail_candidate(candidate_id)
    sent = _send_pickup(client, db, candidate_id)
    assert sent.status_code == 201, sent.get_json()
    review_id = sent.json["review_id"]
    assert sent.json["review_status"] == "pending"
    retry = _send_pickup(client, db, candidate_id, notes="A retry must not replace the original notes.")
    assert retry.status_code == 200
    assert retry.json["review_id"] == review_id
    assert retry.json["idempotent"] is True

    assert len(db.list_review_items_for_video(video_id, status=None)) == 1
    assert db.get_review_decision(review_id) is None
    assert db.list_violation_rows_for_video(video_id) == []
    [handoff] = [event for event in db.list_video_history_events(video_id)
                 if event["event_type"] == "pickup_detail_sent_to_review"]
    assert handoff["actor_user_id"] == db.get_user_by_username("enforcer_test")["id"]
    assert json.loads(handoff["detail_json"])["review_id"] == review_id

    [item] = client.get(f"/api/review-queue?video_id={video_id}").json["items"]
    assert item["violation_type"] == VIOLATION_CARGO_PASSENGERS
    assert item["status"] == "pending"
    assert item["confidence"] is None
    assert item["frame_number"] == lead["frame_number"]
    provenance = item["pickup_provenance"]
    assert provenance["candidate_id"] == candidate_id
    assert provenance["processing_run_id"] == lead["processing_run_id"]
    assert provenance["pickup_track_id"] == 1 and provenance["person_track_id"] == 2
    assert provenance["pickup_identity_epoch"] == 1 and provenance["person_identity_epoch"] == 1
    assert provenance["reviewer_notes"].startswith("Check the passenger")
    assert provenance["association"]["state"] == "shared_motion_candidate"
    for url in (item["evidence_url"], item["vehicle_evidence_url"]):
        response = client.get(url)
        assert response.status_code == 200 and response.data.startswith(b"\xff\xd8")
    assert client.get(item["source_video_url"]).data == b"test source video"
    assert f"Pickup Review · PU-{candidate_id:05d}" in client.get(
        f"/review-queue?video_id={video_id}"
    ).get_data(as_text=True)
    [lead_item] = client.get("/api/pickup-detail-review?outcome=all").json["items"]
    assert lead_item["sent_to_review"]["review_id"] == review_id
    assert b"Sent to Violation Review" in client.get("/pickup-detail-review?outcome=all").data


def test_send_pickup_starts_ocr_for_committed_review(pickup_candidate, monkeypatch):
    client, db, _, candidate_id = pickup_candidate
    calls = []

    def queue(adapter, review_id, lead, *, kind):
        assert adapter.get_review_item(review_id)["status"] == "pending"
        calls.append((review_id, lead["id"], kind))

    monkeypatch.setattr("core.plate_runtime.queue_detail_review_ocr", queue, raising=False)
    response = _send_pickup(client, db, candidate_id)
    assert response.status_code == 201
    assert calls == [(response.json["review_id"], candidate_id, "pickup")]


def test_pickup_promotion_preserves_detector_scores_separate_from_rule_score(pickup_candidate):
    client, db, video_id, candidate_id = pickup_candidate
    lead = db.get_pickup_detail_candidate(candidate_id)
    frames = json.loads(lead["frames_json"])
    frames[0].update(
        pickup_detector_class="pickup_truck", pickup_detector_score=0.74, person_detector_score=0.97,
    )
    with db.db_session() as conn:
        conn.execute(
            "UPDATE pickup_detail_candidates SET frames_json = ? WHERE id = ?",
            (json.dumps(frames), candidate_id),
        )
    response = _send_pickup(client, db, candidate_id)
    assert response.status_code == 201
    [item] = client.get(f"/api/review-queue?video_id={video_id}").json["items"]
    assert item["violation_confidence"] is None
    assert item["pickup_provenance"]["frame_count"] == 5
    assert item["pickup_provenance"]["frame"]["pickup_detector_score"] == 0.74
    assert item["pickup_provenance"]["frame"]["person_detector_score"] == 0.97
    page = client.get(f"/review-queue?video_id={video_id}").get_data(as_text=True)
    assert "74%" in page
    assert "Person detector 97%" in page


@pytest.mark.parametrize("outcome", ["dismissed", "uncertain"])
def test_send_rejects_closed_pickup_lead(pickup_candidate, outcome):
    client, db, video_id, candidate_id = pickup_candidate
    assert client.post(f"/api/pickup-detail-review/{candidate_id}/outcome", json={
        "outcome": outcome, "expected_outcome": "pending",
    }).status_code == 200
    assert _send_pickup(client, db, candidate_id, expected_outcome=outcome).status_code == 409
    assert db.list_review_items_for_video(video_id, status=None) == []


def test_send_rejects_stale_source_missing_crop_and_cross_origin(pickup_candidate):
    from pathlib import Path

    client, db, video_id, candidate_id = pickup_candidate
    lead = db.get_pickup_detail_candidate(candidate_id)
    url = f"/api/pickup-detail-review/{candidate_id}/send"
    assert client.post(url, data={"approved": "true"}).status_code == 400
    assert client.post(url, json={"approved": True}, headers={"Origin": "https://foreign.example"}).status_code == 403
    assert _send_pickup(client, db, candidate_id, approved=False).status_code == 400
    assert _send_pickup(client, db, candidate_id, expected_processing_run_id=lead["processing_run_id"] + 1).status_code == 409
    Path(json.loads(lead["frames_json"])[0]["crop_path"]).unlink()
    assert _send_pickup(client, db, candidate_id).status_code == 409
    assert db.list_review_items_for_video(video_id, status=None) == []


def test_reprocessing_same_occurrence_preserves_original_pending_review(pickup_candidate):
    client, db, video_id, candidate_id = pickup_candidate
    lead = db.get_pickup_detail_candidate(candidate_id)
    first = _send_pickup(client, db, candidate_id)
    assert first.status_code == 201
    review_id = first.json["review_id"]
    next_run = db.create_processing_run(video_id, "[]")
    db.finish_processing_run(next_run)
    payload = {k: lead[k] for k in (
        "video_id", "pickup_track_id", "person_track_id", "pickup_identity_epoch", "person_identity_epoch",
        "occurrence_key", "selector_version", "timestamp_sec", "episode_start_sec", "frame_number",
        "source_width", "source_height", "frame_count", "frames_json", "association_json", "size_bytes",
    )}
    assert db.upsert_pickup_detail_candidate(
        **payload, run_key=f"run_{next_run}", processing_run_id=next_run,
    ) == candidate_id
    retry = _send_pickup(client, db, candidate_id, expected_outcome="reviewed")
    assert retry.status_code == 200 and retry.json["review_id"] == review_id
    [review] = db.list_review_items_for_video(video_id, status=None)
    assert review["processing_run_id"] == lead["processing_run_id"]
    replacement = db.upsert_pickup_detail_candidate(
        **{**payload, "selector_version": "pickup-review-2"},
        run_key=f"run_{next_run}", processing_run_id=next_run,
    )
    assert replacement != candidate_id
    assert _send_pickup(client, db, replacement).json["review_id"] == review_id
    assert len(db.list_review_items_for_video(video_id, status=None)) == 1


def test_admin_can_delete_pickup_lead_without_discarding_handoff(pickup_candidate, monkeypatch):
    from pathlib import Path

    client, db, video_id, candidate_id = pickup_candidate
    lead = db.get_pickup_detail_candidate(candidate_id)
    monkeypatch.setattr("core.plate_runtime.queue_detail_review_ocr", lambda *args, **kwargs: None)
    sent = _send_pickup(client, db, candidate_id)
    assert sent.status_code == 201
    review_id = sent.json["review_id"]
    url = f"/api/pickup-detail-review/{candidate_id}"
    confirmation = {
        "confirm_id": f"PU-{candidate_id:05d}",
        "expected_outcome": "reviewed",
        "expected_processing_run_id": lead["processing_run_id"],
    }
    assert b"data-pickup-delete" not in client.get("/pickup-detail-review?outcome=all").data
    assert client.delete(url, json=confirmation).status_code == 403
    client.post("/login", data={"username": "admin", "password": "PickupTestPass#2046"})
    assert b"data-pickup-delete" in client.get("/pickup-detail-review?outcome=all").data
    assert client.delete(url, json=confirmation, headers={"Origin": "https://unrelated.invalid"}).status_code == 403
    assert client.delete(url, json={**confirmation, "confirm_id": "wrong"}).status_code == 400
    assert client.delete(url, json={**confirmation, "expected_outcome": "pending"}).status_code == 409
    assert client.delete(url, json=confirmation).status_code == 200
    assert client.delete(url, json=confirmation).status_code == 404
    assert client.get("/api/pickup-detail-review?outcome=all").json["total"] == 0
    assert client.post(f"{url}/outcome", json={"outcome": "uncertain"}).status_code == 404
    assert _send_pickup(client, db, candidate_id, expected_outcome="reviewed").status_code == 404
    assert db.get_review_item(review_id)["status"] == "pending"
    assert Path(json.loads(lead["frames_json"])[0]["scene_path"]).is_file()
    assert db.get_pickup_detail_candidate(candidate_id) is not None
    [audit] = db.list_system_audit_events(event_type="pickup_detail_lead_deleted")
    assert json.loads(audit["detail_json"])["candidate_id"] == candidate_id

    next_run = db.create_processing_run(video_id, "[]")
    db.finish_processing_run(next_run)
    payload = {key: lead[key] for key in (
        "video_id", "pickup_track_id", "person_track_id", "pickup_identity_epoch", "person_identity_epoch",
        "occurrence_key", "selector_version", "timestamp_sec", "episode_start_sec", "frame_number",
        "source_width", "source_height", "frame_count", "frames_json", "association_json", "size_bytes",
    )}
    assert db.upsert_pickup_detail_candidate(
        **payload, run_key=f"run_{next_run}", processing_run_id=next_run,
    ) == candidate_id
    assert client.get("/api/pickup-detail-review?outcome=all").json["total"] == 0


def test_deleted_pending_pickup_lead_is_excluded_from_badge_count(pickup_candidate):
    client, db, _video_id, candidate_id = pickup_candidate
    lead = db.get_pickup_detail_candidate(candidate_id)
    client.post("/login", data={"username": "admin", "password": "PickupTestPass#2046"})
    assert client.get("/api/pickup-detail-review").json["pending"] == 1
    response = client.delete(f"/api/pickup-detail-review/{candidate_id}", json={
        "confirm_id": f"PU-{candidate_id:05d}",
        "expected_outcome": "pending",
        "expected_processing_run_id": lead["processing_run_id"],
    })
    assert response.status_code == 200
    data = client.get("/api/pickup-detail-review").json
    assert data["total"] == data["pending"] == 0


def test_simultaneous_approvals_share_one_review_then_standard_decision_can_confirm(pickup_candidate):
    from concurrent.futures import ThreadPoolExecutor

    from core.pickup_review_handoff import send_pickup_to_review

    client, db, video_id, candidate_id = pickup_candidate
    lead = db.get_pickup_detail_candidate(candidate_id)
    owner = db.get_user_by_username("enforcer_test")

    def send():
        return send_pickup_to_review(
            db, candidate_id, owner["id"], expected_outcome="pending",
            expected_processing_run_id=lead["processing_run_id"], notes="Inspect the source interval.",
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(send) for _ in range(2)]
        first, second = [future.result() for future in futures]
    assert {first["idempotent"], second["idempotent"]} == {False, True}
    assert first["review_id"] == second["review_id"]
    [review] = db.list_review_items_for_video(video_id, status=None)
    assert review["status"] == "pending"
    assert db.list_violation_rows_for_video(video_id) == []

    decision = client.post(f"/api/review-queue/{review['id']}/decision", json={
        "decision": "confirm_proposed",
        "reason": "Test reviewer inspected the source and confirmed the proposed rule.",
    })
    assert decision.status_code == 200, decision.get_json()
    assert db.get_review_item(review["id"])["status"] == "confirmed"
    assert len(db.list_violation_rows_for_video(video_id)) == 1


def test_send_rolls_back_if_audit_write_fails(pickup_candidate, monkeypatch):
    from core.pickup_review_handoff import send_pickup_to_review

    _client, db, video_id, candidate_id = pickup_candidate
    lead = db.get_pickup_detail_candidate(candidate_id)
    owner = db.get_user_by_username("enforcer_test")

    def fail_audit(*args, **kwargs):
        raise RuntimeError("audit service failed")

    monkeypatch.setattr(db, "insert_video_history_event", fail_audit)
    with pytest.raises(RuntimeError, match="audit service failed"):
        send_pickup_to_review(
            db, candidate_id, owner["id"], expected_outcome="pending",
            expected_processing_run_id=lead["processing_run_id"], notes=None,
        )
    assert db.get_pickup_detail_candidate(candidate_id)["human_outcome"] == "pending"
    assert db.list_review_items_for_video(video_id, status=None) == []
