"""Motorcycle detail review API: access control, no confirm route, UI page."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.motorcycle_detail import DETAIL_SELECTOR_VERSION


@pytest.fixture
def detail_env(tmp_path, monkeypatch):
    """Patched evidence root + Flask app bound to a temporary database."""
    import config

    root = tmp_path / "evidence"
    monkeypatch.setattr("core.evidence.EVIDENCE_FOLDER", str(root))
    monkeypatch.setattr(config, "EVIDENCE_FOLDER", str(root))
    monkeypatch.setattr(
        "core.motorcycle_detail_scan.resolve_detail_evidence_path",
        _resolve_with(config.EVIDENCE_FOLDER),
    )
    return root


def _resolve_with(evidence_root):
    base = Path(evidence_root).resolve()

    def resolve(stored_path):
        if not stored_path:
            return None
        candidate = Path(str(stored_path))
        if not candidate.is_absolute():
            import config as cfg

            candidate = Path(cfg.BASE_DIR) / candidate
        try:
            resolved = candidate.resolve()
        except OSError:
            return None
        if resolved == base or base not in resolved.parents:
            return None
        return resolved if resolved.is_file() else None

    return resolve


def _seed(test_db, video_id, *, run_key="run_9", occurrence_key="t7g1"):
    root = Path(__import__("config").EVIDENCE_FOLDER) / "detail" / run_key / occurrence_key
    root.mkdir(parents=True, exist_ok=True)
    scene = root / "scene_f1.jpg"
    crop = root / "crop_f1.jpg"
    assert cv2.imwrite(str(scene), np.full((480, 640, 3), 40, dtype=np.uint8))
    assert cv2.imwrite(str(crop), np.full((120, 90, 3), 80, dtype=np.uint8))
    frames = [
        {
            "index": 1,
            "frame_number": 10,
            "timestamp_sec": 1.0,
            "scene_path": str(scene),
            "crop_path": str(crop),
            "crop": {"x": 100, "y": 50, "w": 90, "h": 120},
            "scan_scale_x": 1.0,
            "scan_scale_y": 1.0,
            "detection_bbox": {"x": 110.0, "y": 80.0, "w": 40.0, "h": 60.0},
            "rider_bbox": None,
            "score": {"total": 0.66, "components": {"sharpness": 0.5}, "reasons": []},
            "size_bytes": 2048,
            "overlay_path": None,
        }
    ]
    return test_db.upsert_motorcycle_detail_candidate(
        video_id=video_id,
        run_key=run_key,
        track_id=7,
        occurrence_index=1,
        occurrence_key=occurrence_key,
        selector_version=DETAIL_SELECTOR_VERSION,
        processing_run_id=9,
        frame_number=10,
        timestamp_sec=1.0,
        frame_score=0.66,
        score_breakdown_json=json.dumps({"sharpness": 0.5}),
        frame_count=1,
        frames_json=json.dumps(frames),
        source_width=640,
        source_height=480,
    )


@pytest.fixture
def seeded(test_db, detail_env):
    video_id = test_db.insert_video("api.mp4", "/tmp/api.mp4", status="processed")
    return video_id, _seed(test_db, video_id)


def _logged_in_client(username, password):
    """Fresh Flask test client logged in through the real /login route."""
    from core import auth
    from database import db

    import app as flask_app

    flask_app.app.config["TESTING"] = True
    flask_app.app.config["WTF_CSRF_ENABLED"] = False
    client = flask_app.app.test_client()
    client.post("/login", data={"username": username, "password": password})
    return client


def _create_user(username, password, role):
    import bcrypt
    from database import db

    hash_pw = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    db.create_user(username, hash_pw, role=role)
    return _logged_in_client(username, password)


@pytest.fixture
def detail_enforcer(seeded):
    """Enforcer client created *after* the schema exists (no forced re-init)."""
    client = _create_user("detail_enforcer", "enforcer-pass-1", "enforcer")
    from database import db
    owner = db.get_user_by_username("detail_enforcer")
    with db.db_session() as conn:
        conn.execute("UPDATE videos SET uploaded_by = ? WHERE id = ?", (owner["id"], seeded[0]))
    return client


@pytest.fixture
def detail_viewer(seeded):
    """Viewer client used to prove the role gate on the detail routes."""
    return _create_user("detail_viewer", "viewer-pass-1", "viewer")


# ---------------------------------------------------------------------------
# Access control
# ---------------------------------------------------------------------------


class TestAccessControl:
    def test_page_requires_login(self, client, seeded):
        assert client.get("/motorcycle-detail-review").status_code in (302, 401)

    def test_page_requires_enforcer(self, detail_viewer, seeded):
        assert detail_viewer.get("/motorcycle-detail-review").status_code in (302, 403)

    def test_enforcer_sees_the_page_and_the_pending_candidate(self, detail_enforcer, seeded):
        response = detail_enforcer.get("/motorcycle-detail-review")
        assert response.status_code == 200
        body = response.get_data(as_text=True)
        assert "Motorcycle Detail Review" in body
        assert "human confirmation is required" in body.lower()
        assert "t7g1" in body

    def test_list_api_requires_authentication(self, client, seeded):
        assert client.get("/api/motorcycle-detail-review").status_code in (302, 401)

    def test_list_api_returns_candidates_with_evidence_urls(self, detail_enforcer, seeded):
        payload = detail_enforcer.get("/api/motorcycle-detail-review").get_json()
        assert payload["success"] is True
        assert payload["total"] == 1
        item = payload["items"][0]
        assert item["occurrence_key"] == "t7g1"
        assert item["scan_state"] == "queued"
        assert item["can_confirm"] is False
        assert item["frames"][0]["scene_url"].startswith("/api/motorcycle-detail-review/")
        assert item["frames"][0]["crop_url"]

    def test_list_api_rejects_unknown_filters(self, detail_enforcer, seeded):
        assert detail_enforcer.get(
            "/api/motorcycle-detail-review?scan_state=bogus"
        ).status_code == 400

    def test_enforcer_sees_shared_live_camera_candidate(self, detail_enforcer, test_db, seeded):
        candidate_id = _seed(
            test_db, None, run_key="camera_7_session_live", occurrence_key="live-track-7"
        )

        response = detail_enforcer.get("/api/motorcycle-detail-review")

        assert response.status_code == 200
        payload = response.get_json()
        assert payload["total"] == 2
        item = next(row for row in payload["items"] if row["id"] == candidate_id)
        assert item["video_id"] is None
        assert item["video_name"] == "Live Camera"
        detail = detail_enforcer.get(f"/api/motorcycle-detail-review/{candidate_id}")
        assert detail.status_code == 200

    def test_viewer_cannot_confirm_motorcycle_case(self, detail_viewer, seeded):
        _, candidate_id = seeded
        response = detail_viewer.post(
            f"/api/motorcycle-detail-review/{candidate_id}/confirm-no-helmet",
            json={"reason": "checked"},
        )
        assert response.status_code in (302, 403)

    def test_candidate_without_gated_linked_review_cannot_confirm(self, detail_enforcer, seeded):
        _, candidate_id = seeded
        response = detail_enforcer.post(
            f"/api/motorcycle-detail-review/{candidate_id}/confirm-no-helmet",
            json={"reason": "checked"},
        )
        assert response.status_code == 409
        assert detail_enforcer.get(
            "/api/motorcycle-detail-review?outcome=confirmed"
        ).status_code == 400

    def test_evidence_route_requires_enforcer(self, detail_viewer, seeded):
        _, candidate_id = seeded
        assert detail_viewer.get(
            f"/api/motorcycle-detail-review/{candidate_id}/evidence/scene?index=1"
        ).status_code in (302, 403)

    def test_enforcer_can_read_scene_and_crop_evidence(self, detail_enforcer, seeded):
        _, candidate_id = seeded
        for kind in ("scene", "crop"):
            response = detail_enforcer.get(
                f"/api/motorcycle-detail-review/{candidate_id}/evidence/{kind}?index=1"
            )
            assert response.status_code == 200
            assert response.data[:2] == b"\xff\xd8"  # JPEG magic

    def test_evidence_route_ignores_an_unknown_index(self, detail_enforcer, seeded):
        _, candidate_id = seeded
        response = detail_enforcer.get(
            f"/api/motorcycle-detail-review/{candidate_id}/evidence/scene?index=2"
        )
        assert response.status_code == 404

    def test_evidence_route_rejects_an_unknown_kind(self, detail_enforcer, seeded):
        _, candidate_id = seeded
        response = detail_enforcer.get(
            f"/api/motorcycle-detail-review/{candidate_id}/evidence/clip"
        )
        assert response.status_code == 404

    def test_gated_positive_scan_can_be_explicitly_confirmed_into_case(self, detail_enforcer, seeded, test_db):
        video_id, candidate_id = seeded
        run_id = test_db.create_processing_run(video_id, json.dumps(["No Helmet"]))
        test_db.start_processing_run(run_id)
        test_db.finish_processing_run(run_id)
        with test_db.db_session() as conn:
            conn.execute("UPDATE motorcycle_detail_candidates SET processing_run_id = ? WHERE id = ?", (run_id, candidate_id))
        observations = {
            "scan": {"contract": "md-detail-4c-v1", "class_map": {"3": "no_helmet"}},
            "frames": [
                {"index": index, "detections": [{"class_label": "no_helmet", "evidence_limited": False}]}
                for index in (1, 2)
            ],
        }
        test_db.finish_motorcycle_detail_scan(
            candidate_id=candidate_id,
            observations_json=json.dumps(observations),
            association_json=json.dumps({"helmet": {"state": "uncovered_head"}, "rider": {"state": "associated"}}),
            uncertainty_json="[]", scan_model="md4c:test", scan_class_map_json="[]",
            no_helmet_review_candidate={
                "confidence": 0.8, "detection_confidence": 0.8, "violation_confidence": 0.8,
                "frame_number": 10, "timestamp_sec": 1.0, "evidence_path": str(detail_env_path(test_db, candidate_id)),
                "reason_log": "Two positive review frames.",
            },
        )
        item = detail_enforcer.get("/api/motorcycle-detail-review").get_json()["items"][0]
        assert item["can_confirm"] is True
        denied_without_reason = detail_enforcer.post(
            f"/api/motorcycle-detail-review/{candidate_id}/confirm-no-helmet", json={"reason": " "}
        )
        assert denied_without_reason.status_code == 400
        confirmed = detail_enforcer.post(
            f"/api/motorcycle-detail-review/{candidate_id}/confirm-no-helmet",
            json={"reason": "Reviewed two clear associated rider frames."},
        )
        assert confirmed.status_code == 200, confirmed.get_json()
        assert confirmed.get_json()["creates_case"] is True
        assert confirmed.get_json()["violation_id"]


def detail_env_path(test_db, candidate_id):
    row = test_db.get_motorcycle_detail_candidate(candidate_id)
    return json.loads(row["frames_json"])[0]["scene_path"]


def test_multiple_motorcycle_proposals_are_independent_and_no_violation_is_exclusive(
    detail_enforcer, seeded, test_db, monkeypatch, tmp_path,
):
    import config
    from database.review_revision import motorcycle_detail_review_revision

    video_id, candidate_id = seeded
    source = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    assert writer.isOpened()
    try:
        for frame_number in range(80):
            writer.write(np.full((48, 64, 3), 3 * frame_number, dtype=np.uint8))
    finally:
        writer.release()
    monkeypatch.setattr(config, "UPLOAD_FOLDER", str(tmp_path))
    frames = json.loads(test_db.get_motorcycle_detail_candidate(candidate_id)["frames_json"])
    frames[0].update(frame_number=40, timestamp_sec=4.0)
    with test_db.db_session() as conn:
        conn.execute("UPDATE videos SET filepath = ? WHERE id = ?", (str(source), video_id))
        conn.execute(
            "UPDATE motorcycle_detail_candidates SET frame_number = ?, timestamp_sec = ?, frames_json = ? WHERE id = ?",
            (40, 4.0, json.dumps(frames), candidate_id),
        )
    run_id = test_db.create_processing_run(video_id, "[]")
    test_db.start_processing_run(run_id)
    test_db.finish_processing_run(run_id)
    with test_db.db_session() as conn:
        conn.execute(
            "UPDATE motorcycle_detail_candidates SET processing_run_id = ? WHERE id = ?",
            (run_id, candidate_id),
        )

    attempted = []
    monkeypatch.setattr(
        "core.plate_runtime.queue_detail_review_ocr",
        lambda _adapter, review_id, _row, *, kind: attempted.append(review_id),
    )
    url = f"/api/motorcycle-detail-review/{candidate_id}/decision"

    def submit(choices, *, send):
        row = test_db.get_motorcycle_detail_candidate(candidate_id)
        return detail_enforcer.post(url, json={
            "choices": choices, "human_confirmed": True, "send_to_review": send,
            "expected_outcome": row["human_outcome"],
            "expected_revision": motorcycle_detail_review_revision(row),
        })

    mixed = submit(["no_violation", "no_helmet"], send=True)
    assert mixed.status_code == 400
    assert test_db.list_review_items_for_video(video_id, status=None) == []

    from database import db
    insert = db.insert_review_queue

    def reject_mirror(**kwargs):
        if kwargs["violation_type"] == "No Side Mirror":
            raise ValueError("Test failure while inserting the second proposal")
        return insert(**kwargs)

    with monkeypatch.context() as failure:
        failure.setattr(db, "insert_review_queue", reject_mirror)
        assert submit(["no_helmet", "no_side_mirror"], send=True).status_code == 404
    assert attempted == []
    assert test_db.get_motorcycle_detail_candidate(candidate_id)["human_outcome"] == "pending"
    assert test_db.list_review_items_for_video(video_id, status=None) == []

    proposed = submit(["no_helmet", "no_side_mirror"], send=True)
    assert proposed.status_code == 200, proposed.json
    review_ids = proposed.json["review_ids"]
    assert len(review_ids) == len(set(review_ids)) == 2
    assert attempted == review_ids
    assert {test_db.get_review_item(rid)["violation_type"] for rid in review_ids} == {
        "No Helmet", "No Side Mirror",
    }
    assert all(test_db.get_review_item(rid)["status"] == "pending" for rid in review_ids)
    clip, = {test_db.get_review_item(rid)["evidence_clip_path"] for rid in review_ids}
    assert clip, "Motorcycle proposals must carry a short evidence clip"
    queue = detail_enforcer.get("/api/review-queue").json["items"]
    items = {item["id"]: item for item in queue}
    source_still = Path(frames[0]["scene_path"]).read_bytes()
    for review_id in review_ids:
        raw_url = items[review_id]["raw_evidence_url"]
        assert raw_url.endswith("/evidence/raw-scene")
        raw = detail_enforcer.get(raw_url)
        try:
            assert raw.status_code == 200
            assert raw.data == source_still
        finally:
            raw.close()
        response = detail_enforcer.get(f"/api/review-queue/{review_id}/evidence/clip")
        try:
            assert response.status_code == 200
            assert response.mimetype == "video/mp4"
        finally:
            response.close()

    capture = cv2.VideoCapture(str(Path(config.BASE_DIR) / clip))
    try:
        assert capture.isOpened()
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) / capture.get(cv2.CAP_PROP_FPS) == pytest.approx(6.1)
        ok, first_frame = capture.read()
        assert ok and first_frame.mean() == pytest.approx(30, abs=8)
    finally:
        capture.release()

    # Re-sending an older pending proposal supplies the missing clip in place.
    with test_db.db_session() as conn:
        conn.execute("UPDATE review_queue SET evidence_clip_path = NULL WHERE id = ?", (review_ids[0],))
    assert submit(["no_helmet", "no_side_mirror"], send=True).json["review_ids"] == review_ids
    assert test_db.get_review_item(review_ids[0])["evidence_clip_path"] == clip
    assert len(test_db.list_review_items_for_video(video_id, status="pending")) == 2

    closed = submit(["no_violation"], send=False)
    assert closed.status_code == 200, closed.json
    assert test_db.list_review_items_for_video(video_id, status="pending") == []
    assert test_db.list_violation_rows_for_video(video_id) == []


@pytest.mark.parametrize("scan_state,evidence_available,choice", [
    ("ready", True, "no_side_mirror"), ("queued", True, "no_side_mirror"),
    ("failed", True, "no_side_mirror"), ("scanning", True, "no_side_mirror"),
    ("queued", False, "no_side_mirror"), ("queued", True, "no_violation"),
])
def test_manual_motorcycle_review_uses_saved_evidence(
    detail_enforcer, seeded, test_db, monkeypatch, scan_state, evidence_available, choice,
):
    from database.review_revision import motorcycle_detail_review_revision

    video_id, candidate_id = seeded
    run_id = test_db.create_processing_run(video_id, json.dumps(["No Side Mirror"]))
    test_db.start_processing_run(run_id)
    test_db.finish_processing_run(run_id)
    with test_db.db_session() as conn:
        conn.execute(
            "UPDATE motorcycle_detail_candidates SET processing_run_id = ?, scan_state = ? WHERE id = ?",
            (run_id, scan_state, candidate_id),
        )
    row = test_db.get_motorcycle_detail_candidate(candidate_id)
    if not evidence_available:
        Path(json.loads(row["frames_json"])[0]["scene_path"]).unlink()
    calls = []

    def queue(adapter, review_id, lead, *, kind):
        assert adapter.get_review_item(review_id)["status"] == "pending"
        calls.append((review_id, lead["id"], kind))

    monkeypatch.setattr("core.plate_runtime.queue_detail_review_ocr", queue)
    url = f"/api/motorcycle-detail-review/{candidate_id}"
    assert detail_enforcer.get(url).json["item"]["can_review_saved_evidence"] is evidence_available
    payload = {
        "choice": choice, "human_confirmed": True, "send_to_review": choice != "no_violation",
        "expected_revision": motorcycle_detail_review_revision(row), "expected_outcome": "pending",
    }
    if scan_state != "ready" and payload["send_to_review"]:
        direct_confirmation = detail_enforcer.post(f"{url}/decision", json={**payload, "send_to_review": False})
        assert direct_confirmation.status_code == 409
        assert test_db.list_review_items_for_video(video_id, status=None) == []
    response = detail_enforcer.post(f"{url}/decision", json=payload)
    if not evidence_available:
        assert response.status_code == 409
        assert "saved source frame" in response.json["error"]
        assert calls == []
        assert test_db.list_review_items_for_video(video_id, status=None) == []
        return
    assert response.status_code == 200, response.json
    review_id = response.json["review_id"]
    assert test_db.list_violation_rows_for_video(video_id) == []
    if choice == "no_violation":
        assert response.json["creates_case"] is False
        assert test_db.get_review_item(review_id)["status"] != "pending"
        assert calls == []
        return
    assert calls == [(review_id, candidate_id, "motorcycle")]
    assert test_db.get_motorcycle_detail_no_helmet_review(candidate_id)["id"] == review_id
    assert test_db.get_review_item(review_id)["violation_type"] == "No Side Mirror"

    def test_evidence_outside_the_private_root_is_refused(self, detail_enforcer, test_db, detail_env):
        owner = test_db.get_user_by_username("detail_enforcer")
        video_id = test_db.insert_video("leak.mp4", "/tmp/leak.mp4", status="processed", uploaded_by=owner["id"])
        outside = detail_env.parent / "outside.jpg"
        assert cv2.imwrite(str(outside), np.full((10, 10, 3), 1, dtype=np.uint8))
        candidate_id = _seed(test_db, video_id, run_key="run_leak", occurrence_key="t1g1")
        row = test_db.get_motorcycle_detail_candidate(candidate_id)
        frames = json.loads(row["frames_json"])
        frames[0]["scene_path"] = str(outside)
        with test_db.db_session() as conn:
            conn.execute(
                "UPDATE motorcycle_detail_candidates SET frames_json = ? WHERE id = ?",
                (json.dumps(frames), candidate_id),
            )
        response = detail_enforcer.get(
            f"/api/motorcycle-detail-review/{candidate_id}/evidence/scene?index=1"
        )
        assert response.status_code == 404


# ---------------------------------------------------------------------------
# Outcome recording and the deliberate absence of a confirm action
# ---------------------------------------------------------------------------


class TestOutcomeEndpoint:
    def test_outcome_requires_enforcer(self, detail_viewer, seeded):
        _, candidate_id = seeded
        response = detail_viewer.post(
            f"/api/motorcycle-detail-review/{candidate_id}/outcome",
            json={"outcome": "reviewed"},
        )
        assert response.status_code in (302, 403)

    @pytest.mark.parametrize("outcome", ["reviewed", "dismissed", "uncertain"])
    def test_allowed_outcomes_are_accepted(self, detail_enforcer, seeded, outcome):
        _, candidate_id = seeded
        response = detail_enforcer.post(
            f"/api/motorcycle-detail-review/{candidate_id}/outcome",
            json={"outcome": outcome, "notes": "checked crop"},
        )
        assert response.status_code == 200
        assert response.get_json()["outcome"] == outcome

    def test_stale_second_reviewer_receives_conflict(self, detail_enforcer, seeded, test_db):
        _video_id, candidate_id = seeded
        path = f"/api/motorcycle-detail-review/{candidate_id}/outcome"
        first = detail_enforcer.post(path, json={
            "outcome": "reviewed", "expected_outcome": "pending"
        })
        assert first.status_code == 200
        assert first.get_json()["reviewed_at"]
        assert first.get_json()["reviewer_name"]
        stale = detail_enforcer.post(path, json={
            "outcome": "uncertain", "expected_outcome": "pending"
        })
        assert stale.status_code == 409
        assert test_db.get_motorcycle_detail_candidate(candidate_id)["human_outcome"] == "reviewed"

    def test_full_revision_blocks_same_outcome_review_overwrites_and_aba(
        self, detail_enforcer, seeded, test_db
    ):
        _video_id, candidate_id = seeded
        second_reviewer = _create_user("detail_reviewer_two", "enforcer-pass-2", "enforcer")
        path = f"/api/motorcycle-detail-review/{candidate_id}/outcome"
        listed = detail_enforcer.get("/api/motorcycle-detail-review?outcome=pending").get_json()
        initial = next(item for item in listed["items"] if item["id"] == candidate_id)
        rev0 = initial["review_revision"]
        assert len(rev0) == 64

        first = detail_enforcer.post(path, json={
            "outcome": "uncertain", "notes": "first reviewer notes", "expected_revision": rev0,
        })
        assert first.status_code == 200
        saved = test_db.get_motorcycle_detail_candidate(candidate_id)
        rev1 = first.get_json()["review_revision"]
        assert rev1 != rev0
        saved_by = saved["reviewed_by"]
        saved_at = saved["reviewed_at"]

        # A byte-for-byte retry after a lost response is stale: reload is the
        # defined reconciliation path and persisted attribution is unchanged.
        replay = detail_enforcer.post(path, json={
            "outcome": "uncertain", "notes": "first reviewer notes", "expected_revision": rev0,
        })
        assert replay.status_code == 409
        # Same outcome is not enough to let a second reviewer replace notes.
        same_outcome = second_reviewer.post(path, json={
            "outcome": "uncertain", "notes": "second reviewer notes", "expected_revision": rev0,
        })
        # The other account cannot inspect or compare-and-set this private candidate.
        assert same_outcome.status_code == 404
        saved_after_conflicts = test_db.get_motorcycle_detail_candidate(candidate_id)
        assert saved_after_conflicts["reviewed_by"] == saved_by
        assert saved_after_conflicts["reviewed_at"] == saved_at
        assert saved_after_conflicts["reviewer_notes"] == "first reviewer notes"

        # Current revision may change outcome; old token cannot perform ABA.
        changed = detail_enforcer.post(path, json={
            "outcome": "reviewed", "notes": "updated reviewer notes", "expected_revision": rev1,
        })
        assert changed.status_code == 200
        aba = detail_enforcer.post(path, json={
            "outcome": "uncertain", "notes": "first reviewer notes", "expected_revision": rev0,
        })
        assert aba.status_code == 409
        current = test_db.get_motorcycle_detail_candidate(candidate_id)
        assert current["human_outcome"] == "reviewed"
        assert current["reviewed_by"] == saved_by
        assert current["reviewer_notes"] == "updated reviewer notes"

    def test_success_response_uses_snapshot_written_by_its_transaction(
        self, detail_enforcer, seeded, test_db, monkeypatch
    ):
        """A later reviewer must not leak metadata into the first response."""
        from database import db
        from database.review_revision import motorcycle_detail_review_revision

        _video_id, candidate_id = seeded
        path = f"/api/motorcycle-detail-review/{candidate_id}/outcome"
        initial = detail_enforcer.get("/api/motorcycle-detail-review?outcome=pending").get_json()
        row = next(item for item in initial["items"] if item["id"] == candidate_id)
        revision_a = row["review_revision"]
        reviewer_b = test_db.create_user("snapshot_reviewer_b", "hash", role="enforcer")
        real_record = db.record_motorcycle_detail_review
        injected = {"done": False}

        def save_then_interleave(**kwargs):
            saved = real_record(**kwargs)
            if not injected["done"] and kwargs.get("candidate_id") == candidate_id and saved is not False:
                injected["done"] = True
                first = test_db.get_motorcycle_detail_candidate(candidate_id)
                real_record(
                    candidate_id=candidate_id,
                    outcome="uncertain",
                    reviewed_by=reviewer_b,
                    notes="second reviewer saved between response construction steps",
                    expected_revision=motorcycle_detail_review_revision(first),
                )
            return saved

        monkeypatch.setattr(db, "record_motorcycle_detail_review", save_then_interleave)
        response = detail_enforcer.post(path, json={
            "outcome": "reviewed",
            "notes": "first reviewer snapshot",
            "expected_revision": revision_a,
        })
        assert response.status_code == 200
        payload = response.get_json()
        assert payload["outcome"] == "reviewed"
        assert payload["reviewer_notes"] == "first reviewer snapshot"
        assert payload["reviewer_name"] == "detail_enforcer"
        assert payload["review_revision"] != motorcycle_detail_review_revision(
            test_db.get_motorcycle_detail_candidate(candidate_id)
        )

        stale_followup = detail_enforcer.post(path, json={
            "outcome": "dismissed",
            "notes": "must reload before another save",
            "expected_revision": payload["review_revision"],
        })
        assert stale_followup.status_code == 409
        current = test_db.get_motorcycle_detail_candidate(candidate_id)
        assert current["human_outcome"] == "uncertain"
        assert current["reviewed_by"] == reviewer_b
        assert current["reviewer_notes"] == "second reviewer saved between response construction steps"

    def test_confirm_outcome_is_refused(self, detail_enforcer, seeded, test_db):
        _, candidate_id = seeded
        response = detail_enforcer.post(
            f"/api/motorcycle-detail-review/{candidate_id}/outcome",
            json={"outcome": "confirmed"},
        )
        assert response.status_code == 400
        assert "must be reviewed" in response.get_json()["error"]
        assert test_db.get_motorcycle_detail_candidate(candidate_id)["human_outcome"] == "pending"

    def test_unknown_candidate_returns_404(self, detail_enforcer, seeded):
        response = detail_enforcer.post(
            "/api/motorcycle-detail-review/98765/outcome", json={"outcome": "reviewed"}
        )
        assert response.status_code == 404

    def test_outcome_creates_no_violation_or_review_row(self, detail_enforcer, seeded, test_db):
        _, candidate_id = seeded
        detail_enforcer.post(
            f"/api/motorcycle-detail-review/{candidate_id}/outcome",
            json={"outcome": "reviewed"},
        )
        with test_db.db_session() as conn:
            assert conn.execute("SELECT COUNT(*) AS n FROM violations").fetchone()["n"] == 0
            assert conn.execute("SELECT COUNT(*) AS n FROM review_queue").fetchone()["n"] == 0

    def test_no_confirm_route_exists_on_the_detail_queue(self, detail_enforcer, seeded):
        _, candidate_id = seeded
        for path in (
            f"/api/motorcycle-detail-review/{candidate_id}/confirm",
            f"/api/motorcycle-detail-review/{candidate_id}/case",
            f"/api/motorcycle-detail-review/{candidate_id}/violation",
        ):
            assert detail_enforcer.post(path, json={}).status_code == 404

    def test_existing_review_queue_confirm_api_is_unchanged(self, detail_enforcer, test_db):
        owner = test_db.get_user_by_username("detail_enforcer")
        video_id = test_db.insert_video("legacy.mp4", "/tmp/legacy.mp4", status="processed", uploaded_by=owner["id"])
        review_id = test_db.insert_review_queue(
            video_id=video_id,
            track_id=1,
            violation_type="Illegal Parking",
            confidence=0.96,
            frame_number=5,
            vehicle_class="car",
        )
        response = detail_enforcer.get("/api/review-queue?status=pending").get_json()
        assert any(item["id"] == review_id for item in response["items"])
        # The legacy confirm route still exists and is unchanged.
        assert any(
            rule.rule == "/api/review-queue/<int:review_id>/confirm"
            for rule in detail_enforcer.application.url_map.iter_rules()
            if rule.rule.startswith("/api/review-queue")
        )


class TestScanNowEndpoint:
    def test_scan_now_is_refused_while_the_gpu_slot_is_busy(self, detail_enforcer, seeded, monkeypatch):
        import app as flask_app

        monkeypatch.setattr(flask_app, "_detail_gpu_idle", lambda: False)
        response = detail_enforcer.post("/api/motorcycle-detail-review/scan-now")
        assert response.status_code == 409
        assert "GPU slot" in response.get_json()["error"]

    def test_scan_now_runs_one_bounded_batch(self, detail_enforcer, seeded, monkeypatch):
        import app as flask_app

        monkeypatch.setattr(flask_app, "_detail_gpu_idle", lambda: True)
        calls = []

        class _OneShot:
            def run_once(self):
                calls.append(1)
                return {"claimed": 1, "ready": 1}

        monkeypatch.setattr(
            flask_app, "MotorcycleDetailScanner", lambda **kwargs: _OneShot()
        )
        response = detail_enforcer.post("/api/motorcycle-detail-review/scan-now")
        assert response.status_code == 200
        assert response.get_json()["report"]["ready"] == 1
        assert len(calls) == 1


class TestFourClassReviewContract:
    def test_gate_adds_supported_contracts_without_replacing_the_three_class_field(
        self, detail_enforcer, seeded
    ):
        payload = detail_enforcer.get("/api/motorcycle-detail-review").get_json()
        assert payload["gate"]["contract"]["version"] == "md-detail-3c-v1"
        assert payload["gate"]["contract"]["classes"] == [
            "helmet_nut_shell", "helmet_acceptable", "side_mirror"
        ]
        supported = payload["gate"]["supported_contracts"]
        assert [item["version"] for item in supported] == ["md-detail-3c-v1", "md-detail-4c-v1"]
        assert supported[1]["identity_prefix"] == "md4c"
        assert supported[1]["classes"][3] == "no_helmet"
        assert supported[0]["classes"] == payload["gate"]["contract"]["classes"]

    def test_old_rows_and_uncovered_head_outcomes_write_no_violation(
        self, detail_enforcer, seeded, test_db
    ):
        _, candidate_id = seeded
        test_db.claim_motorcycle_detail_scans(10)
        test_db.finish_motorcycle_detail_scan(
            candidate_id=candidate_id,
            observations_json=json.dumps(
                {
                    "scan": {
                        "model": "md4c:row.pt:abc",
                        "contract": "md-detail-4c-v1",
                        "model_kind": "motorcycle_detail_4class",
                        "class_map": {
                            "0": "helmet_nut_shell",
                            "1": "helmet_acceptable",
                            "2": "side_mirror",
                            "3": "no_helmet",
                        },
                    },
                    "frames": [{
                        "index": 1,
                        "detections": [{
                            "class_label": "no_helmet",
                            "class_id": 3,
                            "confidence": 0.8,
                            "source_bbox": [1, 2, 3, 4],
                        }],
                    }],
                }
            ),
            association_json=json.dumps(
                {
                    "rider": {"state": "associated", "source": "main_detector", "rider_track_id": 11},
                    "helmet": {
                        "state": "uncovered_head",
                        "observations": [{"label": "no_helmet", "confidence": 0.8, "box": [1, 2, 3, 4]}],
                        "reasons": [],
                    },
                    "mirror": {"state": "none_visible"},
                }
            ),
            uncertainty_json="[]",
            scan_model="md4c:row.pt:abc",
            scan_class_map_json=json.dumps(
                ["helmet_nut_shell", "helmet_acceptable", "side_mirror", "no_helmet"]
            ),
        )
        payload = detail_enforcer.get("/api/motorcycle-detail-review?outcome=all").get_json()
        item = payload["items"][0]
        assert item["scan_model"].startswith("md4c:")
        assert item["association"]["helmet"]["state"] == "uncovered_head"
        assert item["observations"]["frames"][0]["detections"][0]["class_id"] == 3
        assert item["can_confirm"] is False
        for outcome in ("reviewed", "uncertain", "dismissed"):
            response = detail_enforcer.post(
                f"/api/motorcycle-detail-review/{candidate_id}/outcome", json={"outcome": outcome}
            )
            assert response.status_code == 200
        with test_db.db_session() as conn:
            assert conn.execute("SELECT COUNT(*) AS n FROM violations").fetchone()["n"] == 0
            assert conn.execute("SELECT COUNT(*) AS n FROM review_queue").fetchone()["n"] == 0
            assert conn.execute("SELECT COUNT(*) AS n FROM case_action_events").fetchone()["n"] == 0
