"""Tests for upload handling: disk-space guard, size limit, file_size persisted."""

from __future__ import annotations

import io
import threading
from concurrent.futures import ThreadPoolExecutor
from collections import namedtuple

import pytest

from core import upload as upload_mod
from core.upload import (
    check_disk_space,
    format_file_size,
    validate_upload,
)
from core.upload import UploadError

try:
    from werkzeug.datastructures import FileStorage
except Exception:  # pragma: no cover - older werkzeug
    FileStorage = None


def _fake_usage(free):
    return namedtuple("Usage", ["total", "used", "free"])(free * 2, free, free)


class TestDiskSpaceGuard:
    def test_raises_when_insufficient(self, monkeypatch):
        # 10 MB free, but we want 1000 MB + 500 MB headroom.
        monkeypatch.setattr(upload_mod.shutil, "disk_usage", lambda p: _fake_usage(10 * 1024 * 1024))
        with pytest.raises(UploadError):
            check_disk_space(1000 * 1024 * 1024)

    def test_passes_when_sufficient(self, monkeypatch):
        # 5 GB free, need 500 MB + 500 MB headroom.
        monkeypatch.setattr(upload_mod.shutil, "disk_usage", lambda p: _fake_usage(5 * 1024 * 1024 * 1024))
        # Should not raise.
        check_disk_space(500 * 1024 * 1024)

    def test_headroom_configurable(self, monkeypatch):
        monkeypatch.setenv("UPLOAD_DISK_HEADROOM_MB", "10")
        monkeypatch.setattr(upload_mod.shutil, "disk_usage", lambda p: _fake_usage(200 * 1024 * 1024))
        # 100 MB needed + 10 MB headroom = 110 MB, well under 200 MB free.
        check_disk_space(100 * 1024 * 1024)


class TestSizeLimit:
    def test_default_limit_allows_three_gibibyte_uploads(self):
        # Regression: leaving the old 500 MiB default rejects approved 3 GiB videos.
        assert upload_mod.config.MAX_UPLOAD_MB == 3072
        assert upload_mod.config.MAX_CONTENT_LENGTH == 3072 * 1024 * 1024

    def test_rejects_over_max(self, monkeypatch):
        storage = FileStorage(stream=io.BytesIO(b"xx"), filename="big.mp4", content_length=1)
        with pytest.raises(UploadError):
            validate_upload(storage, 1)

    def test_admin_limit_applies_per_video_to_existing_sessions(self, enforcer_client, test_db, monkeypatch, tmp_path):
        import app as flask_app
        from core import auth

        monkeypatch.setattr(upload_mod, "check_disk_space", lambda *args, **kwargs: None)
        monkeypatch.setattr(upload_mod.config, "UPLOAD_FOLDER", str(tmp_path))
        monkeypatch.setattr(flask_app, "_extract_uploaded_video_frame", lambda *args: None)
        test_db.create_user("upload_admin", auth.hash_password("upload-test-admin"), role="admin")
        admin = flask_app.app.test_client()
        admin.post("/login", data={"username": "upload_admin", "password": "upload-test-admin"})
        assert enforcer_client.post("/api/settings", json={"max_upload_mb": 1}).status_code == 403
        rejected = admin.post("/api/settings", json={"max_upload_mb": upload_mod.config.MAX_UPLOAD_MB + 1})
        assert rejected.status_code == 400
        assert admin.post("/api/settings", json={"max_upload_mb": 2}).status_code == 200

        def upload(name, size):
            return enforcer_client.post(
                "/api/upload-video",
                data={"video": (io.BytesIO(b"x" * size), name)},
                content_type="multipart/form-data",
            )

        assert upload("before-change.mp4", upload_mod.MIB + 1).status_code == 200
        assert admin.post("/api/settings", json={"max_upload_mb": 1}).status_code == 200
        assert test_db.get_setting("max_upload_mb") == "1"
        assert enforcer_client.get("/api/upload-video/limit").get_json() == {"max_upload_mb": 1}
        assert b"Max 1 MiB per video" in enforcer_client.get("/live-monitor").data
        rejected = upload("over-limit.mp4", upload_mod.MIB + 1)
        assert rejected.status_code == 413
        assert rejected.get_json()["max_upload_mb"] == 1
        assert not (tmp_path / "over-limit.mp4").exists()
        assert upload("below-limit.mp4", upload_mod.MIB - 1).status_code == 200
        exact = upload("exact-limit.mp4", upload_mod.MIB)
        assert exact.status_code == 200
        assert exact.get_json()["video"]["file_size_bytes"] == upload_mod.MIB
        assert (tmp_path / "before-change.mp4").exists()

    def test_delete_during_frame_extraction_cleans_late_preview(self, client, test_db, monkeypatch, tmp_path):
        import app as flask_app
        from core import auth

        monkeypatch.setattr(upload_mod.config, "UPLOAD_FOLDER", str(tmp_path / "uploads"))
        monkeypatch.setattr(upload_mod.config, "FRAMES_FOLDER", str(tmp_path / "frames"))
        monkeypatch.setattr(upload_mod.config, "EVIDENCE_FOLDER", str(tmp_path / "evidence"))
        monkeypatch.setattr(upload_mod.config, "ANNOTATED_FOLDER", str(tmp_path / "annotated"))
        source = tmp_path / "uploads" / "unannotated.mp4"
        source.parent.mkdir()
        source.write_bytes(b"disposable video")
        (tmp_path / "frames").mkdir()
        test_db.create_user("delete_admin", auth.hash_password("delete-test-admin"), role="admin")
        client.post("/login", data={"username": "delete_admin", "password": "delete-test-admin"})
        video_id = test_db.insert_video(filename=source.name, filepath=str(source), status="uploaded")
        frame = flask_app.frame_path_for_video(video_id)
        started = threading.Event()
        resume = threading.Event()

        def extract(_path, _video_id):
            started.set()
            assert resume.wait(timeout=10)
            frame.write_bytes(b"late preview")
            return str(frame)

        monkeypatch.setattr(flask_app, "extract_first_frame", extract)
        with ThreadPoolExecutor(max_workers=1) as pool:
            worker = pool.submit(flask_app._extract_uploaded_video_frame, video_id, str(source), None)
            try:
                assert started.wait(timeout=5)
                response = client.delete(f"/api/videos/{video_id}", json={"confirm_filename": source.name})
                assert response.status_code == 200
            finally:
                resume.set()
            worker.result(timeout=5)

        assert test_db.get_video(video_id) is None
        assert not source.exists()
        assert not frame.exists()
        assert video_id not in flask_app._uploaded_frame_jobs


class TestFormatFileSize:
    def test_bytes_kb_mb(self):
        assert format_file_size(500) == "500 B"
        assert format_file_size(2048) == "2.0 KB"
        assert format_file_size(5 * 1024 * 1024) == "5.0 MB"


@pytest.mark.skipif(FileStorage is None, reason="werkzeug not available")
class TestSaveAndPersist:
    def test_save_video_file_writes_and_disk_check_called(self, tmp_path, monkeypatch):
        # Avoid real disk pre-check blowing up on tiny sandbox fs.
        monkeypatch.setattr(upload_mod, "check_disk_space", lambda *a, **k: None)
        monkeypatch.setattr(upload_mod.config, "UPLOAD_FOLDER", str(tmp_path))

        data = b"\x00\x01binarycontent"
        storage = FileStorage(stream=io.BytesIO(data), filename="clip.mp4", content_type="video/mp4")

        name, path = upload_mod.save_video_file(storage)
        assert name == "clip.mp4"
        import os

        assert os.path.getsize(path) == len(data)

    def test_concurrent_colliding_names_allocate_distinct_files_without_overwriting(self, tmp_path, monkeypatch):
        monkeypatch.setattr(upload_mod, "check_disk_space", lambda *a, **k: None)
        monkeypatch.setattr(upload_mod.config, "UPLOAD_FOLDER", str(tmp_path))
        save_barrier = threading.Barrier(2)

        class BarrierStorage:
            def __init__(self, data):
                self.filename = "same.mp4"
                self.content_length = len(data)
                self.stream = io.BytesIO(data)

            def save(self, target):
                # Both requests reach the write together. Before exclusive
                # allocation, both had already selected the same free path.
                save_barrier.wait(timeout=5)
                if hasattr(target, "write"):
                    target.write(self.stream.read())
                else:
                    with open(target, "wb") as handle:
                        handle.write(self.stream.read())

        first = BarrierStorage(b"first-bytes")
        second = BarrierStorage(b"second-bytes")
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(upload_mod.save_video_file, (first, second)))

        by_bytes = {open(path, "rb").read(): name for name, path in results}
        assert len({path for _name, path in results}) == 2
        assert set(by_bytes) == {b"first-bytes", b"second-bytes"}
        assert len({name for name, _path in results}) == 2

    def test_failed_save_removes_partial_exclusive_file(self, tmp_path, monkeypatch):
        monkeypatch.setattr(upload_mod, "check_disk_space", lambda *a, **k: None)
        monkeypatch.setattr(upload_mod.config, "UPLOAD_FOLDER", str(tmp_path))

        class BrokenStorage:
            filename = "broken.mp4"
            content_length = 10

            @staticmethod
            def save(target):
                target.write(b"partial")
                raise OSError("write failed")

        with pytest.raises(OSError):
            upload_mod.save_video_file(BrokenStorage())
        assert list(tmp_path.iterdir()) == []

    def test_database_rollback_removes_unregistered_upload(
        self, enforcer_client, monkeypatch, tmp_path
    ):
        import app as flask_app

        monkeypatch.setattr(upload_mod, "check_disk_space", lambda *a, **k: None)
        monkeypatch.setattr(upload_mod.config, "UPLOAD_FOLDER", str(tmp_path))

        def fail_insert(**_kwargs):
            raise RuntimeError("database transaction rolled back")

        monkeypatch.setattr(flask_app.db, "insert_video", fail_insert)
        response = enforcer_client.post(
            "/api/upload-video",
            data={"video": (io.BytesIO(b"video-bytes"), "rollback.mp4")},
            content_type="multipart/form-data",
        )

        assert response.status_code == 500
        assert list(tmp_path.iterdir()) == []

    def test_ambiguous_committed_upload_keeps_registered_file(
        self, enforcer_client, test_db, monkeypatch, tmp_path
    ):
        import app as flask_app

        monkeypatch.setattr(upload_mod, "check_disk_space", lambda *a, **k: None)
        monkeypatch.setattr(upload_mod.config, "UPLOAD_FOLDER", str(tmp_path))
        insert_video = flask_app.db.insert_video

        def commit_then_raise(**kwargs):
            insert_video(**kwargs)
            raise RuntimeError("connection dropped after commit")

        monkeypatch.setattr(flask_app.db, "insert_video", commit_then_raise)
        response = enforcer_client.post(
            "/api/upload-video",
            data={"video": (io.BytesIO(b"committed-video"), "committed.mp4")},
            content_type="multipart/form-data",
        )

        assert response.status_code == 500
        saved = list(tmp_path.iterdir())
        assert len(saved) == 1
        assert saved[0].read_bytes() == b"committed-video"
        assert test_db.video_filepath_is_registered(str(saved[0].resolve())) is True

    def test_insert_video_persists_file_size(self, test_db):
        vid = test_db.insert_video(
            filename="clip.mp4",
            filepath="/tmp/clip.mp4",
            status="uploaded",
            file_size_bytes=123456,
        )
        row = test_db.get_video(vid)
        assert row["file_size_bytes"] == 123456

    def test_insert_video_null_file_size(self, test_db):
        vid = test_db.insert_video(filename="c.mp4", filepath="/tmp/c.mp4", status="uploaded")
        row = test_db.get_video(vid)
        assert row["file_size_bytes"] is None
