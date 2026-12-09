"""Database adapter interface for pluggable backends.

This module defines the contract used by database.db facade.
Adapters (sqlite today, postgres/supabase in the future) should
implement the same callable surface so application code stays unchanged.
"""

from __future__ import annotations

from typing import Any, Protocol


class DatabaseAdapter(Protocol):
    def init_db(self, force: bool = False) -> None: ...

    # Users
    def create_user(
        self,
        username: str,
        password_hash: str,
        role: str = "enforcer",
        full_name: str | None = None,
        is_active: bool = True,
    ) -> int: ...
    def get_user(self, user_id: int) -> dict[str, Any] | None: ...
    def get_user_by_username(self, username: str) -> dict[str, Any] | None: ...
    def list_users(self) -> list[dict[str, Any]]: ...
    def update_user(
        self,
        user_id: int,
        *,
        full_name: str | None = None,
        role: str | None = None,
        password_hash: str | None = None,
        is_active: bool | None = None,
    ) -> None: ...

    # Videos
    def insert_video(
        self,
        filename: str,
        filepath: str,
        duration_sec: float | None = None,
        recorded_at: str | None = None,
        condition: str | None = None,
        status: str = "uploaded",
        file_size_bytes: int | None = None,
    ) -> int: ...
    def update_video(
        self,
        video_id: int,
        *,
        status: str | None = None,
        annotation_id: int | None = None,
        template_id: int | None = None,
        processed: bool | None = None,
        clear_template: bool = False,
    ) -> None: ...
    def get_video(self, video_id: int) -> dict[str, Any] | None: ...
    def video_filepath_is_registered(self, filepath: str) -> bool: ...
    def list_videos(
        self,
        processed: bool | None = None,
        *,
        owner_user_id: int | None = None,
        uploader_id: int | None = None,
    ) -> list[dict[str, Any]]: ...
    def mark_video_processed(self, video_id: int) -> None: ...

    # Zone templates
    def list_zone_templates(self) -> list[dict[str, Any]]: ...
    def get_zone_template(self, template_id: int) -> dict[str, Any] | None: ...
    def create_zone_template(
        self,
        template_name: str,
        zones_json: str,
        description: str | None = None,
    ) -> int: ...
    def update_zone_template(
        self,
        template_id: int,
        *,
        template_name: str | None = None,
        description: str | None = None,
        zones_json: str | None = None,
    ) -> None: ...
    def delete_zone_template(self, template_id: int) -> None: ...
    def duplicate_zone_template(self, template_id: int, new_name: str) -> int: ...
    def record_template_usage(self, template_id: int) -> None: ...
    def count_videos_for_template(self, template_id: int) -> int: ...

    # Annotations
    def get_annotation(self, annotation_id: int) -> dict[str, Any] | None: ...
    def get_annotation_by_video(self, video_id: int) -> dict[str, Any] | None: ...
    def upsert_annotation(
        self,
        video_id: int,
        zones_json: str,
        reference_frame_path: str | None = None,
    ) -> int: ...

    # Detections
    def insert_detection(
        self,
        video_id: int,
        frame_number: int,
        timestamp_sec: float,
        track_id: int,
        class_label: str,
        confidence: float,
        bbox_x: float,
        bbox_y: float,
        bbox_w: float,
        bbox_h: float,
    ) -> int: ...
    def bulk_insert_detections(self, rows: list[dict[str, Any]]) -> None: ...
    def get_detections_by_video(
        self,
        video_id: int,
        frame_start: int | None = None,
        frame_end: int | None = None,
    ) -> list[dict[str, Any]]: ...

    # Violations
    def insert_violation(
        self,
        video_id: int,
        track_id: int,
        violation_type: str,
        confidence: float,
        frame_number: int,
        timestamp_sec: float,
        evidence_path: str | None = None,
        reason_log: str | None = None,
        status: str = "confirmed",
        reviewed_by: int | None = None,
        vehicle_class: str | None = None,
        vehicle_evidence_path: str | None = None,
        plate_evidence_path: str | None = None,
        plate_text: str | None = None,
        plate_status: str | None = None,
    ) -> int: ...
    def create_processing_run(self, video_id: int, enabled_violations_json: str) -> int: ...
    def enqueue_processing_run(
        self, video_id: int, enabled_violations_json: str, *, viewer_mode: str = "background"
    ) -> int | None: ...
    def claim_next_processing_run(
        self, worker_id: str, *, lease_seconds: int = 120
    ) -> dict[str, Any] | None: ...
    def heartbeat_processing_run(
        self, run_id: int, worker_id: str, *, lease_seconds: int = 120
    ) -> bool: ...
    def release_processing_claim(self, run_id: int, worker_id: str) -> bool: ...
    def processing_cancel_requested(self, run_id: int, worker_id: str) -> bool: ...
    def request_processing_cancel(self, run_id: int) -> str | None: ...
    def processing_queue_position(self, video_id: int) -> int | None: ...
    def start_processing_run(self, run_id: int) -> None: ...
    def update_processing_run_progress(
        self, run_id: int, progress: dict[str, Any], *, worker_id: str | None = None
    ) -> None: ...
    def finish_processing_run(
        self, run_id: int, *, status: str = "completed", error_message: str | None = None,
        worker_id: str | None = None,
    ) -> bool: ...
    def get_processing_run(self, run_id: int) -> dict[str, Any] | None: ...
    def get_latest_processing_run(self, video_id: int) -> dict[str, Any] | None: ...
    def list_processing_runs(self, video_id: int) -> list[dict[str, Any]]: ...
    def list_processing_jobs(
        self, *, recent_limit: int = 20, video_id: int | None = None,
        owner_user_id: int | None = None, uploader_id: int | None = None,
    ) -> dict[str, list[dict[str, Any]]]: ...
    def recover_orphaned_processing(self) -> int: ...
    def get_violation(self, violation_id: int) -> dict[str, Any] | None: ...
    def dismiss_violation_case(self, violation_id: int, actor_user_id: int, reason: str) -> None: ...
    def list_violations(
        self,
        filters: dict[str, Any] | None = None,
        page: int = 1,
        per_page: int = 8,
        sort: str = "newest",
        *,
        owner_user_id: int | None = None,
        uploader_id: int | None = None,
        source_video_only: bool = False,
    ) -> tuple[list[dict[str, Any]], int]: ...
    def report_export_snapshot(
        self,
        filters: dict[str, Any],
        *,
        limit: int,
        owner_user_id: int | None = None,
        uploader_id: int | None = None,
        source_video_only: bool = False,
    ) -> dict[str, Any]: ...
    def report_videos_with_cases(
        self,
        filters: dict[str, Any],
        *,
        owner_user_id: int | None = None,
        uploader_id: int | None = None,
    ) -> list[dict[str, Any]]: ...
    def report_video_preview(
        self,
        video_id: int,
        filters: dict[str, Any],
        *,
        page: int,
        per_page: int,
        owner_user_id: int | None = None,
        uploader_id: int | None = None,
    ) -> dict[str, Any] | None: ...
    def list_vehicle_grouping_provenance(
        self, case_ids: list[int] | tuple[int, ...]
    ) -> dict[int, list[dict[str, Any]]]: ...
    def update_violation_status(
        self,
        violation_id: int,
        status: str,
        reviewed_by: int | None = None,
    ) -> None: ...
    def count_violations_today(self, *, owner_user_id: int | None = None, uploader_id: int | None = None) -> int: ...
    def count_violations_by_type(self, *, owner_user_id: int | None = None, uploader_id: int | None = None) -> list[dict[str, Any]]: ...

    # Review queue
    def insert_review_queue(
        self,
        video_id: int,
        track_id: int,
        violation_type: str,
        confidence: float,
        frame_number: int,
        evidence_path: str | None = None,
        reason_log: str | None = None,
        status: str = "pending",
        vehicle_class: str | None = None,
        timestamp_sec: float | None = None,
        vehicle_evidence_path: str | None = None,
        plate_evidence_path: str | None = None,
        plate_text: str | None = None,
        plate_status: str | None = None,
    ) -> int: ...
    def list_review_queue(
        self,
        status: str = "pending",
        page: int = 1,
        per_page: int = 20,
        *,
        owner_user_id: int | None = None,
        uploader_id: int | None = None,
        video_id: int | None = None,
    ) -> tuple[list[dict[str, Any]], int]: ...
    def list_review_queue_by_decision(
        self,
        decision: str,
        page: int = 1,
        per_page: int = 20,
        *,
        owner_user_id: int | None = None,
        uploader_id: int | None = None,
        video_id: int | None = None,
    ) -> tuple[list[dict[str, Any]], int]: ...
    def get_review_item(self, review_id: int) -> dict[str, Any] | None: ...
    def get_motorcycle_detail_no_helmet_review(self, candidate_id: int) -> dict[str, Any] | None: ...
    def list_motorcycle_detail_no_helmet_reviews(self, candidate_ids: list[int]) -> dict[int, dict[str, Any]]: ...
    def list_motorcycle_detail_linked_reviews(self, candidate_ids: list[int]) -> dict[int, list[dict[str, Any]]]: ...
    def count_review_pending(
        self, *, owner_user_id: int | None = None, uploader_id: int | None = None
    ) -> int: ...
    def confirm_review_item(self, review_id: int, reviewed_by: int) -> int: ...
    def dismiss_review_item(self, review_id: int, reviewed_by: int) -> None: ...

    # Motorcycle detail review (separate queue; never a violation case)
    def upsert_motorcycle_detail_candidate(
        self,
        *,
        video_id: int | None,
        run_key: str,
        track_id: int,
        occurrence_index: int,
        occurrence_key: str,
        selector_version: str,
        processing_run_id: int | None = None,
        frame_number: int | None = None,
        timestamp_sec: float | None = None,
        frame_score: float | None = None,
        score_breakdown_json: str = "{}",
        frame_count: int = 0,
        size_bytes: int = 0,
        frames_json: str = "[]",
        detection_bbox_json: str = "{}",
        source_width: int | None = None,
        source_height: int | None = None,
    ) -> int: ...
    def get_motorcycle_detail_candidate(self, candidate_id: int) -> dict[str, Any] | None: ...
    def list_motorcycle_detail_candidates(
        self,
        *,
        scan_state: str | None = None,
        human_outcome: str | None = None,
        video_id: int | None = None,
        owner_user_id: int | None = None,
        uploader_id: int | None = None,
        page: int = 1,
        per_page: int = 20,
    ) -> tuple[list[dict[str, Any]], int]: ...
    def count_motorcycle_detail_pending(self) -> int: ...
    def count_motorcycle_detail_by_state(
        self, *, owner_user_id: int | None = None, uploader_id: int | None = None
    ) -> dict[str, dict[str, int]]: ...
    def claim_motorcycle_detail_scans(self, limit: int) -> list[dict[str, Any]]: ...
    def finish_motorcycle_detail_scan(
        self,
        *,
        candidate_id: int,
        observations_json: str,
        association_json: str,
        uncertainty_json: str,
        scan_model: str | None,
        scan_class_map_json: str,
        scan_seconds: float | None = None,
        no_helmet_review_candidate: dict[str, Any] | None = None,
    ) -> int | None: ...
    def record_motorcycle_detail_scan_failure(
        self, *, candidate_id: int, error: str, max_attempts: int
    ) -> str: ...
    def recover_stale_motorcycle_detail_scans(
        self, *, stale_sec: float, max_attempts: int, include_recent: bool = False
    ) -> int: ...
    def count_queued_motorcycle_detail_scans(self) -> int: ...
    def note_motorcycle_detail_scan_gate(self, *, reason: str, limit: int = 500) -> int: ...
    def record_motorcycle_detail_review(
        self,
        *,
        candidate_id: int,
        outcome: str,
        reviewed_by: int | None,
        notes: str | None = None,
        expected_outcome: str | None = None,
        expected_revision: str | None = None,
        return_snapshot: bool = False,
    ) -> bool | dict[str, Any] | None: ...
    def list_motorcycle_detail_run_keys_for_video(self, video_id: int) -> list[str]: ...
    def purge_motorcycle_detail_candidates_for_video(self, video_id: int) -> int: ...

    # Pickup evidence review (separate from violation cases and motorcycle data)
    def upsert_pickup_detail_candidate(self, **payload: Any) -> int: ...
    def get_pickup_detail_candidate(
        self, candidate_id: int, *, include_deleted: bool = True,
    ) -> dict[str, Any] | None: ...
    def delete_pickup_detail_candidate(
        self, candidate_id: int, *, actor_user_id: int, expected_outcome: str,
        expected_processing_run_id: int | None,
    ) -> str: ...
    def list_pickup_detail_handoffs(self, candidate_ids: list[int]) -> dict[int, dict[str, Any]]: ...
    def list_pickup_detail_candidates(self, **filters: Any) -> tuple[list[dict[str, Any]], int]: ...
    def count_pickup_detail_pending(self, **scope: Any) -> int: ...
    def record_pickup_detail_review(self, **decision: Any) -> bool: ...
    def list_pickup_detail_run_keys_for_video(self, video_id: int) -> list[str]: ...
    def purge_pickup_detail_candidates_for_video(self, video_id: int) -> int: ...

    # System settings
    def get_all_settings(self) -> dict[str, str]: ...
    def get_processing_limits(self) -> dict[str, int]: ...
    def get_setting(self, key: str, default: str | None = None) -> str | None: ...
    def set_settings(self, values: dict[str, Any]) -> None: ...

    # Cameras
    def list_cameras(self, active_only: bool = False) -> list[dict[str, Any]]: ...
    def get_camera(self, camera_id: int) -> dict[str, Any] | None: ...
    def create_camera(
        self,
        name: str,
        rtsp_url: str,
        location: str | None = None,
        zones_json: str = "{}",
    ) -> int: ...
    def update_camera(
        self,
        camera_id: int,
        *,
        name: str | None = None,
        location: str | None = None,
        rtsp_url: str | None = None,
        zones_json: str | None = None,
        is_active: bool | None = None,
        expected_zones_json: str | None = None,
    ) -> bool: ...
    def delete_camera(self, camera_id: int) -> None: ...

    # Reports
    def insert_report(
        self,
        title: str,
        report_format: str,
        file_path: str,
        filters_json: str = "{}",
        generated_by: int | None = None,
    ) -> int: ...
    def get_report(self, report_id: int) -> dict[str, Any] | None: ...
    def list_reports(
        self, limit: int = 50, *, generated_by: int | None = None
    ) -> list[dict[str, Any]]: ...

    # Analytics aggregations
    def violations_per_day(self, days: int = 30, *, owner_user_id: int | None = None, uploader_id: int | None = None) -> list[dict[str, Any]]: ...
    def violations_by_hour(self, day: str | None = None, *, owner_user_id: int | None = None, uploader_id: int | None = None) -> list[dict[str, Any]]: ...
    def violations_by_vehicle_class(self, *, owner_user_id: int | None = None, uploader_id: int | None = None) -> list[dict[str, Any]]: ...
    def violations_by_video(self) -> list[dict[str, Any]]: ...
    def count_all_violations(self, status: str | None = None, *, owner_user_id: int | None = None, uploader_id: int | None = None) -> int: ...
    def upload_processing_analytics(self, start_s: str, end_s: str, *, grain: str = "day", uploader_id: int | None = None) -> dict[str, Any]: ...
