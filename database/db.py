"""Public database facade used by the rest of the app.

This module keeps the existing `database.db` import path stable while routing
calls to the active backend adapter. Today only sqlite is implemented.
"""

from __future__ import annotations

import os
from types import ModuleType
from typing import Any, cast

from .adapter_base import DatabaseAdapter


def _load_backend_module() -> ModuleType:
    backend = os.environ.get("DB_BACKEND", "sqlite").strip().lower()
    if backend in {"", "sqlite"}:
        from . import sqlite_adapter

        return sqlite_adapter
    raise ValueError(
        f"Unsupported DB_BACKEND '{backend}'. Only 'sqlite' is available in this build."
    )


_adapter_module = _load_backend_module()
_adapter = cast(DatabaseAdapter, _adapter_module)

# Preserve existing db.* API by exposing the same callables from selected adapter.
init_db = _adapter.init_db
create_user = _adapter.create_user
get_user = _adapter.get_user
get_user_by_username = _adapter.get_user_by_username
list_users = _adapter.list_users
update_user = _adapter.update_user
insert_video = _adapter.insert_video
update_video = _adapter.update_video
get_video = _adapter.get_video
video_filepath_is_registered = _adapter.video_filepath_is_registered
list_videos = _adapter.list_videos
_video_owner_scope_sql = _adapter._video_owner_scope_sql
mark_video_processed = _adapter.mark_video_processed
create_processing_run = _adapter.create_processing_run
enqueue_processing_run = _adapter.enqueue_processing_run
claim_next_processing_run = _adapter.claim_next_processing_run
heartbeat_processing_run = _adapter.heartbeat_processing_run
release_processing_claim = _adapter.release_processing_claim
processing_cancel_requested = _adapter.processing_cancel_requested
request_processing_cancel = _adapter.request_processing_cancel
processing_queue_position = _adapter.processing_queue_position
start_processing_run = _adapter.start_processing_run
finish_processing_run = _adapter.finish_processing_run
get_processing_run = _adapter.get_processing_run
support_processing_summary = _adapter_module.support_processing_summary
get_latest_processing_run = _adapter.get_latest_processing_run
list_processing_runs = _adapter.list_processing_runs
list_processing_jobs = _adapter.list_processing_jobs
recover_orphaned_processing = _adapter.recover_orphaned_processing
list_zone_templates = _adapter.list_zone_templates
get_zone_template = _adapter.get_zone_template
create_zone_template = _adapter.create_zone_template
update_zone_template = _adapter.update_zone_template
delete_zone_template = _adapter.delete_zone_template
duplicate_zone_template = _adapter.duplicate_zone_template
record_template_usage = _adapter.record_template_usage
count_videos_for_template = _adapter.count_videos_for_template
get_annotation = _adapter.get_annotation
get_annotation_by_video = _adapter.get_annotation_by_video
upsert_annotation = _adapter.upsert_annotation
insert_detection = _adapter.insert_detection
bulk_insert_detections = _adapter.bulk_insert_detections
get_detections_by_video = _adapter.get_detections_by_video
insert_violation = _adapter.insert_violation
get_violation = _adapter.get_violation
dismiss_violation_case = _adapter.dismiss_violation_case
list_violations = _adapter.list_violations
report_export_snapshot = _adapter.report_export_snapshot
report_videos_with_cases = _adapter.report_videos_with_cases
report_video_preview = _adapter.report_video_preview
update_violation_status = _adapter.update_violation_status
count_violations_today = _adapter.count_violations_today
count_violations_by_type = _adapter.count_violations_by_type
count_violations_by_type_on = _adapter.count_violations_by_type_on
count_all_violations = _adapter.count_all_violations
violations_per_day = _adapter.violations_per_day
violations_by_hour = _adapter.violations_by_hour
violations_by_vehicle_class = _adapter.violations_by_vehicle_class
insert_review_queue = _adapter.insert_review_queue
list_review_queue = _adapter.list_review_queue
get_review_item = _adapter.get_review_item
get_motorcycle_detail_no_helmet_review = _adapter.get_motorcycle_detail_no_helmet_review
list_motorcycle_detail_no_helmet_reviews = _adapter.list_motorcycle_detail_no_helmet_reviews
list_motorcycle_detail_linked_reviews = _adapter.list_motorcycle_detail_linked_reviews
count_review_pending = _adapter.count_review_pending
confirm_review_item = _adapter.confirm_review_item
dismiss_review_item = _adapter.dismiss_review_item
get_all_settings = _adapter.get_all_settings
get_processing_limits = _adapter.get_processing_limits
get_setting = _adapter.get_setting
set_settings = _adapter.set_settings
list_cameras = _adapter.list_cameras
get_camera = _adapter.get_camera
create_camera = _adapter.create_camera
update_camera = _adapter.update_camera
delete_camera = _adapter.delete_camera
insert_report = _adapter.insert_report
get_report = _adapter.get_report
list_reports = _adapter.list_reports
violations_by_video = _adapter.violations_by_video
upload_processing_analytics = _adapter.upload_processing_analytics

# Motorcycle detail review and its explicitly linked No Helmet review item.
upsert_motorcycle_detail_candidate = _adapter.upsert_motorcycle_detail_candidate
get_motorcycle_detail_candidate = _adapter.get_motorcycle_detail_candidate
list_motorcycle_detail_candidates = _adapter.list_motorcycle_detail_candidates
count_motorcycle_detail_pending = _adapter.count_motorcycle_detail_pending
count_motorcycle_detail_by_state = _adapter.count_motorcycle_detail_by_state
claim_motorcycle_detail_scans = _adapter.claim_motorcycle_detail_scans
finish_motorcycle_detail_scan = _adapter.finish_motorcycle_detail_scan
record_motorcycle_detail_scan_failure = _adapter.record_motorcycle_detail_scan_failure
recover_stale_motorcycle_detail_scans = _adapter.recover_stale_motorcycle_detail_scans
count_queued_motorcycle_detail_scans = _adapter.count_queued_motorcycle_detail_scans
note_motorcycle_detail_scan_gate = _adapter.note_motorcycle_detail_scan_gate
record_motorcycle_detail_review = _adapter.record_motorcycle_detail_review
list_motorcycle_detail_run_keys_for_video = _adapter.list_motorcycle_detail_run_keys_for_video
purge_motorcycle_detail_candidates_for_video = (
    _adapter.purge_motorcycle_detail_candidates_for_video
)
upsert_pickup_detail_candidate = _adapter.upsert_pickup_detail_candidate
get_pickup_detail_candidate = _adapter.get_pickup_detail_candidate
delete_pickup_detail_candidate = _adapter.delete_pickup_detail_candidate
list_pickup_detail_handoffs = _adapter.list_pickup_detail_handoffs
list_pickup_detail_candidates = _adapter.list_pickup_detail_candidates
count_pickup_detail_pending = _adapter.count_pickup_detail_pending
record_pickup_detail_review = _adapter.record_pickup_detail_review
list_pickup_detail_run_keys_for_video = _adapter.list_pickup_detail_run_keys_for_video
purge_pickup_detail_candidates_for_video = _adapter.purge_pickup_detail_candidates_for_video
detail_dedup_key = _adapter.detail_dedup_key

# Stage B: Legal-policy persistence, case linkage, audit, permissions
get_active_legal_policy_version = _adapter.get_active_legal_policy_version
get_legal_policy_version = _adapter.get_legal_policy_version
propose_legal_policy_version = _adapter.propose_legal_policy_version
approve_legal_policy_version = _adapter.approve_legal_policy_version
create_case_policy_record = _adapter.create_case_policy_record
record_case_action = _adapter.record_case_action
get_case_actions = _adapter.get_case_actions
list_vehicle_grouping_provenance = _adapter.list_vehicle_grouping_provenance
user_has_permission = _adapter.user_has_permission
assign_policy_permission = _adapter.assign_policy_permission
revoke_policy_permission = _adapter.revoke_policy_permission
update_user_policy_permissions = _adapter.update_user_policy_permissions
get_user_permissions = _adapter.get_user_permissions
list_active_policy_permission_assignments = _adapter.list_active_policy_permission_assignments
can_confirm_case = _adapter.can_confirm_case
can_attest_print = _adapter.can_attest_print
can_approve_policy = _adapter.can_approve_policy
can_propose_policy = _adapter.can_propose_policy


def active_backend() -> str:
    return os.environ.get("DB_BACKEND", "sqlite").strip().lower() or "sqlite"


def __getattr__(name: str) -> Any:
    # Extension point: exposes backend-specific helper methods when needed.
    return getattr(_adapter_module, name)
