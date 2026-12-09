"""Video upload validation and file handling."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

import config
from database import db

UPLOAD_LIMIT_KEY = "max_upload_mb"
MIB = 1024 * 1024
# Allow room for form fields and multipart boundaries, separate from video bytes.
UPLOAD_FORM_HEADROOM = 64 * 1024

# Headroom reserved on top of the file size so the upload + extraction have room
# to complete without filling the disk. Documented in README / .env.example.
# Read at call time (not import time) so it can be tuned per environment/test.
def _disk_headroom_bytes() -> int:
    return int(os.environ.get("UPLOAD_DISK_HEADROOM_MB", "500")) * 1024 * 1024


class UploadError(Exception):
    """Raised when an upload fails validation or saving."""


class UploadSizeError(UploadError):
    """Raised when the uploaded video exceeds the per-file limit."""


def parse_upload_limit(value: object) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        limit = value
    elif (
        isinstance(value, str)
        and value.isascii()
        and value.isdecimal()
        and len(value) <= len(str(config.MAX_UPLOAD_MB))
    ):
        limit = int(value)
    else:
        raise UploadError("Maximum video size must be a whole number.")
    if not 1 <= limit <= config.MAX_UPLOAD_MB:
        raise UploadError(f"Maximum video size must be between 1 and {config.MAX_UPLOAD_MB} MiB.")
    return limit


def effective_upload_limit_mb() -> int:
    stored = db.get_setting(UPLOAD_LIMIT_KEY)
    if stored is not None:
        try:
            return parse_upload_limit(stored)
        except UploadError:
            # The deployment ceiling may have changed after this value was saved.
            pass
    return config.MAX_UPLOAD_MB


def allowed_file(filename: str) -> bool:
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in config.ALLOWED_VIDEO_EXTENSIONS


def validate_upload(file: FileStorage | None, limit_bytes: int) -> int:
    if file is None or not file.filename:
        raise UploadError("No file selected.")

    if not allowed_file(file.filename):
        raise UploadError("Only MP4 video files are allowed.")

    # Werkzeug spools uploaded files to a seekable stream. Per-part Content-Length
    # is optional and comes from the client.
    size = file.stream.seek(0, os.SEEK_END)
    file.stream.seek(0)
    if size > limit_bytes:
        raise UploadSizeError(f"File exceeds maximum upload size of {limit_bytes // MIB} MiB.")
    return size


def check_disk_space(required_bytes: int, path: str | None = None) -> None:
    """Raise UploadError if there isn't enough free space on the target volume.

    Checks ``UPLOAD_FOLDER`` (or an explicit ``path``); the caller should pass
    the expected file size plus headroom so the upload has room to complete.
    """
    target = Path(path) if path else Path(config.UPLOAD_FOLDER)
    try:
        target.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(target)
    except OSError as exc:  # pragma: no cover - filesystem edge cases
        raise UploadError(f"Could not check disk space: {exc}")

    needed = required_bytes + _disk_headroom_bytes()
    if usage.free < needed:
        free_mb = usage.free / (1024 * 1024)
        raise UploadError(
            f"Not enough free disk space. Need about {format_file_size(needed)} "
            f"(including {format_file_size(_disk_headroom_bytes())} headroom), "
            f"but only {free_mb:.0f} MB is available."
        )


def ensure_upload_dir() -> Path:
    upload_dir = Path(config.UPLOAD_FOLDER)
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


def save_video_file(file: FileStorage, *, size_bytes: int | None = None) -> tuple[str, str]:
    """Save uploaded file; returns (secure_filename, absolute_filepath)."""
    upload_dir = ensure_upload_dir()
    original = secure_filename(file.filename)
    if not original:
        raise UploadError("Invalid filename.")

    # Guard disk space before writing. The browser may not report a size, so
    # fall back to the configured maximum when content_length is missing.
    expected_size = size_bytes if size_bytes is not None else (file.content_length or config.MAX_CONTENT_LENGTH)
    check_disk_space(expected_size, path=str(upload_dir))

    stem = Path(original).stem
    suffix = Path(original).suffix.lower()
    candidate = original
    counter = 0
    while True:
        if counter:
            candidate = f"{stem}_{int(time.time())}_{counter}{suffix}"
        dest = upload_dir / candidate
        try:
            # Exclusive creation prevents concurrent uploads from replacing a
            # file after both callers observed that the name was available.
            target = dest.open("xb")
        except FileExistsError:
            counter += 1
            continue
        try:
            with target:
                file.save(target)
            return candidate, str(dest.resolve())
        except Exception:
            # This path was created by this call with O_EXCL, so it is safe to
            # remove even when save or close/flush failed partway through.
            try:
                dest.unlink(missing_ok=True)
            except OSError:
                pass
            raise


def format_file_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"
