"""Incremental annotated video writer with temp → finalize semantics.

Prefer CPU H.264 MP4 when the host already has a working FFmpeg/libx264.
Otherwise use the existing OpenCV encoders, beginning with VP8 WebM.
Only a finalized, playable file is published.
"""

from __future__ import annotations

import logging
import mimetypes
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2

import config

logger = logging.getLogger(__name__)


class AnnotatedWriterError(RuntimeError):
    """Raised when the annotated output cannot be created or finalized."""


# OpenCV fallback keeps the original codec order.
_CODEC_CANDIDATES: tuple[tuple[str, str, str, str], ...] = (
    # fourcc, temp name, final name, mime
    ("VP80", "annotated.partial.webm", "annotated.webm", "video/webm"),
    ("VP90", "annotated.partial.webm", "annotated.webm", "video/webm"),
    ("avc1", "annotated.partial.mp4", "annotated.mp4", "video/mp4"),
)


def run_artifact_dir(run_id: int | str) -> Path:
    return Path(config.ANNOTATED_FOLDER) / f"run_{run_id}"


def annotated_final_path(run_id: int | str) -> Path:
    """Best-effort final path; prefer existing artifact if already published."""
    out_dir = run_artifact_dir(run_id)
    for name in ("annotated.webm", "annotated.mp4"):
        candidate = out_dir / name
        if candidate.is_file():
            return candidate
    return out_dir / "annotated.webm"


def annotated_temp_path(run_id: int | str) -> Path:
    return run_artifact_dir(run_id) / "annotated.partial.webm"


def mime_for_annotated_path(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == ".webm":
        return "video/webm"
    if suffix == ".mp4":
        return "video/mp4"
    guessed = mimetypes.guess_type(str(path))[0]
    return guessed or "application/octet-stream"


def download_name_for_annotated(
    source_filename: str | None,
    run_id: int | str,
    path: str | Path,
) -> str:
    stem = Path(source_filename or "video").stem
    ext = Path(path).suffix.lower() or ".webm"
    return f"{stem}_annotated_run{run_id}{ext}"


def _looks_like_webm(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            return stream.read(4) == b"\x1a\x45\xdf\xa3"
    except OSError:
        return False


def _looks_like_mp4(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            header = stream.read(64)
    except OSError:
        return False
    return b"ftyp" in header


_HIDDEN_PROCESS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@lru_cache(maxsize=4)
def _can_encode_h264(ffmpeg: str) -> bool:
    try:
        result = subprocess.run(
            [ffmpeg, "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i",
             "color=s=16x16", "-frames:v", "1", "-c:v", "libx264", "-f", "null", "-"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=8, creationflags=_HIDDEN_PROCESS,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class _FFmpegH264Writer:
    def __init__(self, ffmpeg: str, path: Path, width: int, height: int, fps: float) -> None:
        filters = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"] if width % 2 or height % 2 else []
        self._process = subprocess.Popen(
            [ffmpeg, "-loglevel", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0", "-an",
             *filters, "-c:v", "libx264", "-preset", "veryfast", "-crf", "14",
             "-g", str(max(1, round(2 * fps))), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             "-y", str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=_HIDDEN_PROCESS,
        )

    def write(self, frame: Any) -> None:
        pixels = memoryview(frame)
        try:
            self._process.stdin.write(pixels.cast("B") if pixels.c_contiguous else pixels.tobytes())
        except OSError as exc:
            raise AnnotatedWriterError("FFmpeg stopped accepting annotated frames") from exc

    def release(self) -> None:
        try:
            self._process.stdin.close()
            if self._process.wait(timeout=60) != 0:
                raise AnnotatedWriterError("FFmpeg failed to finalize annotated playback")
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AnnotatedWriterError("FFmpeg could not finish annotated playback") from exc

    def abort(self) -> None:
        if self._process.poll() is None:
            self._process.kill()
        try:
            self._process.stdin.close()
        except OSError:
            pass
        self._process.wait(timeout=5)


class AnnotatedVideoWriter:
    """Write annotated frames incrementally; publish only after successful finalize."""

    def __init__(
        self,
        run_id: int | str,
        *,
        width: int,
        height: int,
        fps: float,
    ) -> None:
        if width <= 0 or height <= 0:
            raise AnnotatedWriterError(f"Invalid frame size {width}x{height}")
        self.run_id = run_id
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps) if fps and fps > 0 else 1.0
        self.frames_written = 0
        self._finalized = False
        self._aborted = False
        self._writer: cv2.VideoWriter | _FFmpegH264Writer | None = None
        self.codec: str | None = None
        self.mime_type: str = "video/webm"
        self.container: str = "webm"

        out_dir = run_artifact_dir(run_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.temp_path = annotated_temp_path(run_id)
        self.final_path = out_dir / "annotated.webm"

        for stale in out_dir.glob("annotated.partial.*"):
            try:
                stale.unlink()
            except OSError:
                pass

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg and _can_encode_h264(ffmpeg):
            candidate = out_dir / "annotated.partial.mp4"
            try:
                self._writer = _FFmpegH264Writer(ffmpeg, candidate, self.width, self.height, self.fps)
            except OSError:
                logger.info("FFmpeg could not start for run %s; using OpenCV", self.run_id)
            else:
                self._set_output(candidate, "annotated.mp4", "libx264", "video/mp4")
        if self._writer is None:
            self._open_opencv(out_dir)

    def _set_output(self, temp_path: Path, final_name: str, codec: str, mime: str) -> None:
        self.temp_path = temp_path
        self.final_path = temp_path.with_name(final_name)
        self.codec = codec
        self.mime_type = mime
        self.container = self.final_path.suffix.lstrip(".")
        logger.info("Annotated writer opened run=%s codec=%s container=%s", self.run_id, codec, self.container)

    def _open_opencv(self, out_dir: Path) -> None:
        for codec, temp_name, final_name, mime in _CODEC_CANDIDATES:
            candidate = out_dir / temp_name
            if candidate.exists():
                try:
                    candidate.unlink()
                except OSError:
                    pass
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(
                str(candidate),
                fourcc,
                self.fps,
                (self.width, self.height),
            )
            if writer.isOpened():
                self._writer = writer
                self._set_output(candidate, final_name, codec, mime)
                return
            writer.release()
            try:
                if candidate.exists():
                    candidate.unlink()
            except OSError:
                pass

        raise AnnotatedWriterError(
            f"Failed to open a browser-compatible annotated writer for run {self.run_id} "
            f"({self.width}x{self.height} @ {self.fps:.3f} fps)"
        )

    def write(self, frame: Any) -> None:
        if self._writer is None or self._aborted or self._finalized:
            raise AnnotatedWriterError("Writer is not open")
        if frame is None:
            raise AnnotatedWriterError("Cannot write empty frame")
        h, w = frame.shape[:2]
        if w != self.width or h != self.height:
            frame = cv2.resize(frame, (self.width, self.height))
        try:
            self._writer.write(frame)
        except AnnotatedWriterError:
            if not isinstance(self._writer, _FFmpegH264Writer) or self.frames_written:
                raise
            # An encoder that fails before writing a frame can be replaced
            # without dropping anything from the annotated video.
            logger.info("FFmpeg rejected the first frame for run %s; using OpenCV", self.run_id)
            self.abort()
            self._aborted = False
            self._open_opencv(self.temp_path.parent)
            self._writer.write(frame)
        self.frames_written += 1

    def finalize(self) -> Path:
        """Close the writer and atomically publish the final annotated file."""
        if self._finalized:
            return self.final_path
        if self._aborted:
            raise AnnotatedWriterError("Cannot finalize an aborted writer")
        if self._writer is None:
            raise AnnotatedWriterError("Writer never opened")
        if self.frames_written <= 0:
            self.abort()
            raise AnnotatedWriterError("No frames written; annotated artifact not published")

        self._writer.release()
        self._writer = None

        if not self.temp_path.is_file() or self.temp_path.stat().st_size <= 0:
            self.abort()
            raise AnnotatedWriterError("Annotated temp output is empty")

        suffix = self.temp_path.suffix.lower()
        if suffix == ".webm" and not _looks_like_webm(self.temp_path):
            self.abort()
            raise AnnotatedWriterError("WebM header mismatch; refusing to publish")
        if suffix == ".mp4" and not _looks_like_mp4(self.temp_path):
            self.abort()
            raise AnnotatedWriterError("MP4 header mismatch; refusing to publish")
        if suffix in (".avi", ".mkv"):
            self.abort()
            raise AnnotatedWriterError(
                f"{suffix} annotated output is not accepted; container must match MIME"
            )

        probe = cv2.VideoCapture(str(self.temp_path))
        try:
            if not probe.isOpened():
                raise AnnotatedWriterError("Annotated output cannot be reopened")
            ok, _ = probe.read()
            if not ok:
                raise AnnotatedWriterError("Annotated output has no readable frames")
            probe_fps = float(probe.get(cv2.CAP_PROP_FPS) or 0.0)
        finally:
            probe.release()

        try:
            os.replace(self.temp_path, self.final_path)
        except OSError as exc:
            raise AnnotatedWriterError("Cannot publish annotated playback") from exc
        self._finalized = True
        logger.info(
            "Annotated finalized run=%s path=%s frames=%s fps=%.3f probe_fps=%.3f",
            self.run_id,
            self.final_path,
            self.frames_written,
            self.fps,
            probe_fps,
        )
        return self.final_path

    def abort(self) -> None:
        """Release resources and remove unfinished artifacts for this run only."""
        self._aborted = True
        if self._writer is not None:
            try:
                if isinstance(self._writer, _FFmpegH264Writer):
                    self._writer.abort()
                else:
                    self._writer.release()
            except Exception:
                logger.exception("Error releasing annotated VideoWriter for run %s", self.run_id)
            self._writer = None
        try:
            if self.temp_path.exists():
                self.temp_path.unlink()
        except OSError:
            logger.exception("Failed to remove partial annotated file %s", self.temp_path)

    def close(self) -> None:
        if self._finalized:
            return
        if not self._aborted:
            self.abort()
