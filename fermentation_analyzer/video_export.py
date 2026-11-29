"""Annotated video export: every analysed frame with the overlays, encoded to a video file.

Encoding uses the ffmpeg binary shipped with ``imageio-ffmpeg`` (or one on the
PATH) to write H.264 MP4, which plays everywhere: browsers, Windows, macOS,
PowerPoint, phones. Without ffmpeg it falls back to OpenCV's own writers.
"""

from __future__ import annotations

import functools
import shutil
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from fermentation_analyzer.render import TrackIndex, annotate_frame
from fermentation_analyzer.video import iter_frames

ProgressCallback = Callable[[float], None]


class ExportCancelled(RuntimeError):
    pass


class VideoExportOptions(BaseModel):
    outline: Literal["contour", "ellipse", "none"] = Field(
        "contour", description="Bubble outline: detected contour, fitted ellipse, or none."
    )
    trail: int = Field(20, ge=0, le=500, description="Frames of path drawn behind each bubble.")
    labels: bool = Field(True, description="Bubble numbers.")
    untracked: bool = Field(False, description="Also outline detections not linked to a track.")
    hud: bool = Field(True, description="Time and bubble count in the corner.")
    guides: bool = Field(True, description="Region of interest and counting line.")
    max_width: int | None = Field(
        1920, ge=160, le=7680, description="Downscale wider videos to this width. None: original."
    )
    fps: float | None = Field(
        None, gt=0, le=240, description="Output frame rate. Default: the source file's rate."
    )


@functools.lru_cache(maxsize=1)
def find_ffmpeg() -> str | None:
    """An ffmpeg executable able to encode H.264 (libx264), or None."""
    candidates = []
    try:
        import imageio_ffmpeg

        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:  # not installed, or no binary for this platform
        pass
    if path := shutil.which("ffmpeg"):
        candidates.append(path)
    for exe in candidates:
        try:
            encoders = subprocess.run(
                [exe, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20
            ).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        if "libx264" in encoders:
            return exe
    return None


class _FfmpegSink:
    codec = "H.264"
    browser_playable = True

    def __init__(self, exe: str, stem: Path, size: tuple[int, int], fps: float) -> None:
        self.path = stem.with_suffix(".mp4")
        self._log_path = stem.with_suffix(".ffmpeg.log")
        self._log = self._log_path.open("wb")
        width, height = size
        command = [
            exe, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
            "-r", f"{fps:.6g}", "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(self.path),
        ]  # fmt: skip
        self._process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._log
        )

    def write(self, frame: np.ndarray) -> None:
        try:
            self._process.stdin.write(np.ascontiguousarray(frame).tobytes())
        except (BrokenPipeError, OSError) as exc:
            self.close()
            raise RuntimeError(f"ffmpeg stopped: {self._error()}") from exc

    def close(self) -> None:
        if self._process.stdin and not self._process.stdin.closed:
            try:
                self._process.stdin.close()
            except OSError:
                pass
        code = self._process.wait()
        self._log.close()
        if code != 0:
            raise RuntimeError(f"ffmpeg failed: {self._error()}")
        self._log_path.unlink(missing_ok=True)

    def abort(self) -> None:
        self._process.kill()
        self._process.wait()
        self._log.close()
        self._log_path.unlink(missing_ok=True)
        self.path.unlink(missing_ok=True)

    def _error(self) -> str:
        try:
            return self._log_path.read_text(errors="replace").strip()[-500:] or "unknown error"
        except OSError:
            return "unknown error"


class _OpenCVSink:
    # (fourcc, extension, codec name, plays in browsers)
    CHOICES = [
        ("avc1", ".mp4", "H.264", True),
        ("VP80", ".webm", "VP8", True),
        ("mp4v", ".mp4", "MPEG-4 Part 2", False),
        ("MJPG", ".avi", "Motion JPEG", False),
    ]

    def __init__(self, stem: Path, size: tuple[int, int], fps: float) -> None:
        for fourcc, suffix, codec, playable in self.CHOICES:
            path = stem.with_suffix(suffix)
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
            if writer.isOpened():
                self._writer, self.path = writer, path
                self.codec, self.browser_playable = codec, playable
                return
            writer.release()
            path.unlink(missing_ok=True)
        raise RuntimeError("No video encoder available (install imageio-ffmpeg)")

    def write(self, frame: np.ndarray) -> None:
        self._writer.write(frame)

    def close(self) -> None:
        self._writer.release()

    def abort(self) -> None:
        self._writer.release()
        self.path.unlink(missing_ok=True)


def open_sink(stem: Path, size: tuple[int, int], fps: float, *, use_ffmpeg: bool = True):
    exe = find_ffmpeg() if use_ffmpeg else None
    return _FfmpegSink(exe, stem, size, fps) if exe else _OpenCVSink(stem, size, fps)


def output_size(width: int, height: int, max_width: int | None) -> tuple[int, int]:
    """Scaled size with even sides (required by H.264 4:2:0)."""
    scale = min(1.0, max_width / width) if max_width else 1.0
    return max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2)


def export_annotated_video(
    run,
    index: TrackIndex,
    line_y: float,
    video_path: str | Path,
    out_stem: Path,
    options: VideoExportOptions,
    *,
    progress: ProgressCallback | None = None,
    cancel: threading.Event | None = None,
    use_ffmpeg: bool = True,
) -> dict:
    """Draw the overlays on every analysed frame of ``video_path`` and encode them."""
    width, height = output_size(run.video.width, run.video.height, options.max_width)
    scale = width / run.video.width
    stride = float(np.median(np.diff(run.frame_index))) if len(run.frame_index) > 1 else 1.0
    fps = options.fps or max(1.0, min(240.0, run.video.fps / max(stride, 1.0)))
    order = np.argsort(run.det_step, kind="stable")
    sorted_steps = run.det_step[order]
    times = run.step_time
    total = len(run.frame_index)

    sink = open_sink(out_stem, (width, height), fps, use_ffmpeg=use_ffmpeg)
    written = 0
    try:
        for step, (_, frame) in enumerate(iter_frames(video_path, run.frame_index.tolist())):
            if cancel is not None and cancel.is_set():
                raise ExportCancelled("Export cancelled")
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            lo = np.searchsorted(sorted_steps, step, side="left")
            hi = np.searchsorted(sorted_steps, step, side="right")
            ids = order[lo:hi]
            annotated = annotate_frame(
                frame,
                scale=scale,
                step=step,
                time_s=float(times[step]),
                index=index,
                det=run.det[ids],
                det_ids=ids,
                outlines=run.outlines,
                outline=options.outline,
                roi=run.roi,
                line_y=line_y,
                trail=options.trail,
                labels=options.labels,
                untracked=options.untracked,
                hud=options.hud,
                guides=options.guides,
            )
            sink.write(annotated)
            written += 1
            if progress and step % 10 == 0:
                progress(written / total)
    except BaseException:
        sink.abort()
        raise
    sink.close()
    if written == 0:
        sink.path.unlink(missing_ok=True)
        raise RuntimeError("No frame could be read from the source video")
    if progress:
        progress(1.0)
    return {
        "file": sink.path.name,
        "codec": sink.codec,
        "browser_playable": sink.browser_playable,
        "frames": written,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "size_bytes": sink.path.stat().st_size,
    }
