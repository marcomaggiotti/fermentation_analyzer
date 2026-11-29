"""Video probing, frame sampling and background estimation (OpenCV)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


class VideoError(ValueError):
    pass


@dataclass(frozen=True)
class VideoInfo:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0

    def to_dict(self) -> dict:
        return {**asdict(self), "duration_s": round(self.duration_s, 3)}


def probe(path: str | Path) -> VideoInfo:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise VideoError("Cannot open the video (unsupported format or corrupt file)")
        ok, frame = capture.read()
        if not ok or frame is None:
            raise VideoError("The video has no readable frame")
        fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        height, width = frame.shape[:2]
    finally:
        capture.release()
    if not 0 < fps < 10_000:
        fps = 30.0  # missing metadata: the user can override the capture rate
    return VideoInfo(str(path), float(fps), max(count, 1), width, height)


def read_frame(path: str | Path, index: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    try:
        if index > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok and index > 0:  # some containers cannot seek: read sequentially
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            for _ in range(index + 1):
                ok, frame = capture.read()
                if not ok:
                    break
        if not ok or frame is None:
            raise VideoError(f"Cannot read frame {index}")
        return frame
    finally:
        capture.release()


def iter_frames(path: str | Path, indices: Sequence[int]) -> Iterator[tuple[int, np.ndarray]]:
    """Decode the requested frame indices (sorted) in one sequential pass."""
    wanted = list(indices)
    if not wanted:
        return
    capture = cv2.VideoCapture(str(path))
    try:
        position = 0
        if wanted[0] > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, wanted[0])
            position = int(capture.get(cv2.CAP_PROP_POS_FRAMES))
            if position != wanted[0]:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                position = 0
        for index in wanted:
            while position < index:
                if not capture.grab():
                    return
                position += 1
            ok, frame = capture.read()
            if not ok:
                return
            position += 1
            yield index, frame
    finally:
        capture.release()


@dataclass(frozen=True)
class FrameTransform:
    """Original frame -> processed image: crop to the ROI, then scale."""

    x0: int
    y0: int
    x1: int
    y1: int
    scale: float

    @property
    def size(self) -> tuple[int, int]:
        return (
            max(1, round((self.x1 - self.x0) * self.scale)),
            max(1, round((self.y1 - self.y0) * self.scale)),
        )

    def apply(self, frame: np.ndarray) -> np.ndarray:
        crop = frame[self.y0 : self.y1, self.x0 : self.x1]
        if self.scale != 1.0:
            crop = cv2.resize(crop, self.size, interpolation=cv2.INTER_AREA)
        return crop

    def points_to_original(self, points: np.ndarray) -> np.ndarray:
        """(k, 2) points in processed pixels -> original pixels."""
        return np.asarray(points, np.float32) / self.scale + np.float32([self.x0, self.y0])

    def to_original(self, box: tuple[float, float, float, float]) -> tuple[float, ...]:
        """Box (x1, y1, x2, y2) in processed pixels -> (cx, cy, w, h) in original pixels."""
        x1, y1, x2, y2 = (value / self.scale for value in box)
        return (self.x0 + (x1 + x2) / 2, self.y0 + (y1 + y2) / 2, x2 - x1, y2 - y1)


def estimate_background(
    path: str | Path, indices: Sequence[int], transform: FrameTransform, samples: int = 31
) -> np.ndarray:
    """Temporal median (gray) of evenly spaced frames: the static scene without moving bubbles."""
    chosen = sorted(set(np.linspace(0, len(indices) - 1, min(samples, len(indices))).astype(int)))
    stack = [
        cv2.cvtColor(transform.apply(frame), cv2.COLOR_BGR2GRAY)
        for _, frame in iter_frames(path, [indices[i] for i in chosen])
    ]
    if not stack:
        raise VideoError("Cannot read frames for the background")
    return np.median(np.stack(stack), axis=0).astype(np.float32)
