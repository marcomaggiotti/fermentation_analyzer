"""Video -> detections -> tracks -> metrics.

Detection (the slow part) runs once and is stored; tracking and metrics run on
the stored detections, so calibration, liquid properties and tracking settings
can be changed afterwards in a fraction of a second.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from fermentation_analyzer.detection import build_service
from fermentation_analyzer.metrics import compute_metrics
from fermentation_analyzer.outlines import Outlines
from fermentation_analyzer.params import AnalysisParams
from fermentation_analyzer.tracking import Track, track_detections
from fermentation_analyzer.video import (
    FrameTransform,
    VideoInfo,
    estimate_background,
    iter_frames,
    probe,
    read_frame,
)

ProgressCallback = Callable[[str, float], None]


class AnalysisCancelled(RuntimeError):
    pass


@dataclass
class DetectionRun:
    """Every detection of a video, in original-frame pixels."""

    video: VideoInfo
    capture_fps: float
    roi: tuple[int, int, int, int]  # x0, y0, x1, y1
    frame_index: np.ndarray  # (S,) source frame of each processed step
    det_step: np.ndarray  # (N,)
    det: np.ndarray  # (N, 5): cx, cy, w, h, confidence
    detector: dict = field(default_factory=dict)
    inference_ms: float = 0.0
    preview_steps: list[int] = field(default_factory=list)
    preview_scale: float = 1.0
    outlines: Outlines | None = None  # bubble polygons, when the detector gives them

    @property
    def step_time(self) -> np.ndarray:
        """Real time of each processed step, in seconds from the first one."""
        return (self.frame_index - self.frame_index[0]) / self.capture_fps

    @property
    def step_dt(self) -> float:
        if len(self.frame_index) < 2:
            return 1.0 / self.capture_fps
        return float(np.median(np.diff(self.frame_index))) / self.capture_fps

    def save(self, folder: Path) -> None:
        np.savez_compressed(
            folder / "detections.npz",
            frame_index=self.frame_index,
            det_step=self.det_step,
            det=self.det,
            **(
                {"outline_offsets": self.outlines.offsets, "outline_points": self.outlines.points}
                if self.outlines is not None
                else {}
            ),
        )
        meta = {
            "video": self.video.to_dict(),
            "capture_fps": self.capture_fps,
            "roi": list(self.roi),
            "detector": self.detector,
            "inference_ms": self.inference_ms,
            "preview_steps": self.preview_steps,
            "preview_scale": self.preview_scale,
        }
        (folder / "detections.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, folder: Path) -> DetectionRun:
        meta = json.loads((folder / "detections.json").read_text())
        arrays = np.load(folder / "detections.npz")
        video = meta["video"]
        return cls(
            video=VideoInfo(
                video["path"], video["fps"], video["frame_count"], video["width"], video["height"]
            ),
            capture_fps=meta["capture_fps"],
            roi=tuple(meta["roi"]),
            frame_index=arrays["frame_index"],
            det_step=arrays["det_step"],
            det=arrays["det"],
            detector=meta["detector"],
            inference_ms=meta["inference_ms"],
            preview_steps=meta["preview_steps"],
            preview_scale=meta["preview_scale"],
            outlines=Outlines(arrays["outline_offsets"], arrays["outline_points"])
            if "outline_offsets" in arrays.files
            else None,
        )


def resolve_roi(params: AnalysisParams, info: VideoInfo) -> tuple[int, int, int, int]:
    if params.roi is None:
        return 0, 0, info.width, info.height
    x0 = min(max(params.roi.x, 0), info.width - 2)
    y0 = min(max(params.roi.y, 0), info.height - 2)
    x1 = min(x0 + params.roi.width, info.width)
    y1 = min(y0 + params.roi.height, info.height)
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise ValueError("The region of interest is too small")
    return x0, y0, x1, y1


def frame_plan(params: AnalysisParams, info: VideoInfo) -> list[int]:
    s = params.sampling
    start = int(round(s.start_s * info.fps))
    end = info.frame_count if s.end_s is None else min(info.frame_count, round(s.end_s * info.fps))
    indices = list(range(start, end, s.stride))[: s.max_frames]
    if len(indices) < 2:
        raise ValueError("The selected time range holds fewer than 2 frames")
    return indices


def make_transform(params: AnalysisParams, roi: tuple[int, int, int, int]) -> FrameTransform:
    x0, y0, x1, y1 = roi
    width = params.sampling.process_width
    scale = 1.0 if not width or x1 - x0 <= width else width / (x1 - x0)
    return FrameTransform(x0, y0, x1, y1, scale)


def _prepare(params: AnalysisParams, video_path: Path, info: VideoInfo, indices: list[int]):
    roi = resolve_roi(params, info)
    transform = make_transform(params, roi)
    service = build_service(params.detector, transform.scale)
    detector = service.detector
    if params.detector.kind == "opencv" and params.detector.background == "median":
        detector.set_reference(estimate_background(video_path, indices, transform))
    return roi, transform, service


def run_detection(
    video_path: str | Path,
    params: AnalysisParams,
    *,
    out_dir: Path | None = None,
    progress: ProgressCallback | None = None,
    cancel: threading.Event | None = None,
) -> DetectionRun:
    video_path = Path(video_path)
    info = probe(video_path)
    capture_fps = params.calibration.capture_fps or info.fps
    indices = frame_plan(params, info)
    report = progress or (lambda stage, fraction: None)
    report("Preparing detector", 0.0)
    roi, transform, service = _prepare(params, video_path, info, indices)

    preview_dir = out_dir / "frames" if out_dir and params.sampling.preview_frames else None
    preview_every = 1
    preview_scale = 1.0
    if preview_dir:
        preview_dir.mkdir(parents=True, exist_ok=True)
        preview_every = max(1, -(-len(indices) // params.sampling.preview_frames))
        preview_scale = min(1.0, 960 / info.width)

    steps: list[int] = []
    boxes: list[tuple[float, ...]] = []
    polygons: list[np.ndarray | None] = []
    frame_index: list[int] = []
    preview_steps: list[int] = []
    inference_ms = 0.0
    for step, (index, frame) in enumerate(iter_frames(video_path, indices)):
        if cancel is not None and cancel.is_set():
            raise AnalysisCancelled("Analysis cancelled")
        image = Image.fromarray(cv2.cvtColor(transform.apply(frame), cv2.COLOR_BGR2RGB))
        result = service.detect_in_image(image)
        inference_ms += result.inference_ms
        for detection in result.detections:
            cx, cy, w, h = transform.to_original(detection.box)
            steps.append(step)
            boxes.append((cx, cy, w, h, detection.confidence))
            polygons.append(_outline(detection, transform))
        frame_index.append(index)
        if preview_dir and step % preview_every == 0:
            small = (
                frame
                if preview_scale == 1.0
                else cv2.resize(
                    frame, None, fx=preview_scale, fy=preview_scale, interpolation=cv2.INTER_AREA
                )
            )
            cv2.imwrite(str(preview_dir / f"{step}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
            preview_steps.append(step)
        if step % 5 == 0:
            report("Detecting bubbles", (step + 1) / len(indices))

    if len(frame_index) < 2:
        raise ValueError("Fewer than 2 frames could be decoded")
    run = DetectionRun(
        video=info,
        capture_fps=capture_fps,
        roi=roi,
        frame_index=np.asarray(frame_index, dtype=np.int64),
        det_step=np.asarray(steps, dtype=np.int64),
        det=np.asarray(boxes, dtype=np.float64).reshape(-1, 5),
        detector={
            "kind": params.detector.kind,
            "backend": service.detector.backend_name,
            "weights": service.detector.config.weights,
            "classes": service.default_class_filter.class_names,
            "process_scale": round(transform.scale, 4),
        },
        inference_ms=round(inference_ms / max(len(frame_index), 1), 2),
        preview_steps=preview_steps,
        preview_scale=preview_scale,
        outlines=Outlines.pack(polygons),
    )
    if out_dir:
        run.save(out_dir)
        if params.detector.kind == "opencv" and params.detector.background == "median":
            background = service.detector.reference
            if background is not None:
                cv2.imwrite(str(out_dir / "background.png"), background.astype(np.uint8))
    report("Detection done", 1.0)
    return run


def _outline(detection, transform: FrameTransform) -> np.ndarray | None:
    """The detection's polygon in original pixels (built-in detector), else None."""
    contour = getattr(detection, "contour", None)
    if contour is None or len(contour) < 3:
        return None
    return transform.points_to_original(contour)


def analyze_run(run: DetectionRun, params: AnalysisParams) -> tuple[dict, list[Track]]:
    """Track the stored detections and compute every metric."""
    t = params.tracking
    tracks, diagnostics = track_detections(
        run.det_step,
        run.det,
        gate_px=t.max_jump_px,
        max_gap=t.max_gap,
        size_tolerance=t.size_tolerance,
        min_length=t.min_track_length,
    )
    result = compute_metrics(run, tracks, params)
    result["tracking"] = diagnostics
    return result, tracks


def analyze_video(
    video_path: str | Path,
    params: AnalysisParams,
    *,
    out_dir: Path | None = None,
    progress: ProgressCallback | None = None,
    cancel: threading.Event | None = None,
) -> tuple[dict, list[Track], DetectionRun]:
    run = run_detection(video_path, params, out_dir=out_dir, progress=progress, cancel=cancel)
    if progress:
        progress("Tracking and measuring", 1.0)
    result, tracks = analyze_run(run, params)
    return result, tracks, run


def preview_detection(video_path: str | Path, params: AnalysisParams, frame: int) -> dict:
    """Detect bubbles on one frame, to tune the detector before a full run."""
    video_path = Path(video_path)
    info = probe(video_path)
    indices = frame_plan(params, info)
    roi, transform, service = _prepare(params, video_path, info, indices)
    image_bgr = read_frame(video_path, min(max(frame, 0), info.frame_count - 1))
    image = Image.fromarray(cv2.cvtColor(transform.apply(image_bgr), cv2.COLOR_BGR2RGB))
    result = service.detect_in_image(image)
    boxes = [transform.to_original(d.box) + (d.confidence,) for d in result.detections]
    outlines = [_outline(d, transform) for d in result.detections]
    return {
        "frame": image_bgr,
        "boxes": boxes,
        "outlines": outlines,
        "roi": roi,
        "inference_ms": result.inference_ms,
    }
