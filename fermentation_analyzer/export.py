"""CSV / JSON exports and a YOLO training set for the detection engine."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from fermentation_analyzer.render import TrackIndex
from fermentation_analyzer.video import iter_frames

TRACK_COLUMNS = [
    "id", "n", "t_start", "t_end", "duration_s", "x0", "y0", "x1", "y1", "d_px", "d",
    "aspect_ratio", "volume", "vx", "rise_velocity", "speed", "max_speed", "rise_acceleration",
    "growth_rate", "straightness", "wobble_amplitude", "wobble_hz", "stationary", "origin", "fate",
    "crossed_line", "crossing_t", "reynolds", "eotvos", "weber", "drag_coefficient", "regime",
    "model_velocity", "velocity_ratio",
]  # fmt: skip


def tracks_csv(result: dict) -> str:
    buffer = io.StringIO()
    units = result["units"]
    buffer.write(
        f"# lengths in {units['length']}, velocities in {units['velocity']}, "
        f"volumes in {units['volume']}; x/y in original pixels\n"
    )
    writer = csv.DictWriter(buffer, fieldnames=TRACK_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for track in result["tracks"]:
        writer.writerow(track)
    return buffer.getvalue()


def detections_csv(
    frame_index: np.ndarray,
    capture_fps: float,
    det_step: np.ndarray,
    det: np.ndarray,
    index: TrackIndex,
) -> str:
    owner: dict[tuple[int, float, float], int] = {
        (int(s), round(float(x), 3), round(float(y), 3)): int(t)
        for t, s, x, y in zip(index.track_id, index.step, index.x, index.y, strict=True)
    }
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["step", "frame", "time_s", "track_id", "cx", "cy", "w", "h", "confidence"])
    t0 = frame_index[0]
    for step, (cx, cy, w, h, conf) in zip(det_step, det, strict=True):
        frame = int(frame_index[step])
        track = owner.get((int(step), round(float(cx), 3), round(float(cy), 3)), "")
        writer.writerow(
            [
                int(step),
                frame,
                f"{(frame - t0) / capture_fps:.5f}",
                track,
                f"{cx:.2f}",
                f"{cy:.2f}",
                f"{w:.2f}",
                f"{h:.2f}",
                f"{conf:.3f}",
            ]
        )
    return buffer.getvalue()


DATASET_README = """Bubble pseudo-labels for detect_image_engine fine-tuning
========================================================

images/*.jpg are frames cropped to the analysed region; labels/*.txt are YOLO boxes
(class 0 = bubble) of the bubbles that were tracked over several frames (one-frame
noise is left out). Review and correct them (CVAT, Label Studio, Roboflow), then,
in a checkout of https://github.com/marcomaggiotti/detect_image_engine:

    python -m training.prepare --source <this folder> --out datasets/bubbles
    python -m training.finetune --data datasets/bubbles/dataset.yaml \\
        --base yolo11n.pt --epochs 80 --name bubbles-v1

and analyse with the "engine" detector: weights runs/bubbles-v1/weights/best.pt.
Bubbles are small: train with a larger input size (--imgsz 960 or 1280) if they are
under ~10 pixels.
"""


def yolo_dataset_zip(job_dir: Path, run, index: TrackIndex, every: int = 1) -> bytes:
    """Frames (full resolution when the video is still there) + tracked bubbles as YOLO labels."""
    x0, y0, x1, y1 = run.roi
    steps = run.preview_steps[::every]
    stem = Path(run.video.path).stem
    if Path(run.video.path).exists():
        frames = {int(run.frame_index[s]): s for s in steps}
        source = (
            (frames[i], frame[y0:y1, x0:x1])
            for i, frame in iter_frames(run.video.path, sorted(frames))
        )
    else:
        s = run.preview_scale
        source = (
            (
                step,
                cv2.imread(str(job_dir / "frames" / f"{step}.jpg"))[
                    round(y0 * s) : round(y1 * s), round(x0 * s) : round(x1 * s)
                ],
            )
            for step in steps
            if (job_dir / "frames" / f"{step}.jpg").exists()
        )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("classes.txt", "bubble\n")
        archive.writestr("README.txt", DATASET_README)
        written = 0
        for step, crop in source:
            window = index.window(step, step)
            lines = [
                f"0 {np.clip((cx - x0) / (x1 - x0), 0, 1):.6f} "
                f"{np.clip((cy - y0) / (y1 - y0), 0, 1):.6f} "
                f"{min(w / (x1 - x0), 1):.6f} {min(h / (y1 - y0), 1):.6f}\n"
                for cx, cy, w, h in zip(
                    index.x[window], index.y[window], index.w[window], index.h[window], strict=True
                )
            ]
            name = f"{stem}_{int(run.frame_index[step]):06d}"
            ok, jpeg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if ok:
                archive.writestr(f"images/{name}.jpg", jpeg.tobytes())
                archive.writestr(f"labels/{name}.txt", "".join(lines))
                written += 1
        archive.writestr(
            "info.json", json.dumps({"images": written, "roi": run.roi, "detector": run.detector})
        )
    return buffer.getvalue()
