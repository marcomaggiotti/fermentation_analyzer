import threading

import cv2
import numpy as np
import pytest
from PIL import Image

from fermentation_analyzer.detection import BubbleDetection, OpenCVBubbleDetector
from fermentation_analyzer.params import AnalysisParams, Calibration
from fermentation_analyzer.pipeline import DetectionRun, analyze_run, run_detection
from fermentation_analyzer.render import TrackIndex, annotate_frame
from fermentation_analyzer.video_export import (
    ExportCancelled,
    VideoExportOptions,
    export_annotated_video,
    find_ffmpeg,
)


@pytest.fixture(scope="module")
def analysed(demo_video, tmp_path_factory):
    path, _ = demo_video
    out = tmp_path_factory.mktemp("outlines")
    params = AnalysisParams(calibration=Calibration(px_per_mm=15), sampling={"max_frames": 60})
    run = run_detection(path, params, out_dir=out)
    result, tracks = analyze_run(run, params)
    return path, out, run, result, TrackIndex.from_tracks(tracks)


def test_detector_returns_the_bubble_outline():
    image = np.full((120, 160, 3), 120, np.uint8)
    cv2.circle(image, (60, 60), 12, (50, 50, 50), -1, cv2.LINE_AA)
    (detection,) = OpenCVBubbleDetector().predict(Image.fromarray(image), min_confidence=0)
    assert isinstance(detection, BubbleDetection)
    radius = np.hypot(detection.contour[:, 0] - 60, detection.contour[:, 1] - 60)
    assert len(detection.contour) >= 8
    assert np.all(np.abs(radius - 12.5) < 1.5)


def test_outlines_are_stored_with_the_detections(analysed):
    _, out, run, _, _ = analysed
    assert run.outlines is not None and len(run.outlines) == len(run.det)
    for i in range(0, len(run.det), 25):
        polygon = run.outlines.get(i)
        cx, cy, w, h, _ = run.det[i]
        assert polygon is not None
        assert abs(polygon[:, 0].mean() - cx) < 2 and abs(polygon[:, 1].mean() - cy) < 2
        assert np.ptp(polygon[:, 0]) == pytest.approx(w, abs=3)
    reloaded = DetectionRun.load(out)
    assert np.array_equal(reloaded.outlines.points, run.outlines.points)


def test_older_runs_without_outlines_still_load(analysed, tmp_path):
    _, out, run, _, _ = analysed
    (tmp_path / "detections.json").write_text((out / "detections.json").read_text())
    np.savez(
        tmp_path / "detections.npz", frame_index=run.frame_index, det_step=run.det_step, det=run.det
    )
    assert DetectionRun.load(tmp_path).outlines is None


def test_annotated_frames_by_outline_style(analysed):
    _, _, run, result, index = analysed
    step = 30
    frame = np.full((run.video.height, run.video.width, 3), 90, np.uint8)
    ids = np.flatnonzero(run.det_step == step)
    common = {
        "scale": 1.0,
        "step": step,
        "time_s": 0.5,
        "det": run.det[ids],
        "roi": run.roi,
        "line_y": result["summary"]["counting_line_y"],
        "untracked": True,
    }
    new = {**common, "index": index, "det_ids": ids, "outlines": run.outlines}
    contour = annotate_frame(frame, outline="contour", **new)
    ellipse = annotate_frame(frame, outline="ellipse", **new)
    bare = {"trail": 0, "labels": False, "hud": False, "guides": False}
    assert not np.array_equal(contour, ellipse)
    assert np.array_equal(annotate_frame(frame, outline="none", **new, **bare), frame)

    # Analyses made before outlines existed fall back to ellipses.
    legacy_index = TrackIndex(index.track_id, index.step, index.x, index.y, index.w, index.h)
    legacy = {**common, "index": legacy_index}
    assert np.array_equal(
        annotate_frame(frame, outline="contour", **legacy),
        annotate_frame(frame, outline="ellipse", **legacy),
    )


@pytest.mark.parametrize("use_ffmpeg", [True, False])
def test_annotated_video_export(analysed, tmp_path, use_ffmpeg):
    path, _, run, result, index = analysed
    if use_ffmpeg and find_ffmpeg() is None:
        pytest.skip("no ffmpeg with libx264")
    progress = []
    info = export_annotated_video(
        run,
        index,
        result["summary"]["counting_line_y"],
        path,
        tmp_path / "annotated",
        VideoExportOptions(max_width=320),
        progress=progress.append,
        use_ffmpeg=use_ffmpeg,
    )
    assert info["frames"] == len(run.frame_index) == 60
    assert (info["width"], info["height"]) == (320, 240)
    assert progress[-1] == 1.0
    if use_ffmpeg:
        assert info["codec"] == "H.264" and info["file"].endswith(".mp4")
        assert info["browser_playable"]
    capture = cv2.VideoCapture(str(tmp_path / info["file"]))
    frames = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames += 1
        assert frame.shape == (240, 320, 3)
    assert frames == 60


def test_export_can_be_cancelled(analysed, tmp_path):
    path, _, run, result, index = analysed
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(ExportCancelled):
        export_annotated_video(
            run, index, 240, path, tmp_path / "annotated", VideoExportOptions(), cancel=cancel
        )
    assert not list(tmp_path.glob("annotated.*"))
