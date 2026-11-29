import math

import cv2
import numpy as np
import pytest
from app.config import Settings as EngineSettings
from app.main import create_app as create_engine_app
from fastapi.testclient import TestClient
from PIL import Image

from fermentation_analyzer.detection import BubbleDetectorParams, OpenCVBubbleDetector
from fermentation_analyzer.video import read_frame


def scene(circles, size=(240, 320), background=120):
    image = np.full((*size, 3), background, np.uint8)
    for x, y, r in circles:
        cv2.circle(image, (x, y), r, (60, 60, 60), 2, cv2.LINE_AA)
    return Image.fromarray(image)


def test_finds_rings_with_their_size():
    circles = [(60, 60, 6), (160, 120, 10), (250, 190, 4)]
    detections = OpenCVBubbleDetector().predict(scene(circles), min_confidence=0.0)
    assert len(detections) == 3
    for x, y, r in circles:
        best = min(
            detections,
            key=lambda d: math.hypot((d.box[0] + d.box[2]) / 2 - x, (d.box[1] + d.box[3]) / 2 - y),
        )
        cx, cy = (best.box[0] + best.box[2]) / 2, (best.box[1] + best.box[3]) / 2
        width = best.box[2] - best.box[0]
        assert math.hypot(cx - x, cy - y) < 1.0
        # A 2 px anti-aliased ring reaches about r + 1.5: outer diameter ~ 2r + 3.
        assert width == pytest.approx(2 * r + 3, abs=2.0)
        assert best.label == "bubble" and best.class_id == 0


def test_respects_size_range_and_class_filter():
    detector = OpenCVBubbleDetector(params=BubbleDetectorParams(min_diameter=15))
    image = scene([(60, 60, 4), (160, 120, 12)])
    assert len(detector.predict(image, min_confidence=0.0)) == 1
    assert detector.predict(image, min_confidence=0.0, class_ids={5}) == []


def test_splits_touching_bubbles():
    image = np.full((120, 160), 120, np.uint8)
    cv2.circle(image, (60, 60), 14, 40, -1)
    cv2.circle(image, (86, 60), 14, 40, -1)
    blobs = OpenCVBubbleDetector().find_blobs(image)
    assert len(blobs) == 2


def test_parameters_from_engine_weights_string():
    params = BubbleDetectorParams.from_spec(
        "opencv-bubbles?min_diameter=4&polarity=dark&split_touching=0"
    )
    assert params.min_diameter == 4.0 and params.polarity == "dark" and not params.split_touching
    with pytest.raises(ValueError):
        BubbleDetectorParams.from_spec("opencv-bubbles?nope=1")


def test_synthetic_frame_against_truth(demo_video):
    path, truth = demo_video
    frame = read_frame(path, 60)
    detector = OpenCVBubbleDetector()
    frames = [cv2.cvtColor(read_frame(path, i), cv2.COLOR_BGR2GRAY) for i in range(0, 180, 6)]
    detector.set_reference(np.median(np.stack(frames), axis=0))
    blobs = detector.find_blobs(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    expected = truth["frames"][60]
    matched = 0
    for _, x, y, w, h in expected:
        near = [b for b in blobs if math.hypot(b.cx - x, b.cy - y) < 3]
        if near:
            matched += 1
            size = math.sqrt(near[0].width * near[0].height)
            assert size == pytest.approx(math.sqrt(w * h), rel=0.2)
    assert matched >= len(expected) - 1
    assert len(blobs) <= len(expected) + 1


def test_runs_as_a_detect_image_engine_backend():
    """The engine serves it with configuration only, as for any other backend."""
    settings = EngineSettings(
        _env_file=None,
        backend="fermentation_analyzer.detection.opencv_bubbles:OpenCVBubbleDetector",
        model_weights="opencv-bubbles?min_diameter=3",
        target_classes=["bubble"],
        lab_enabled=False,
        max_detections=500,
    )
    image = scene([(60, 60, 6), (160, 120, 10)])
    import io

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    with TestClient(create_engine_app(settings)) as client:
        model = client.get("/v1/model").json()
        assert model["backend"] == "opencv-bubbles" and model["labels"] == {"0": "bubble"}
        body = client.post("/v1/detect", files={"image": ("s.png", buffer.getvalue())}).json()
    assert body["counts"] == {"bubble": 2}
