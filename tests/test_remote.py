import cv2
import numpy as np
from app.config import Settings as EngineSettings
from app.main import create_app as create_engine_app
from fastapi.testclient import TestClient
from PIL import Image

from fermentation_analyzer.detection import OpenCVBubbleDetector, RemoteEngineDetector
from fermentation_analyzer.detection.factory import build_service
from fermentation_analyzer.params import DetectorParams


def test_remote_engine_detector_round_trip(monkeypatch):
    settings = EngineSettings(
        _env_file=None,
        target_classes=["bubble"],
        lab_enabled=False,
        warmup=False,
        model_weights="opencv-bubbles",
    )
    engine = create_engine_app(settings, detector=OpenCVBubbleDetector())
    image = np.full((200, 300, 3), 120, np.uint8)
    for x in (60, 150, 240):
        cv2.circle(image, (x, 100), 9, (50, 50, 50), 2, cv2.LINE_AA)
    with TestClient(engine) as http:
        remote = RemoteEngineDetector("http://testserver", client=http)
        assert remote.labels == {0: "bubble"}
        detections = remote.predict(Image.fromarray(image), min_confidence=0.1)
    assert len(detections) == 3 and {d.label for d in detections} == {"bubble"}


def test_service_picks_the_bubble_class():
    service = build_service(DetectorParams())
    assert service.default_class_filter.class_names == ["bubble"]
    assert service.detector.backend_name == "opencv-bubbles"
