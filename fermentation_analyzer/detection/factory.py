"""Build the engine's DetectionService around the detector chosen in the parameters."""

from __future__ import annotations

from app.detectors import Detector, DetectorConfig, create_detector
from app.service import DetectionService

from fermentation_analyzer.detection.opencv_bubbles import (
    LABEL,
    BubbleDetectorParams,
    OpenCVBubbleDetector,
)
from fermentation_analyzer.detection.remote import RemoteEngineDetector
from fermentation_analyzer.params import DetectorParams


class DetectorSetupError(ValueError):
    pass


def opencv_params(params: DetectorParams, scale: float = 1.0) -> BubbleDetectorParams:
    """Detector settings in the pixels of the (possibly downscaled) processed image."""
    return BubbleDetectorParams(
        min_diameter=max(1.5, params.min_diameter_px * scale),
        max_diameter=max(3.0, params.max_diameter_px * scale),
        sensitivity=params.sensitivity,
        min_contrast=params.min_contrast,
        polarity=params.polarity,
        min_circularity=params.min_circularity,
        split_touching=params.split_touching,
    )


def build_detector(params: DetectorParams, scale: float = 1.0) -> Detector:
    if params.kind == "opencv":
        return OpenCVBubbleDetector(
            DetectorConfig(weights="opencv-bubbles", max_detections=params.max_detections),
            opencv_params(params, scale),
        )
    if params.kind == "engine":
        if not params.engine_weights:
            raise DetectorSetupError("engine_weights is required for an engine model")
        config = DetectorConfig(
            weights=params.engine_weights,
            arch=params.engine_arch,
            device=params.device,
            image_size=params.image_size,
            max_detections=params.max_detections,
        )
        try:
            return create_detector(params.engine_backend, config)
        except Exception as exc:  # backend import / weight loading errors
            raise DetectorSetupError(f"Cannot load the engine model: {exc}") from exc
    if params.kind == "remote":
        if not params.engine_url:
            raise DetectorSetupError("engine_url is required for a remote engine")
        try:
            return RemoteEngineDetector(params.engine_url)
        except Exception as exc:
            raise DetectorSetupError(str(exc)) from exc
    raise DetectorSetupError(f"Unknown detector kind {params.kind!r}")


def bubble_classes(detector: Detector, requested: list[str]) -> list[str]:
    """Classes counted as bubbles: the requested ones, else ``bubble``, else all."""
    names = {name.lower() for name in detector.labels.values()}
    if requested:
        unknown = [name for name in requested if name.lower() not in names]
        if unknown:
            raise DetectorSetupError(
                f"Unknown class(es) {', '.join(unknown)}; the model knows: "
                f"{', '.join(sorted(names)[:30])}"
            )
        return requested
    return [LABEL] if LABEL in names else ["*"]


def build_service(params: DetectorParams, scale: float = 1.0) -> DetectionService:
    """The detect_image_engine DetectionService: class filter, thresholds, locking, timing."""
    detector = build_detector(params, scale)
    return DetectionService(
        detector,
        default_classes=bubble_classes(detector, params.classes),
        confidence_threshold=params.confidence,
        max_image_pixels=10**9,
    )
