"""A detect_image_engine service reached over HTTP, seen as a local :class:`Detector`."""

from __future__ import annotations

import io
from collections.abc import Collection

import httpx
from app.detectors import Detection, Detector, DetectorConfig
from PIL import Image


class RemoteEngineError(RuntimeError):
    pass


class RemoteEngineDetector(Detector):
    """Sends each frame to ``POST {url}/v1/detect`` and maps the answer back.

    The engine caps boxes per image with ``DETECT_MAX_DETECTIONS`` (100 by
    default): raise it on the engine for dense bubble streams.
    """

    backend_name = "remote-engine"

    def __init__(self, url: str, *, timeout: float = 30.0, client: httpx.Client | None = None):
        super().__init__(DetectorConfig(weights=url))
        self.url = url.rstrip("/")
        self._client = client or httpx.Client(timeout=timeout)
        try:
            response = self._client.get(f"{self.url}/v1/model")
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RemoteEngineError(
                f"Cannot reach the detection engine at {self.url}: {exc}"
            ) from exc
        model = response.json()
        self._labels = {int(k): str(v) for k, v in model["labels"].items()}
        self.model_info = model

    @property
    def labels(self) -> dict[int, str]:
        return self._labels

    def predict(
        self,
        image: Image.Image,
        *,
        min_confidence: float,
        class_ids: Collection[int] | None = None,
    ) -> list[Detection]:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=92)
        names = "*" if class_ids is None else ",".join(self._labels[i] for i in sorted(class_ids))
        try:
            response = self._client.post(
                f"{self.url}/v1/detect",
                params={"classes": names, "confidence": min_confidence},
                files={"image": ("frame.jpg", buffer.getvalue(), "image/jpeg")},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RemoteEngineError(f"Detection engine request failed: {exc}") from exc
        return [
            Detection(
                label=item["label"],
                class_id=int(item["class_id"]),
                confidence=float(item["confidence"]),
                box=(item["box"]["x1"], item["box"]["y1"], item["box"]["x2"], item["box"]["y2"]),
            )
            for item in response.json()["detections"]
        ]

    def warmup(self) -> None:  # the remote service warms itself up
        return None
