"""Classical (OpenCV) bubble detector, packaged as a detect_image_engine backend.

It needs no training data, so it works out of the box on any fermentation video,
and its output can pre-label frames to fine-tune a YOLO bubble model with the
engine's training pipeline.

Serve it with the engine itself, no code change there::

    DETECT_BACKEND=fermentation_analyzer.detection.opencv_bubbles:OpenCVBubbleDetector \\
    DETECT_MODEL_WEIGHTS="opencv-bubbles?min_diameter=3&max_diameter=60" \\
    DETECT_TARGET_CLASSES=bubble DETECT_MAX_DETECTIONS=2000 uvicorn app.main:app

How it works: subtract a background (the temporal median frame given with
:meth:`set_reference`, or a heavily blurred copy of the frame), threshold the
contrast at ``sensitivity`` robust noise sigmas, fill the bubble rims, split
touching bubbles with a distance-transform watershed, and keep round blobs in
the diameter range. Boxes are the moment-equivalent ellipse of each blob,
centred on its sub-pixel centroid, so sizes and velocities stay accurate for
small bubbles.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass, field, fields
from urllib.parse import parse_qsl

import cv2
import numpy as np
from app.detectors import Detection, Detector, DetectorConfig
from PIL import Image

LABEL = "bubble"


@dataclass(frozen=True)
class BubbleDetection(Detection):
    """A :class:`Detection` that also carries the bubble's outline.

    ``contour`` is a closed polygon, (k, 2) float32 pixel coordinates of the input
    image. The engine's HTTP API ignores it; the analyzer stores and draws it.
    """

    contour: np.ndarray | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class BubbleDetectorParams:
    min_diameter: float = 3.0
    max_diameter: float = 80.0
    sensitivity: float = 4.0
    min_contrast: float = 6.0
    polarity: str = "both"  # both | dark | bright
    min_circularity: float = 0.3
    split_touching: bool = True
    smooth_sigma: float = 1.0  # detection smoothing
    edge_sigma: float = 0.5  # smoothing of the map used to place the edges
    edge_level: float = 0.38  # bubble edge, as a fraction of the blob's peak contrast

    @classmethod
    def from_spec(cls, spec: str | None) -> BubbleDetectorParams:
        """Parse ``"opencv-bubbles?min_diameter=4&polarity=dark"`` (engine weights string)."""
        if not spec or "?" not in spec:
            return cls()
        types = {f.name: f.type for f in fields(cls)}
        values: dict[str, object] = {}
        for key, raw in parse_qsl(spec.split("?", 1)[1]):
            if key not in types:
                raise ValueError(f"Unknown bubble detector parameter {key!r}")
            kind = types[key]
            if kind in ("bool", bool):
                values[key] = raw.lower() in ("1", "true", "yes", "on")
            elif kind in ("float", float):
                values[key] = float(raw)
            else:
                values[key] = raw
        return cls(**values)


@dataclass(frozen=True)
class Blob:
    cx: float
    cy: float
    width: float
    height: float
    area: float
    circularity: float
    confidence: float
    contour: np.ndarray | None = field(default=None, compare=False, repr=False)

    @property
    def box(self) -> tuple[float, float, float, float]:
        return (
            self.cx - self.width / 2,
            self.cy - self.height / 2,
            self.cx + self.width / 2,
            self.cy + self.height / 2,
        )


def to_gray(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"))
        return cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def local_background(gray: np.ndarray, max_diameter: float) -> np.ndarray:
    """Illumination estimate: a blur much wider than the largest bubble (computed at 1/4 size)."""
    height, width = gray.shape
    factor = 4 if min(height, width) >= 64 else 1
    small = cv2.resize(
        gray.astype(np.float32),
        (max(1, width // factor), max(1, height // factor)),
        interpolation=cv2.INTER_AREA,
    )
    sigma = max(2.0, 0.75 * max_diameter / factor)
    small = cv2.GaussianBlur(small, (0, 0), sigma)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


class OpenCVBubbleDetector(Detector):
    """Single class (``bubble``) detector. Stateless unless a reference background is set."""

    backend_name = "opencv-bubbles"

    def __init__(
        self,
        config: DetectorConfig | None = None,
        params: BubbleDetectorParams | None = None,
    ) -> None:
        super().__init__(config or DetectorConfig(weights="opencv-bubbles", max_detections=5000))
        self.params = params or BubbleDetectorParams.from_spec(self.config.weights)
        self._reference: np.ndarray | None = None

    @property
    def labels(self) -> dict[int, str]:
        return {0: LABEL}

    @property
    def reference(self) -> np.ndarray | None:
        return self._reference

    def set_reference(self, background: np.ndarray | None) -> None:
        """Static background (gray, same size as the frames), e.g. the temporal median."""
        self._reference = None if background is None else background.astype(np.float32)

    def predict(
        self,
        image: Image.Image,
        *,
        min_confidence: float,
        class_ids: Collection[int] | None = None,
    ) -> list[Detection]:
        if class_ids is not None and 0 not in class_ids:
            return []
        blobs = [b for b in self.find_blobs(to_gray(image)) if b.confidence >= min_confidence]
        blobs.sort(key=lambda b: b.confidence, reverse=True)
        return [
            BubbleDetection(
                label=LABEL,
                class_id=0,
                confidence=round(b.confidence, 4),
                box=b.box,
                contour=b.contour,
            )
            for b in blobs[: self.config.max_detections]
        ]

    # ------------------------------------------------------------------ core
    def response(self, gray: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        """Contrast map (higher = more bubble-like), its detection threshold, and a
        less smoothed contrast map used to locate the bubble edges."""
        p = self.params
        frame = gray.astype(np.float32)
        if self._reference is not None and self._reference.shape == frame.shape:
            background = self._reference
        else:
            background = local_background(frame, p.max_diameter)
        diff = frame - background
        step = 4 if diff.size > 40_000 else 1
        sample = diff[::step, ::step]
        offset = float(np.median(sample))  # global flicker / exposure drift
        diff -= offset
        fine = cv2.GaussianBlur(diff, (0, 0), p.edge_sigma) if p.edge_sigma > 0 else diff
        if p.smooth_sigma > 0:
            diff = cv2.GaussianBlur(diff, (0, 0), p.smooth_sigma)
        sample = diff[::step, ::step]
        sigma = 1.4826 * float(np.median(np.abs(sample - np.median(sample))))
        threshold = max(p.sensitivity * sigma, p.min_contrast, 1e-3)
        return self._polarity(diff), threshold, self._polarity(fine)

    def _polarity(self, diff: np.ndarray) -> np.ndarray:
        if self.params.polarity == "dark":
            return -diff
        if self.params.polarity == "bright":
            return diff
        return np.abs(diff)

    def find_blobs(self, gray: np.ndarray) -> list[Blob]:
        p = self.params
        resp, threshold, fine = self.response(gray)
        mask = (resp > threshold).astype(np.uint8)
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        # Bubbles often show only their rim (dark ring, bright centre): fill holes.
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)

        min_area = math.pi / 4 * p.min_diameter**2
        blobs: list[Blob] = []
        count, labels, stats, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
        for index in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[index])
            if area < max(2.0, 0.5 * min_area):
                continue
            if max(w, h) > 2.5 * p.max_diameter:
                continue
            patch = (labels[y : y + h, x : x + w] == index).astype(np.uint8)
            for piece in self._pieces(patch, min_area):
                blob = self._measure(
                    piece, x, y, resp[y : y + h, x : x + w], fine[y : y + h, x : x + w], threshold
                )
                if blob is not None:
                    blobs.append(blob)
        return blobs

    def _pieces(self, patch: np.ndarray, min_area: float) -> list[np.ndarray]:
        contours, _ = cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []
        contour = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(contour)
        hull_area = max(cv2.contourArea(hull), 1.0)
        area = float(patch.sum())
        solidity = area / hull_area
        if solidity < 0.65:
            # An open rim (C shape): the bubble is its convex hull.
            filled = np.zeros_like(patch)
            cv2.drawContours(filled, [hull], -1, 1, thickness=cv2.FILLED)
            return [filled]
        if self.params.split_touching and solidity < 0.97 and area >= 4 * min_area:
            return self._split(patch, min_area)
        return [patch]

    def _split(self, patch: np.ndarray, min_area: float) -> list[np.ndarray]:
        """Separate touching bubbles: one disc per distance-transform peak.

        Two peaks only count as two bubbles when the blob narrows between them (a
        neck), so elongated, motion-blurred bubbles are not cut into pieces.
        """
        padded = cv2.copyMakeBorder(patch, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        dist = cv2.distanceTransform(padded, cv2.DIST_L2, 3)
        min_radius = math.sqrt(min_area / math.pi)
        size = 2 * max(1, round(min_radius)) + 1
        peaks = (dist >= cv2.dilate(dist, np.ones((size, size), np.uint8)) - 1e-6) & (
            dist >= max(1.0, 0.7 * min_radius)
        )
        count, labels = cv2.connectedComponents(peaks.astype(np.uint8))
        if count - 1 < 2:
            return [patch]
        centres = []
        for label in range(1, count):
            ys, xs = np.nonzero(labels == label)
            i = int(np.argmax(dist[ys, xs]))
            centres.append((xs[i], ys[i], float(dist[ys[i], xs[i]])))
        group = list(range(len(centres)))

        def root(i: int) -> int:
            while group[i] != i:
                i = group[i]
            return i

        for i, (xa, ya, da) in enumerate(centres):
            for j in range(i + 1, len(centres)):
                xb, yb, db = centres[j]
                samples = max(2, int(math.hypot(xb - xa, yb - ya)))
                xs = np.linspace(xa, xb, samples).round().astype(int)
                ys = np.linspace(ya, yb, samples).round().astype(int)
                if dist[ys, xs].min() >= 0.75 * min(da, db):  # no neck: same bubble
                    group[root(j)] = root(i)
        roots = sorted({root(i) for i in range(len(centres))})
        if len(roots) < 2:
            return [patch]
        # One circle per group (its deepest peak); each pixel goes to the circle it
        # lies deepest inside, which separates overlapping discs exactly.
        circles = []
        for r in roots:
            members = [c for i, c in enumerate(centres) if root(i) == r]
            circles.append(max(members, key=lambda c: c[2]))
        ys, xs = np.nonzero(patch)
        cx = np.array([c[0] - 1 for c in circles], dtype=float)  # padded -> patch
        cy = np.array([c[1] - 1 for c in circles], dtype=float)
        radius = np.array([c[2] for c in circles])
        depth = np.hypot(xs[:, None] - cx[None, :], ys[:, None] - cy[None, :]) - radius[None, :]
        owner = np.argmin(depth, axis=1)
        pieces = []
        for k in range(len(circles)):
            piece = np.zeros_like(patch)
            piece[ys[owner == k], xs[owner == k]] = 1
            if piece.sum() >= 0.5 * min_area:
                pieces.append(piece)
        return pieces or [patch]

    def _measure(
        self,
        piece: np.ndarray,
        x0: int,
        y0: int,
        resp: np.ndarray,
        fine: np.ndarray,
        threshold: float,
    ) -> Blob | None:
        p = self.params
        if not piece.any():
            return None
        peak = float(resp[piece > 0].max())
        # Size at a fixed fraction of the blob's own contrast (like a full width at
        # half maximum), on a lightly smoothed map, so that sizes depend neither on
        # the noise threshold nor on the detection smoothing.
        level = p.edge_level * float(fine[piece > 0].max())
        points = cv2.findNonZero(((fine > level) & (piece > 0)).astype(np.uint8))
        if points is not None and len(points) >= 3:
            refined = np.zeros_like(piece)
            cv2.drawContours(refined, [cv2.convexHull(points)], -1, 1, thickness=cv2.FILLED)
            piece = refined & piece
        moments = cv2.moments(piece, binaryImage=True)
        area = moments["m00"]
        if area <= 0:
            return None
        diameter = math.sqrt(4 * area / math.pi)
        if not p.min_diameter <= diameter <= p.max_diameter:
            return None
        contours, _ = cv2.findContours(piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        outline = max(contours, key=cv2.contourArea)
        perimeter = max(cv2.arcLength(outline, True), 1.0)
        circularity = min(1.0, 4 * math.pi * area / (perimeter + math.pi) ** 2 * 1.15)
        if circularity < p.min_circularity:
            return None
        # Moment-equivalent ellipse: a uniform ellipse of width W has var_x = W²/16.
        # Subtracting 1/12 px² removes the pixel discretisation bias of small blobs.
        width = 4 * math.sqrt(max(moments["mu20"] / area - 1 / 12, 0.25))
        height = 4 * math.sqrt(max(moments["mu02"] / area - 1 / 12, 0.25))
        snr = peak / threshold
        confidence = (1 - math.exp(-1.5 * snr)) * (0.55 + 0.45 * circularity)
        cx, cy = moments["m10"] / area, moments["m01"] / area
        return Blob(
            cx=x0 + cx,
            cy=y0 + cy,
            width=width,
            height=height,
            area=area,
            circularity=circularity,
            confidence=min(confidence, 1.0),
            contour=_outline(outline, cx, cy) + np.float32([x0, y0]),
        )


def _outline(contour: np.ndarray, cx: float, cy: float) -> np.ndarray:
    """Simplified polygon on the blob's outer edge.

    The traced contour joins the centres of the boundary pixels, half a pixel
    inside the edge: push each vertex out by 0.5 px from the centroid.
    """
    points = cv2.approxPolyDP(contour, 0.5, True).reshape(-1, 2).astype(np.float32)
    offset = points - np.float32([cx, cy])
    distance = np.maximum(np.hypot(offset[:, 0], offset[:, 1]), 1e-3)[:, None]
    return points + offset / distance * 0.5
