"""Bubble outlines (polygons), stored compactly next to the detections."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Outlines:
    """One polygon per detection, packed: detection ``i`` owns
    ``points[offsets[i]:offsets[i + 1]]`` (original-frame pixels). An empty
    slice means the detector gave only a box (e.g. a YOLO model)."""

    offsets: np.ndarray  # (N + 1,) int64
    points: np.ndarray  # (M, 2) float32

    @classmethod
    def pack(cls, polygons: Sequence[np.ndarray | None]) -> Outlines:
        sizes = [0 if p is None else len(p) for p in polygons]
        offsets = np.zeros(len(polygons) + 1, dtype=np.int64)
        np.cumsum(sizes, out=offsets[1:])
        chunks = [np.asarray(p, np.float32).reshape(-1, 2) for p in polygons if p is not None]
        points = np.concatenate(chunks) if chunks else np.zeros((0, 2), np.float32)
        return cls(offsets, points)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def get(self, index: int) -> np.ndarray | None:
        if not 0 <= index < len(self):
            return None
        polygon = self.points[self.offsets[index] : self.offsets[index + 1]]
        return polygon if len(polygon) >= 3 else None

    @property
    def available(self) -> bool:
        return len(self.points) > 0
