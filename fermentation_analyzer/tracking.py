"""Multi-bubble tracking: constant-velocity prediction + Hungarian assignment.

Bubbles of a fermenting liquid move fast compared to their size (often more
than a diameter per frame) and rise in trains of look-alike bubbles, so nearest
neighbour matching mixes them up. Here:

1. A global flow vector is estimated first, from the histogram of displacement
   vectors between consecutive frames (the peak is the dominant motion, much as in
   particle image velocimetry). New tracks start with that velocity.
2. Each track predicts its next position from its own velocity; detections are
   assigned to predictions by minimum total cost (distance + size change) with
   gating, solved exactly with the Hungarian algorithm.
3. Tracks survive a few missed frames, and short tracks are dropped as noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment

INVALID = 1e6


@dataclass
class Track:
    id: int
    steps: list[int] = field(default_factory=list)
    det_index: list[int] = field(default_factory=list)
    x: list[float] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    w: list[float] = field(default_factory=list)
    h: list[float] = field(default_factory=list)
    vx: float = 0.0
    vy: float = 0.0

    def __len__(self) -> int:
        return len(self.steps)

    @property
    def last_step(self) -> int:
        return self.steps[-1]

    @property
    def diameter(self) -> float:
        recent = slice(-5, None)
        return float(np.median(np.sqrt(np.multiply(self.w[recent], self.h[recent]))))

    def predict(self, step: int) -> tuple[float, float]:
        gap = step - self.last_step
        return self.x[-1] + self.vx * gap, self.y[-1] + self.vy * gap

    def add(self, step: int, index: int, det: np.ndarray) -> None:
        if self.steps:
            gap = step - self.last_step
            vx, vy = (det[0] - self.x[-1]) / gap, (det[1] - self.y[-1]) / gap
            if len(self.steps) == 1:
                self.vx, self.vy = vx, vy
            else:
                self.vx, self.vy = 0.4 * self.vx + 0.6 * vx, 0.4 * self.vy + 0.6 * vy
        self.steps.append(step)
        self.det_index.append(index)
        self.x.append(float(det[0]))
        self.y.append(float(det[1]))
        self.w.append(float(det[2]))
        self.h.append(float(det[3]))


def estimate_flow(
    det_step: np.ndarray, det: np.ndarray, *, max_pairs_steps: int = 200
) -> tuple[float, float, float]:
    """Dominant displacement per step (dx, dy) and its support (0-1).

    ``det`` rows are (cx, cy, w, h, conf). Uses up to ``max_pairs_steps``
    consecutive step pairs.
    """
    if len(det) < 4:
        return 0.0, 0.0, 0.0
    sizes = np.sqrt(det[:, 2] * det[:, 3])
    median_d = float(np.median(sizes))
    steps = np.unique(det_step)
    span = float(max(np.ptp(det[:, 0]), np.ptp(det[:, 1]), 1.0))
    radius = max(0.3 * span, 8 * median_d, 20.0)
    vectors, weights = [], []
    paired = 0
    for a, b in zip(steps[:-1], steps[1:], strict=True):
        if b - a != 1:
            continue
        prev, curr = det[det_step == a], det[det_step == b]
        if not len(prev) or not len(curr):
            continue
        dx = curr[:, None, 0] - prev[None, :, 0]
        dy = curr[:, None, 1] - prev[None, :, 1]
        ok = dx**2 + dy**2 <= radius**2
        size_ratio = np.log(
            np.sqrt(curr[:, None, 2] * curr[:, None, 3])
            / np.sqrt(prev[None, :, 2] * prev[None, :, 3])
        )
        # Same-size pairs count most; shorter moves win ties (periodic bubble trains).
        weight = np.exp(-((size_ratio / 0.3) ** 2)) * np.exp(-np.sqrt(dx**2 + dy**2) / radius)
        vectors.append(np.stack([dx[ok], dy[ok]], axis=1))
        weights.append(weight[ok])
        paired += len(curr)
        if len(vectors) >= max_pairs_steps:
            break
    if not vectors:
        return 0.0, 0.0, 0.0
    vec = np.concatenate(vectors)
    wts = np.concatenate(weights)
    if len(vec) < 4:
        return 0.0, 0.0, 0.0
    bin_size = max(1.0, median_d / 3)
    bins = int(math.ceil(radius / bin_size))
    edges = np.linspace(-bins * bin_size, bins * bin_size, 2 * bins + 1)
    hist, _, _ = np.histogram2d(vec[:, 0], vec[:, 1], bins=[edges, edges], weights=wts)
    hist = gaussian_filter(hist, 1.0)
    centres = (edges[:-1] + edges[1:]) / 2
    cx, cy = np.meshgrid(centres, centres, indexing="ij")
    near_zero = cx**2 + cy**2 < max(0.5 * median_d, bin_size) ** 2
    zero_peak = hist[near_zero].max() if near_zero.any() else 0.0
    moving = np.where(near_zero, -1, hist)
    i, j = np.unravel_index(np.argmax(moving), moving.shape)
    if moving[i, j] < 0.2 * zero_peak or moving[i, j] <= 0:
        return 0.0, 0.0, float(zero_peak > 0)
    px, py = centres[i], centres[j]
    close = (vec[:, 0] - px) ** 2 + (vec[:, 1] - py) ** 2 <= (1.5 * bin_size) ** 2
    if not close.any():
        return float(px), float(py), 0.0
    fx = float(np.average(vec[close, 0], weights=wts[close]))
    fy = float(np.average(vec[close, 1], weights=wts[close]))
    # Share of detections whose motion agrees with the flow.
    return fx, fy, min(1.0, float(wts[close].sum()) / max(paired, 1))


class BubbleTracker:
    def __init__(
        self,
        *,
        gate_px: float,
        max_gap: int = 2,
        size_tolerance: float = 2.5,
        prior: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.gate_px = gate_px
        self.max_gap = max_gap
        self.log_size_tolerance = math.log(size_tolerance)
        self.prior = prior
        self.active: list[Track] = []
        self.finished: list[Track] = []
        self._next_id = 1

    def update(self, step: int, det: np.ndarray, indices: np.ndarray) -> None:
        """Add the detections of one processed frame. ``det`` rows: (cx, cy, w, h, conf).

        Steps without detections may be skipped: tracks that have missed more than
        ``max_gap`` frames by now are closed before matching.
        """
        expired = [t for t in self.active if step - t.last_step > self.max_gap + 1]
        if expired:
            self.finished.extend(expired)
            self.active = [t for t in self.active if step - t.last_step <= self.max_gap + 1]
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        if self.active and len(det):
            cost = self._cost(step, det)
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols, strict=True):
                if cost[r, c] < INVALID:
                    self.active[r].add(step, int(indices[c]), det[c])
                    matched_tracks.add(r)
                    matched_dets.add(c)
        still_active = []
        for position, track in enumerate(self.active):
            if position not in matched_tracks and step - track.last_step > self.max_gap:
                self.finished.append(track)
            else:
                still_active.append(track)
        self.active = still_active
        for c in range(len(det)):
            if c not in matched_dets:
                track = Track(self._next_id, vx=self.prior[0], vy=self.prior[1])
                self._next_id += 1
                track.add(step, int(indices[c]), det[c])
                self.active.append(track)

    def _cost(self, step: int, det: np.ndarray) -> np.ndarray:
        tracks = self.active
        pred = np.array([t.predict(step) for t in tracks])
        last = np.array([(t.x[-1], t.y[-1]) for t in tracks])
        gaps = np.array([step - t.last_step for t in tracks], dtype=float)
        young = np.array([len(t) == 1 for t in tracks])
        diam = np.array([t.diameter for t in tracks])
        gate = self.gate_px * (1 + 0.5 * (gaps - 1))
        gate = np.where(young, 1.5 * gate, gate)[:, None]

        dist = np.hypot(pred[:, None, 0] - det[None, :, 0], pred[:, None, 1] - det[None, :, 1])
        cost = dist / gate
        # A one-point track has no velocity yet: also consider "it did not move".
        still = np.hypot(last[:, None, 0] - det[None, :, 0], last[:, None, 1] - det[None, :, 1])
        still_cost = still / gate + 0.3
        cost = np.where(young[:, None], np.minimum(cost, still_cost), cost)
        valid = np.where(young[:, None], np.minimum(dist, still), dist) <= gate

        det_d = np.sqrt(det[:, 2] * det[:, 3])
        size_change = np.abs(np.log(det_d[None, :] / np.maximum(diam[:, None], 1e-6)))
        valid &= size_change <= self.log_size_tolerance
        cost = cost + 0.5 * size_change / self.log_size_tolerance
        return np.where(valid, cost, INVALID)

    def finish(self) -> list[Track]:
        tracks = self.finished + self.active
        self.finished, self.active = [], []
        return sorted(tracks, key=lambda t: (t.steps[0], t.id))


def auto_gate(det: np.ndarray, flow: tuple[float, float]) -> float:
    """Default prediction gate from the typical bubble size and the flow speed."""
    median_d = float(np.median(np.sqrt(det[:, 2] * det[:, 3]))) if len(det) else 5.0
    return max(3.0 * median_d, 0.5 * math.hypot(*flow), 6.0)


def track_detections(
    det_step: np.ndarray,
    det: np.ndarray,
    *,
    gate_px: float | None = None,
    max_gap: int = 2,
    size_tolerance: float = 2.5,
    min_length: int = 4,
) -> tuple[list[Track], dict]:
    """Track every detection; returns the kept tracks and tracking diagnostics."""
    flow_x, flow_y, support = estimate_flow(det_step, det)
    gate = gate_px or auto_gate(det, (flow_x, flow_y))
    tracker = BubbleTracker(
        gate_px=gate, max_gap=max_gap, size_tolerance=size_tolerance, prior=(flow_x, flow_y)
    )
    order = np.argsort(det_step, kind="stable")
    steps = det_step[order]
    if len(steps):
        boundaries = np.flatnonzero(np.diff(steps)) + 1
        for chunk in np.split(order, boundaries):
            tracker.update(int(det_step[chunk[0]]), det[chunk], chunk)
    tracks = [t for t in tracker.finish() if len(t) >= min_length]
    for new_id, track in enumerate(tracks, start=1):
        track.id = new_id
    return tracks, {
        "flow_px_per_step": [round(flow_x, 3), round(flow_y, 3)],
        "flow_support": round(support, 3),
        "gate_px": round(gate, 2),
    }
