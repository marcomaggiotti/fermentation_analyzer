"""Overlays: annotated frames for the viewer and a trajectory map."""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass

import cv2
import numpy as np

from fermentation_analyzer.tracking import Track


def track_color(track_id: int) -> tuple[int, int, int]:
    hue = (track_id * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


@dataclass
class TrackIndex:
    """Track observations sorted by step, for fast per-frame lookups."""

    track_id: np.ndarray
    step: np.ndarray
    x: np.ndarray
    y: np.ndarray
    w: np.ndarray
    h: np.ndarray

    @classmethod
    def from_tracks(cls, tracks: list[Track]) -> TrackIndex:
        rows = [
            (t.id, s, x, y, w, h)
            for t in tracks
            for s, x, y, w, h in zip(t.steps, t.x, t.y, t.w, t.h, strict=True)
        ]
        a = np.asarray(rows, dtype=np.float64).reshape(-1, 6)
        a = a[np.argsort(a[:, 1], kind="stable")]
        return cls(a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2], a[:, 3], a[:, 4], a[:, 5])

    @classmethod
    def from_arrays(cls, arrays) -> TrackIndex:
        return cls(*(arrays[k] for k in ("track_id", "step", "x", "y", "w", "h")))

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "track_id": self.track_id,
            "step": self.step,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
        }

    def window(self, first: int, last: int) -> slice:
        lo = int(np.searchsorted(self.step, first, side="left"))
        hi = int(np.searchsorted(self.step, last, side="right"))
        return slice(lo, hi)


def _label(image: np.ndarray, text: str, org: tuple[int, int], scale: float) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, 1)
    x, y = org
    overlay = image.copy()
    cv2.rectangle(overlay, (x - 6, y - th - 8), (x + tw + 6, y + base + 4), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, image, 0.4, 0, dst=image)
    cv2.putText(image, text, (x, y), font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def annotate_frame(
    image: np.ndarray,
    *,
    scale: float,
    step: int,
    time_s: float,
    index: TrackIndex,
    det: np.ndarray,
    roi: tuple[int, int, int, int],
    line_y: float,
    trail: int = 15,
    labels: bool = True,
    untracked: bool = True,
) -> np.ndarray:
    """Draw ROI, counting line, untracked detections, tracked bubbles and their trails."""
    out = image.copy()
    s = scale
    thick = max(1, round(out.shape[1] / 700))
    x0, y0, x1, y1 = roi
    cv2.rectangle(
        out,
        (round(x0 * s), round(y0 * s)),
        (round(x1 * s) - 1, round(y1 * s) - 1),
        (230, 230, 230),
        thick,
        cv2.LINE_AA,
    )
    ly = round(line_y * s)
    for xa in range(round(x0 * s), round(x1 * s), 14):
        cv2.line(out, (xa, ly), (min(xa + 8, round(x1 * s)), ly), (255, 220, 0), thick, cv2.LINE_AA)

    tracked_now: set[tuple[int, int]] = set()
    window = index.window(step - trail, step)
    ids = index.track_id[window]
    steps = index.step[window]
    xs, ys = index.x[window] * s, index.y[window] * s
    ws, hs = index.w[window] * s, index.h[window] * s
    count = 0
    for track_id in np.unique(ids):
        sel = ids == track_id
        color = track_color(int(track_id))
        points = np.stack([xs[sel], ys[sel]], axis=1)
        if len(points) > 1:
            cv2.polylines(
                out,
                [np.round(points * 16).astype(np.int32)],
                False,
                color,
                thick,
                cv2.LINE_AA,
                shift=4,
            )
        if steps[sel][-1] == step:
            count += 1
            cx, cy = points[-1]
            w, h = ws[sel][-1], hs[sel][-1]
            tracked_now.add((round(cx), round(cy)))
            cv2.ellipse(
                out,
                (round(cx * 16), round(cy * 16)),
                (max(16, round(w * 8)), max(16, round(h * 8))),
                0,
                0,
                360,
                color,
                thick,
                cv2.LINE_AA,
                shift=4,
            )
            if labels:
                cv2.putText(
                    out,
                    str(int(track_id)),
                    (round(cx + w / 2 + 2), round(cy - h / 2)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35 + 0.1 * thick,
                    color,
                    1,
                    cv2.LINE_AA,
                )
    if untracked and len(det):
        for cx, cy, w, h, _ in det:
            px, py = round(cx * s), round(cy * s)
            if (px, py) in tracked_now:
                continue
            radius = max(2, round(math.sqrt(w * h) * s / 2))
            cv2.circle(out, (px, py), radius, (150, 150, 150), 1, cv2.LINE_AA)
    _label(out, f"t = {time_s:6.2f} s   bubbles: {count}", (10, 24), 0.5 + 0.1 * thick)
    return out


def trajectory_map(
    image: np.ndarray,
    *,
    scale: float,
    tracks: list[Track],
    track_metrics: list[dict],
    sites: list[dict],
    roi: tuple[int, int, int, int],
    velocity_unit: str,
) -> np.ndarray:
    """All moving tracks coloured by rise velocity, with the nucleation sites."""
    s = scale
    out = (image.astype(np.float32) * 0.45).astype(np.uint8)
    thick = max(1, round(out.shape[1] / 700))
    by_id = {m["id"]: m for m in track_metrics}
    moving = [t for t in tracks if not by_id[t.id]["stationary"]]
    values = [by_id[t.id]["rise_velocity"] or 0.0 for t in moving]
    lo, hi = (min(values), max(values)) if values else (0.0, 1.0)
    span = max(hi - lo, 1e-9)
    for track, value in zip(moving, values, strict=True):
        level = int(255 * (value - lo) / span)
        color = cv2.applyColorMap(np.uint8([[level]]), cv2.COLORMAP_TURBO)[0, 0].tolist()
        points = np.stack([np.asarray(track.x) * s, np.asarray(track.y) * s], axis=1)
        cv2.polylines(
            out, [np.round(points * 16).astype(np.int32)], False, color, thick, cv2.LINE_AA, shift=4
        )
    for track in tracks:
        if by_id[track.id]["stationary"]:
            cv2.circle(
                out,
                (round(track.x[0] * s), round(track.y[0] * s)),
                max(3, round(by_id[track.id]["d_px"] * s / 2)),
                (255, 255, 255),
                thick,
                cv2.LINE_AA,
            )
    for site in sites:
        centre = (round(site["x"] * s), round(site["y"] * s))
        cv2.circle(out, centre, 7 + thick, (255, 0, 255), thick + 1, cv2.LINE_AA)
        cv2.putText(
            out,
            f"S{site['id']}",
            (centre[0] + 10, centre[1] + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 0, 255),
            1,
            cv2.LINE_AA,
        )
    x0, y0, x1, y1 = roi
    cv2.rectangle(
        out,
        (round(x0 * s), round(y0 * s)),
        (round(x1 * s) - 1, round(y1 * s) - 1),
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    # Colour bar.
    height, width = out.shape[:2]
    bar_w, bar_h = min(200, width // 3), 10
    bx, by = width - bar_w - 16, height - 30
    backing = out.copy()
    cv2.rectangle(backing, (bx - 8, by - 18), (bx + bar_w + 8, by + bar_h + 18), (15, 15, 15), -1)
    cv2.addWeighted(backing, 0.7, out, 0.3, 0, dst=out)
    bar = cv2.applyColorMap(
        np.linspace(0, 255, bar_w).astype(np.uint8)[None, :], cv2.COLORMAP_TURBO
    )
    out[by : by + bar_h, bx : bx + bar_w] = np.repeat(bar, bar_h, axis=0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(out, f"{lo:.3g}", (bx, by - 4), font, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    text = f"{hi:.3g} {velocity_unit}"
    (tw, _), _ = cv2.getTextSize(text, font, 0.4, 1)
    cv2.putText(out, text, (bx + bar_w - tw, by - 4), font, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(
        out, "rise velocity", (bx, by + bar_h + 13), font, 0.4, (255, 255, 255), 1, cv2.LINE_AA
    )
    return out


def draw_preview(
    image: np.ndarray, boxes: list[tuple[float, ...]], roi: tuple[int, int, int, int]
) -> np.ndarray:
    out = image.copy()
    x0, y0, x1, y1 = roi
    cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (230, 230, 230), 1)
    for cx, cy, w, h, _ in boxes:
        cv2.ellipse(
            out,
            (round(cx), round(cy)),
            (max(1, round(w / 2)), max(1, round(h / 2))),
            0,
            0,
            360,
            (0, 255, 120),
            1,
            cv2.LINE_AA,
        )
    return out
