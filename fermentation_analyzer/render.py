"""Overlays: annotated frames for the viewer and a trajectory map."""

from __future__ import annotations

import colorsys
from dataclasses import dataclass

import cv2
import numpy as np

from fermentation_analyzer.outlines import Outlines
from fermentation_analyzer.tracking import Track


def track_color(track_id: int) -> tuple[int, int, int]:
    hue = (track_id * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


OUTLINES = ("contour", "ellipse", "none")


@dataclass
class TrackIndex:
    """Track observations sorted by step, for fast per-frame lookups.

    ``det`` is the index of the detection behind each observation (to find its
    outline); ``None`` for analyses made before outlines were stored.
    """

    track_id: np.ndarray
    step: np.ndarray
    x: np.ndarray
    y: np.ndarray
    w: np.ndarray
    h: np.ndarray
    det: np.ndarray | None = None

    @classmethod
    def from_tracks(cls, tracks: list[Track]) -> TrackIndex:
        rows = [
            (t.id, s, x, y, w, h, d)
            for t in tracks
            for s, x, y, w, h, d in zip(t.steps, t.x, t.y, t.w, t.h, t.det_index, strict=True)
        ]
        a = np.asarray(rows, dtype=np.float64).reshape(-1, 7)
        a = a[np.argsort(a[:, 1], kind="stable")]
        return cls(
            a[:, 0].astype(int),
            a[:, 1].astype(int),
            a[:, 2],
            a[:, 3],
            a[:, 4],
            a[:, 5],
            a[:, 6].astype(np.int64),
        )

    @classmethod
    def from_arrays(cls, arrays) -> TrackIndex:
        names = getattr(arrays, "files", arrays)
        return cls(
            *(arrays[k] for k in ("track_id", "step", "x", "y", "w", "h")),
            det=arrays["det"] if "det" in names else None,
        )

    def arrays(self) -> dict[str, np.ndarray]:
        out = {
            "track_id": self.track_id,
            "step": self.step,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
        }
        if self.det is not None:
            out["det"] = self.det
        return out

    def window(self, first: int, last: int) -> slice:
        lo = int(np.searchsorted(self.step, first, side="left"))
        hi = int(np.searchsorted(self.step, last, side="right"))
        return slice(lo, hi)


def _label(image: np.ndarray, text: str, org: tuple[int, int], scale: float) -> None:
    """White text on a translucent dark box (only the box region is blended)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1 if scale < 0.8 else 2
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    x, y = org
    pad = round(6 * scale / 0.6)
    top, bottom = max(0, y - th - pad), min(image.shape[0], y + base + pad)
    left, right = max(0, x - pad), min(image.shape[1], x + tw + pad)
    box = image[top:bottom, left:right]
    box[:] = (box * 0.4 + 20 * 0.6).astype(image.dtype)
    cv2.putText(image, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def _shape(
    out: np.ndarray,
    kind: str,
    polygon: np.ndarray | None,
    centre: tuple[float, float],
    size: tuple[float, float],
    s: float,
    color: tuple[int, int, int],
    thick: int,
) -> None:
    """Bubble outline: its contour when known (else the fitted ellipse), or nothing."""
    if kind == "none":
        return
    if kind == "contour" and polygon is not None:
        cv2.polylines(
            out,
            [np.round(polygon * (s * 16)).astype(np.int32)],
            True,
            color,
            thick,
            cv2.LINE_AA,
            shift=4,
        )
        return
    (cx, cy), (w, h) = centre, size
    cv2.ellipse(
        out,
        (round(cx * s * 16), round(cy * s * 16)),
        (max(16, round(w * s * 8)), max(16, round(h * s * 8))),
        0,
        0,
        360,
        color,
        thick,
        cv2.LINE_AA,
        shift=4,
    )


def _trail(out, xs, ys, radius: float, s: float, color, thick: int) -> None:
    """Recent path, stopped at the bubble's edge so that it does not hide the bubble."""
    points = np.stack([xs, ys], axis=1).astype(np.float64)
    head = points[-1]
    keep = np.hypot(*(points[:-1] - head).T) > radius + 1
    points = points[:-1][keep]
    if not len(points):
        return
    direction = points[-1] - head
    edge = head + direction / np.linalg.norm(direction) * (radius + 1)
    points = np.vstack([points, edge]) * (s * 16)
    cv2.polylines(
        out, [np.round(points).astype(np.int32)], False, color, thick, cv2.LINE_AA, shift=4
    )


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
    det_ids: np.ndarray | None = None,
    outlines: Outlines | None = None,
    outline: str = "contour",
    trail: int = 15,
    labels: bool = True,
    untracked: bool = True,
    hud: bool = True,
    guides: bool = True,
) -> np.ndarray:
    """Draw the region, counting line, bubble outlines, numbers and recent paths.

    ``image`` is the frame scaled by ``scale``; every coordinate is in original
    pixels. ``det`` holds this step's detections, ``det_ids`` their global
    indices (to look up their outlines and tell tracked from untracked ones).
    """
    out = image.copy()
    s = scale
    thick = max(1, round(out.shape[1] / 900))
    if guides:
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
        dash = max(8, 8 * thick)
        for xa in range(round(x0 * s), round(x1 * s), round(dash * 1.75)):
            cv2.line(
                out,
                (xa, ly),
                (min(xa + dash, round(x1 * s)), ly),
                (255, 220, 0),
                thick,
                cv2.LINE_AA,
            )

    def polygon(det_id) -> np.ndarray | None:
        return outlines.get(int(det_id)) if outlines is not None and det_id is not None else None

    window = index.window(step - trail, step)
    ids = index.track_id[window]
    steps = index.step[window]
    obs_det = index.det[window] if index.det is not None else None
    xs, ys = index.x[window], index.y[window]
    ws, hs = index.w[window], index.h[window]
    tracked_dets: set[int] = set()
    tracked_positions: set[tuple[int, int]] = set()
    count = 0
    for track_id in np.unique(ids):
        sel = np.flatnonzero(ids == track_id)
        color = track_color(int(track_id))
        last = sel[-1]
        if steps[last] != step:  # not in this frame (yet, or any more)
            continue
        if trail and len(sel) > 1:
            _trail(out, xs[sel], ys[sel], max(ws[last], hs[last]) / 2, s, color, thick)
        count += 1
        det_id = int(obs_det[last]) if obs_det is not None else None
        if det_id is not None:
            tracked_dets.add(det_id)
        tracked_positions.add((round(xs[last]), round(ys[last])))
        _shape(
            out,
            outline,
            polygon(det_id),
            (xs[last], ys[last]),
            (ws[last], hs[last]),
            s,
            color,
            thick,
        )
        if labels:
            corner = ((xs[last] + ws[last] / 2) * s + 2, (ys[last] - hs[last] / 2) * s)
            cv2.putText(
                out,
                str(int(track_id)),
                (round(corner[0]), round(corner[1])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35 + 0.12 * thick,
                color,
                max(1, thick - 1),
                cv2.LINE_AA,
            )
    if untracked and len(det):
        ids_here = det_ids if det_ids is not None else [None] * len(det)
        for det_id, (cx, cy, w, h, _) in zip(ids_here, det, strict=True):
            if det_id is not None and index.det is not None:
                if int(det_id) in tracked_dets:
                    continue
            elif (round(cx), round(cy)) in tracked_positions:
                continue
            _shape(out, outline, polygon(det_id), (cx, cy), (w, h), s, (150, 150, 150), 1)
    if hud:
        text = f"t = {time_s:6.2f} s   bubbles: {count}"
        _label(out, text, (round(10 * thick), round(24 * thick)), 0.5 + 0.12 * thick)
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
