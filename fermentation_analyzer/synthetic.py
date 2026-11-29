"""Synthetic fermentation videos with exact ground truth.

Bubbles detach from nucleation sites (regular trains, as on the fibres and
scratches of a real vessel) or rise in from below, grow as they rise, wobble
when large, and rise at the terminal velocity of the Tomiyama model for the
chosen liquid. The scene has an amber liquid, glass shading, a reflection,
static dirt specks, sensor noise and light flicker.

Used by the tests (to check counts, sizes and velocities against the truth) and
by the web app's "demo video" button.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from fermentation_analyzer.params import LiquidParams
from fermentation_analyzer.physics import Liquid, terminal_velocity


@dataclass
class SyntheticConfig:
    width: int = 640
    height: int = 480
    fps: float = 60.0
    duration_s: float = 6.0
    px_per_mm: float = 15.0
    sites: int = 5
    emission_hz: tuple[float, float] = (3.0, 8.0)
    diameter_mm: tuple[float, float] = (0.4, 1.1)
    growth_mm_s: float = 0.12
    free_rate_hz: float = 3.0
    noise: float = 2.5
    specks: int = 6
    warmup_s: float = 1.5
    acceleration_time_s: float = 0.03
    seed: int = 7
    liquid: LiquidParams = field(default_factory=LiquidParams)


@dataclass
class _Bubble:
    id: int
    source: int | None  # nucleation site index, None = entered from below
    x0: float
    y: float
    d_mm: float
    birth_t: float
    wobble_amp: float
    wobble_hz: float
    phase: float


def _liquid(params: LiquidParams) -> Liquid:
    return Liquid(
        params.density_kg_m3, params.viscosity_mpa_s / 1000, params.surface_tension_mn_m / 1000
    )


def _background(cfg: SyntheticConfig, rng: np.random.Generator) -> np.ndarray:
    h, w = cfg.height, cfg.width
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shade = 0.78 + 0.22 * np.cos((xx / w - 0.5) * math.pi * 1.1)  # curved glass
    shade *= 0.9 + 0.15 * (1 - yy / h)  # light from above
    texture = cv2.resize(rng.normal(0, 1, (h // 24 + 1, w // 24 + 1)).astype(np.float32), (w, h))
    base = np.array([30.0, 118.0, 188.0], np.float32)  # amber (BGR)
    image = base[None, None, :] * shade[..., None] + 5.0 * texture[..., None]
    band = np.exp(-(((xx - 0.17 * w) / 9.0) ** 2))  # reflection on the glass
    image += 45.0 * band[..., None]
    for _ in range(cfg.specks):  # static dirt on the glass
        cx, cy = rng.uniform(20, w - 20), rng.uniform(20, h - 20)
        radius = rng.uniform(1.5, 3.0)
        spot = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * radius**2))
        image *= (1 - 0.45 * spot)[..., None]
    return image


def _draw_bubble(frame: np.ndarray, cx: float, cy: float, w: float, h: float) -> None:
    a, b = w / 2, h / 2
    x0, x1 = max(0, math.floor(cx - a - 2)), min(frame.shape[1], math.ceil(cx + a + 3))
    y0, y1 = max(0, math.floor(cy - b - 2)), min(frame.shape[0], math.ceil(cy + b + 3))
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    rho = np.sqrt(((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2)
    soft = 0.8 / min(a, b)
    inside = np.clip((1 - rho) / soft + 0.5, 0, 1)
    rim = max(1.2, 0.3 * min(a, b)) / min(a, b)
    ring = inside * np.clip((rho - (1 - rim)) / soft + 0.5, 0, 1)
    core = inside - ring
    spot_r = 0.18 * max(a, b) + 0.4
    highlight = np.exp(-((xx - (cx - 0.3 * a)) ** 2 + (yy - (cy - 0.3 * b)) ** 2) / (2 * spot_r**2))
    patch = frame[y0:y1, x0:x1]
    patch *= (1 - 0.55 * ring)[..., None]
    patch += (12.0 * core + 90.0 * highlight * core)[..., None]


def generate(path: str | Path, cfg: SyntheticConfig | None = None) -> dict:
    """Write the video to ``path`` and its ground truth to ``<path>.truth.json``."""
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)
    liquid = _liquid(cfg.liquid)
    background = _background(cfg, rng)
    w, h, fps = cfg.width, cfg.height, cfg.fps
    dt = 1.0 / fps
    mm = cfg.px_per_mm

    sites = []
    for index in range(cfg.sites):
        span = (w - 80) / max(cfg.sites, 1)
        sites.append(
            {
                "id": index,
                "x": float(40 + span * (index + 0.5) + rng.uniform(-0.2, 0.2) * span),
                "y": float(rng.uniform(0.6, 0.92) * h),
                "frequency_hz": float(rng.uniform(*cfg.emission_hz)),
                "d_mm": float(rng.uniform(*cfg.diameter_mm)),
                "next_t": -cfg.warmup_s + float(rng.uniform(0, 0.3)),
            }
        )

    bubbles: list[_Bubble] = []
    next_id = 0
    next_free_t = -cfg.warmup_s + rng.exponential(1 / cfg.free_rate_hz) if cfg.free_rate_hz else 1e9

    def spawn(source: int | None, x: float, y: float, d_mm: float, t: float) -> None:
        nonlocal next_id
        large = d_mm > 0.75
        bubbles.append(
            _Bubble(
                id=next_id,
                source=source,
                x0=x,
                y=y,
                d_mm=d_mm,
                birth_t=t,
                wobble_amp=(0.12 + 0.1 * rng.random()) * d_mm * mm if large else 0.0,
                wobble_hz=float(rng.uniform(5, 9)),
                phase=float(rng.uniform(0, 2 * math.pi)),
            )
        )
        next_id += 1

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("Cannot open a video writer (mp4v)")
    frames_truth: list[list[list[float]]] = []
    total_frames = round(cfg.duration_s * fps)
    t = -cfg.warmup_s
    frame_index = -round(cfg.warmup_s * fps)
    try:
        while frame_index < total_frames:
            for site in sites:  # nucleation: regular trains with a little jitter
                while site["next_t"] <= t:
                    d = site["d_mm"] * rng.uniform(0.92, 1.08)
                    spawn(site["id"], site["x"], site["y"], d, site["next_t"])
                    site["next_t"] += rng.normal(1.0, 0.06) / site["frequency_hz"]
            while next_free_t <= t:
                d = rng.uniform(*cfg.diameter_mm)
                spawn(None, rng.uniform(15, w - 15), h + d * mm / 2 + 1, d, next_free_t)
                next_free_t += rng.exponential(1 / cfg.free_rate_hz)

            visible: list[list[float]] = []
            frame = background.copy() if frame_index >= 0 else None
            survivors = []
            for bubble in bubbles:
                age = t - bubble.birth_t
                bubble.d_mm += cfg.growth_mm_s * dt if age > 0 else 0.0
                v_term = terminal_velocity(liquid, bubble.d_mm / 1000) * 1000 * mm  # px/s
                if bubble.source is not None and cfg.acceleration_time_s > 0:
                    v_term *= 1 - math.exp(-max(age, 0) / cfg.acceleration_time_s)
                bubble.y -= v_term * dt
                d_px = bubble.d_mm * mm
                aspect = 1 + 0.25 * max(0.0, bubble.d_mm - 0.7)
                bw, bh = d_px * aspect ** (2 / 3), d_px / aspect ** (1 / 3)
                x = bubble.x0 + bubble.wobble_amp * math.sin(
                    2 * math.pi * bubble.wobble_hz * age + bubble.phase
                )
                if bubble.y + bh / 2 < -2:
                    continue
                survivors.append(bubble)
                if frame is not None and -bh / 2 < bubble.y < h + bh / 2:
                    _draw_bubble(frame, x, bubble.y, bw, bh)
                    if 0 <= bubble.y < h:
                        visible.append([bubble.id, x, bubble.y, bw, bh])
            bubbles = survivors

            if frame is not None:
                flicker = 1 + 0.01 * math.sin(2 * math.pi * 0.7 * t)
                frame = frame * flicker + rng.normal(0, cfg.noise, frame.shape)
                writer.write(np.clip(frame, 0, 255).astype(np.uint8))
                frames_truth.append(visible)
            frame_index += 1
            t += dt
    finally:
        writer.release()

    truth = {
        "config": {**asdict(cfg), "liquid": cfg.liquid.model_dump()},
        "sites": [{k: v for k, v in s.items() if k != "next_t"} for s in sites],
        "frames": frames_truth,
    }
    truth["summary"] = summarize_truth(truth, line_y=h / 2)
    Path(f"{path}.truth.json").write_text(json.dumps(truth))
    return truth


def summarize_truth(truth: dict, *, line_y: float, min_frames: int = 4) -> dict:
    """Reference numbers to compare an analysis with."""
    fps = truth["config"]["fps"]
    mm = truth["config"]["px_per_mm"]
    tracks: dict[int, list[tuple[int, float, float, float, float]]] = {}
    for index, frame in enumerate(truth["frames"]):
        for bubble_id, x, y, w, h in frame:
            tracks.setdefault(int(bubble_id), []).append((index, x, y, w, h))
    long_tracks = {k: v for k, v in tracks.items() if len(v) >= min_frames}
    crossings = 0
    velocities, diameters = [], []
    for points in long_tracks.values():
        ys = [p[2] for p in points]
        if any(a > line_y >= b for a, b in zip(ys, ys[1:], strict=False)):
            crossings += 1
        times = np.array([p[0] for p in points]) / fps
        velocities.append(-np.polyfit(times, ys, 1)[0])
        diameters.append(float(np.median([math.sqrt(p[3] * p[4]) for p in points])))
    duration = len(truth["frames"]) / fps
    return {
        "bubbles": len(long_tracks),
        "crossings": crossings,
        "crossing_rate_hz": crossings / duration,
        "mean_rise_velocity_px_s": float(np.mean(velocities)) if velocities else 0.0,
        "mean_rise_velocity_mm_s": float(np.mean(velocities)) / mm if velocities else 0.0,
        "median_diameter_px": float(np.median(diameters)) if diameters else 0.0,
        "median_diameter_mm": float(np.median(diameters)) / mm if diameters else 0.0,
        "mean_count_per_frame": float(np.mean([len(f) for f in truth["frames"]])),
        "duration_s": duration,
        "line_y": line_y,
    }
