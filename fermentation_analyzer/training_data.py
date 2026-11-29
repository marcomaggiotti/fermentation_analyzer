"""Synthetic bubble images with exact labels, ready to train a detection model.

Each image comes from a randomised synthetic scene (``synthetic.Scene``): liquid
colour and clarity, lighting, glass reflections, bubble look (dark rim,
highlight), sizes, density, blur, noise and JPEG compression all vary, so a
model learns bubbles rather than one particular video. Labels come from the
simulation itself, so they are exact: every bubble whose box is at least
``min_visible`` inside the image, including overlapping ones.

The zip is an Ultralytics dataset (``dataset.yaml``, ``images/{train,val}``,
``labels/{train,val}``, one class ``bubble``) that detect_image_engine trains on
directly::

    python -m training.finetune --data bubbles-synthetic/dataset.yaml \\
        --base yolo11n.pt --epochs 60 --name bubbles-syn

Train and validation images come from different scenes, so validation measures
generalisation, not memory of near-identical frames.
"""

from __future__ import annotations

import json
import math
import threading
import zipfile
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, model_validator

from fermentation_analyzer.params import LIQUID_PRESETS
from fermentation_analyzer.synthetic import Scene, SyntheticConfig

ProgressCallback = Callable[[float], None]

# BGR colours of common fermenting liquids, seen through glass.
LIQUID_COLORS: dict[str, tuple[float, float, float]] = {
    "amber beer": (30, 118, 188),
    "pale lager": (60, 170, 215),
    "dark beer": (20, 45, 90),
    "red wine": (45, 25, 120),
    "white wine": (120, 200, 225),
    "cider": (40, 140, 200),
    "kombucha": (55, 120, 165),
    "clear": (205, 205, 200),
}
DENSITIES = {
    # sites, free bubbles per second
    "low": ((1, 3), (0.5, 2.0)),
    "medium": ((3, 7), (2.0, 6.0)),
    "high": ((6, 14), (6.0, 15.0)),
}

README = """Synthetic bubble training set (fermentation_analyzer)
====================================================

{images} images ({train} train / {val} validation, {boxes} bubble boxes, {empty} without
bubbles), {width}x{height} px, one class: bubble (0). Labels are exact (from the simulation).

Train with detect_image_engine (https://github.com/marcomaggiotti/detect_image_engine):

    python -m training.finetune --data <this folder>/dataset.yaml \\
        --base yolo11n.pt --epochs 60 --name bubbles-syn

Then fine-tune on your own frames: in the analyzer, "YOLO training set" exports
real frames labelled with the tracked bubbles; correct them and continue training from
runs/bubbles-syn/weights/best.pt. Synthetic pre-training + a few hundred real
frames usually beats either alone.

Bubbles of {min_d}-{max_d} px: if your bubbles are much smaller than the training
image size, train with --imgsz {imgsz} or more.

scenes.json lists each scene's settings and the images made from it.
"""


class TrainingSetOptions(BaseModel):
    images: int = Field(300, ge=1, le=20000, description="Number of images.")
    width: int = Field(640, ge=160, le=1920)
    height: int = Field(480, ge=120, le=1920)
    min_diameter_px: float = Field(4.0, ge=2, description="Smallest bubble, pixels.")
    max_diameter_px: float = Field(40.0, ge=3, description="Largest bubble, pixels.")
    density: Literal["low", "medium", "high", "mixed"] = "mixed"
    empty_fraction: float = Field(
        0.05, ge=0, le=0.5, description="Images without bubbles (teach what is not one)."
    )
    val_fraction: float = Field(0.2, ge=0, le=0.5)
    frames_per_scene: int = Field(4, ge=1, le=50, description="Images taken from each scene.")
    min_visible: float = Field(
        0.4, ge=0.05, le=1, description="Label edge bubbles with at least this share in view."
    )
    seed: int = 0

    @model_validator(mode="after")
    def _sizes(self) -> TrainingSetOptions:
        if self.max_diameter_px <= self.min_diameter_px:
            raise ValueError("max_diameter_px must be larger than min_diameter_px")
        if self.max_diameter_px > min(self.width, self.height) / 3:
            raise ValueError("max_diameter_px is too large for the image size")
        return self


def random_scene(
    options: TrainingSetOptions, rng: np.random.Generator, *, empty: bool, seed: int
) -> tuple[SyntheticConfig, dict]:
    """A randomised scene and a short description of it."""

    def loguniform(lo: float, hi: float) -> float:
        return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))

    # Physical sizes first, then a scale that maps them into the requested pixel range.
    d_lo = loguniform(0.2, 0.9)
    d_hi = d_lo * loguniform(1.4, 4.0)
    px_lo = options.min_diameter_px / d_lo
    px_hi = options.max_diameter_px / d_hi
    px_per_mm = loguniform(px_lo, px_hi) if px_hi > px_lo else math.sqrt(px_lo * px_hi)  # px per mm
    diameter = (
        max(d_lo, options.min_diameter_px / px_per_mm),
        min(d_hi, options.max_diameter_px / px_per_mm),
    )
    if diameter[1] <= diameter[0]:
        diameter = (diameter[0], diameter[0] * 1.2)

    density = options.density
    if density == "mixed":
        density = str(rng.choice(["low", "medium", "high"], p=[0.3, 0.4, 0.3]))
    (sites_lo, sites_hi), (free_lo, free_hi) = DENSITIES[density]
    color_name = str(rng.choice(list(LIQUID_COLORS)))
    color = np.array(LIQUID_COLORS[color_name]) * rng.uniform(0.85, 1.15, 3)
    preset = LIQUID_PRESETS[str(rng.choice(list(LIQUID_PRESETS)))]

    cfg = SyntheticConfig(
        width=options.width,
        height=options.height,
        fps=30.0,  # still images: the physics only needs to place the bubbles
        duration_s=0.25 * options.frames_per_scene,
        px_per_mm=px_per_mm,
        sites=0 if empty else int(rng.integers(sites_lo, sites_hi + 1)),
        emission_hz=(2.0, float(rng.uniform(5, 15))),
        diameter_mm=diameter,
        growth_mm_s=float(rng.uniform(0, 0.3)),
        free_rate_hz=0.0 if empty else float(rng.uniform(free_lo, free_hi)),
        noise=float(rng.uniform(1.0, 6.0)),
        specks=int(rng.integers(0, 13)),
        warmup_s=float(rng.uniform(0.8, 2.5)),
        seed=seed,
        liquid=preset,
        site_y=(0.3, 0.97),
        liquid_bgr=tuple(float(c) for c in np.clip(color, 5, 250)),
        brightness=float(rng.uniform(0.65, 1.25)),
        shading=float(rng.uniform(0.0, 0.35)),
        texture=float(rng.uniform(1.0, 10.0)),
        reflection=float(rng.uniform(15, 80)) if rng.random() < 0.6 else 0.0,
        reflection_x=float(rng.uniform(0.05, 0.95)),
        rim_darkness=float(rng.uniform(0.3, 0.75)),
        core_brightness=float(rng.uniform(-10, 25)),
        highlight=float(rng.uniform(30, 140)),
        blur_sigma=float(rng.uniform(0.3, 1.3)) if rng.random() < 0.5 else 0.0,
        flicker=float(rng.uniform(0, 0.02)),
    )
    return cfg, {"density": "none" if empty else density, "liquid_color": color_name}


def yolo_labels(
    bubbles: list[list[float]], width: int, height: int, min_visible: float
) -> list[tuple[float, float, float, float]]:
    """Visible part of each bubble as a normalised (xc, yc, w, h) box."""
    boxes = []
    for _, cx, cy, w, h in bubbles:
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        vx1, vy1 = max(x1, 0.0), max(y1, 0.0)
        vx2, vy2 = min(x2, float(width)), min(y2, float(height))
        if vx2 - vx1 < 2 or vy2 - vy1 < 2:
            continue
        if (vx2 - vx1) * (vy2 - vy1) < min_visible * w * h:
            continue
        boxes.append(
            (
                (vx1 + vx2) / 2 / width,
                (vy1 + vy2) / 2 / height,
                (vx2 - vx1) / width,
                (vy2 - vy1) / height,
            )
        )
    return boxes


def draw_boxes(image: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> np.ndarray:
    out = image.copy()
    height, width = out.shape[:2]
    for xc, yc, w, h in boxes:
        x1, y1 = round((xc - w / 2) * width), round((yc - h / 2) * height)
        x2, y2 = round((xc + w / 2) * width), round((yc + h / 2) * height)
        cv2.rectangle(out, (x1, y1), (x2, y2), (60, 255, 120), 1, cv2.LINE_AA)
    return out


def build_training_set(
    out_zip: Path,
    options: TrainingSetOptions,
    *,
    previews: Path | None = None,
    progress: ProgressCallback | None = None,
    cancel: threading.Event | None = None,
) -> dict:
    """Write the dataset zip; return its statistics."""
    rng = np.random.default_rng(options.seed)
    per_scene = options.frames_per_scene
    n_empty = round(options.images * options.empty_fraction)
    n_scenes = math.ceil(options.images / per_scene)
    empty_scenes = math.ceil(n_empty / per_scene) if n_empty else 0
    val_scenes = set(
        rng.permutation(n_scenes)[: round(n_scenes * options.val_fraction)].tolist()
        if n_scenes > 1
        else []
    )
    if previews:
        previews.mkdir(parents=True, exist_ok=True)

    written = {"train": 0, "val": 0}
    boxes_total = 0
    empty_images = 0
    preview_count = 0
    scenes_info = []
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    partial = out_zip.with_suffix(".partial")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as archive:
        for scene_index in range(n_scenes):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Cancelled")
            empty = scene_index < empty_scenes
            cfg, info = random_scene(
                options, rng, empty=empty, seed=int(rng.integers(0, 2**31 - 1))
            )
            split = "val" if scene_index in val_scenes else "train"
            remaining = options.images - sum(written.values())
            take = min(per_scene, remaining)
            if take <= 0:
                break
            # Frames 0.25 s apart: bubbles have moved on, the scene stays the same.
            wanted = set(range(0, round(cfg.duration_s * cfg.fps), round(0.25 * cfg.fps))[:take])
            names = []
            for frame_index, _, image, bubbles in Scene(cfg).frames(wanted.__contains__):
                if image is None:
                    continue
                boxes = yolo_labels(bubbles, cfg.width, cfg.height, options.min_visible)
                name = f"syn_{scene_index:05d}_{frame_index:03d}"
                quality = int(rng.integers(80, 96))
                ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if not ok:
                    continue
                archive.writestr(f"images/{split}/{name}.jpg", jpeg.tobytes())
                archive.writestr(
                    f"labels/{split}/{name}.txt",
                    "".join(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in boxes),
                )
                written[split] += 1
                boxes_total += len(boxes)
                empty_images += not boxes
                names.append(name)
                if previews and preview_count < 6 and boxes and len(names) == 1:  # one per scene
                    cv2.imwrite(str(previews / f"{preview_count}.jpg"), draw_boxes(image, boxes))
                    preview_count += 1
                if progress:
                    progress(sum(written.values()) / options.images)
            scenes_info.append(
                {
                    "scene": scene_index,
                    "split": split,
                    "images": names,
                    **info,
                    "config": {**asdict(cfg), "liquid": cfg.liquid.model_dump()},
                }
            )

        stats = {
            "images": sum(written.values()),
            "train": written["train"],
            "val": written["val"],
            "boxes": boxes_total,
            "empty": empty_images,
            "scenes": len(scenes_info),
            "width": options.width,
            "height": options.height,
            "previews": preview_count,
        }
        archive.writestr(
            "dataset.yaml",
            "# Synthetic bubbles from fermentation_analyzer. Ultralytics resolves the\n"
            "# folders below relative to this file.\n"
            "train: images/train\n"
            f"val: images/{'val' if written['val'] else 'train'}\n"
            "names:\n  0: bubble\n",
        )
        archive.writestr("classes.txt", "bubble\n")
        archive.writestr(
            "README.txt",
            README.format(
                **stats,
                min_d=round(options.min_diameter_px),
                max_d=round(options.max_diameter_px),
                imgsz=max(960, options.width),
            ),
        )
        archive.writestr(
            "scenes.json", json.dumps({"options": options.model_dump(), "scenes": scenes_info})
        )
    partial.replace(out_zip)
    if progress:
        progress(1.0)
    return {**stats, "size_bytes": out_zip.stat().st_size}
