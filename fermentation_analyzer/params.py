"""Analysis parameters, shared by the pipeline, the CLI and the web API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Roi(BaseModel):
    """Region of interest in pixels of the original video frame."""

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class Calibration(BaseModel):
    px_per_mm: float | None = Field(
        None, gt=0, description="Image scale. Enables mm, mm/s, mL/min and physics."
    )
    capture_fps: float | None = Field(
        None,
        gt=0,
        description="Real capture frame rate. Set it for slow-motion videos, whose files "
        "usually play back at 30 fps.",
    )


class DetectorParams(BaseModel):
    kind: Literal["opencv", "engine", "remote"] = Field(
        "opencv",
        description="opencv: built-in classical bubble detector (an engine backend). "
        "engine: any detect_image_engine backend in-process (e.g. YOLO weights fine-tuned "
        "on bubbles). remote: a running detect_image_engine service over HTTP.",
    )
    # --- opencv ---------------------------------------------------------------
    min_diameter_px: float = Field(3.0, gt=0)
    max_diameter_px: float = Field(80.0, gt=0)
    sensitivity: float = Field(4.0, gt=0, description="Threshold in robust noise sigmas.")
    min_contrast: float = Field(6.0, ge=0, description="Minimum contrast, in gray levels.")
    polarity: Literal["both", "dark", "bright"] = "both"
    background: Literal["median", "local"] = Field(
        "median",
        description="median: subtract the temporal median frame (static camera, moving "
        "bubbles). local: single-frame local contrast (also finds bubbles stuck to the glass).",
    )
    min_circularity: float = Field(0.3, ge=0, le=1)
    split_touching: bool = True
    # --- engine / remote --------------------------------------------------------
    engine_backend: str = "ultralytics"
    engine_weights: str | None = None
    engine_arch: str | None = None
    device: str | None = None
    engine_url: str | None = None
    image_size: int = Field(640, gt=0)
    classes: list[str] = Field(
        default_factory=list,
        description="Model classes counted as bubbles. Empty: 'bubble' if the model has "
        "it, otherwise every class.",
    )
    confidence: float = Field(0.25, ge=0, le=1)
    max_detections: int = Field(2000, gt=0)


class SamplingParams(BaseModel):
    start_s: float = Field(0.0, ge=0, description="Playback seconds.")
    end_s: float | None = Field(None, gt=0, description="Playback seconds.")
    stride: int = Field(1, ge=1, description="Analyse every n-th frame.")
    max_frames: int = Field(3000, ge=2)
    process_width: int | None = Field(
        960, ge=64, description="Downscale the ROI to this width before detection."
    )
    preview_frames: int = Field(600, ge=0, description="Annotated frames kept for the viewer.")


class TrackingParams(BaseModel):
    max_jump_px: float | None = Field(
        None, gt=0, description="Max distance between predicted and observed position. Auto."
    )
    max_gap: int = Field(2, ge=0, description="Frames a bubble may be missed.")
    min_track_length: int = Field(4, ge=2, description="Frames needed to count a bubble.")
    size_tolerance: float = Field(2.5, gt=1, description="Max size ratio between frames.")


class LiquidParams(BaseModel):
    density_kg_m3: float = Field(1040.0, gt=0)
    viscosity_mpa_s: float = Field(1.6, gt=0)
    surface_tension_mn_m: float = Field(45.0, gt=0)
    temperature_c: float = Field(20.0, gt=-50, lt=150)
    pressure_kpa: float = Field(101.325, gt=0)


class AnalysisParams(BaseModel):
    roi: Roi | None = None
    counting_line_y: float | None = Field(
        None, ge=0, description="Horizontal counting line, original pixels. Default: ROI middle."
    )
    calibration: Calibration = Field(default_factory=Calibration)
    detector: DetectorParams = Field(default_factory=DetectorParams)
    sampling: SamplingParams = Field(default_factory=SamplingParams)
    tracking: TrackingParams = Field(default_factory=TrackingParams)
    liquid: LiquidParams = Field(default_factory=LiquidParams)


LIQUID_PRESETS: dict[str, LiquidParams] = {
    "water": LiquidParams(density_kg_m3=998, viscosity_mpa_s=1.0, surface_tension_mn_m=72),
    "beer_wort": LiquidParams(density_kg_m3=1040, viscosity_mpa_s=1.6, surface_tension_mn_m=45),
    "wine_must": LiquidParams(density_kg_m3=1090, viscosity_mpa_s=2.0, surface_tension_mn_m=50),
    "cider": LiquidParams(density_kg_m3=1030, viscosity_mpa_s=1.3, surface_tension_mn_m=48),
    "kombucha": LiquidParams(density_kg_m3=1010, viscosity_mpa_s=1.1, surface_tension_mn_m=55),
    "sparkling_wine": LiquidParams(
        density_kg_m3=995, viscosity_mpa_s=1.5, surface_tension_mn_m=47, temperature_c=12
    ),
}
