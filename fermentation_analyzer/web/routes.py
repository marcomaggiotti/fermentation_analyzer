"""HTTP API. Long analyses run as jobs; everything else answers directly."""

from __future__ import annotations

import math
from typing import Annotated, Literal

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from fermentation_analyzer import __version__
from fermentation_analyzer.detection import DetectorSetupError
from fermentation_analyzer.export import detections_csv, tracks_csv, yolo_dataset_zip
from fermentation_analyzer.jobs import ConflictError, NotFoundError, Store, demo_params
from fermentation_analyzer.params import LIQUID_PRESETS, AnalysisParams
from fermentation_analyzer.pipeline import preview_detection
from fermentation_analyzer.render import annotate_frame, trajectory_map
from fermentation_analyzer.tracking import Track
from fermentation_analyzer.training_data import TrainingSetOptions
from fermentation_analyzer.video import VideoError, read_frame
from fermentation_analyzer.video_export import VideoExportOptions

VIDEO_TYPES = {".mp4": "video/mp4", ".webm": "video/webm", ".avi": "video/x-msvideo"}

router = APIRouter(prefix="/api")


def _store(request: Request) -> Store:
    return request.app.state.store


def _errors(exc: Exception) -> HTTPException:
    if isinstance(exc, NotFoundError):
        return HTTPException(404, str(exc))
    if isinstance(exc, ConflictError):
        return HTTPException(409, str(exc))
    if isinstance(exc, VideoError | DetectorSetupError | ValueError):
        return HTTPException(400, str(exc))
    raise exc


def _jpeg(image: np.ndarray, quality: int = 85) -> Response:
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise HTTPException(500, "Cannot encode the image")
    return Response(
        data.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=60"}
    )


class JobRequest(BaseModel):
    video_id: str
    params: AnalysisParams = Field(default_factory=AnalysisParams)


class PreviewRequest(BaseModel):
    frame: int = Field(0, ge=0)
    params: AnalysisParams = Field(default_factory=AnalysisParams)


@router.get("/health", tags=["ops"])
def health() -> dict:
    return {"status": "ok", "version": __version__}


@router.get("/config", tags=["setup"])
def config(request: Request) -> dict:
    settings = request.app.state.settings
    return {
        "version": __version__,
        "defaults": AnalysisParams().model_dump(),
        "liquid_presets": {k: v.model_dump() for k, v in LIQUID_PRESETS.items()},
        "engine": {"mounted": settings.mount_engine, "remote_url": settings.engine_url},
        "max_upload_mb": settings.max_upload_mb,
    }


# ------------------------------------------------------------------- videos
@router.post("/videos", tags=["videos"])
async def upload_video(request: Request, file: Annotated[UploadFile, File()]) -> dict:
    store = _store(request)
    max_bytes = request.app.state.settings.max_upload_mb << 20
    try:
        return await run_in_threadpool(store.add_video, file.filename or "", file.file, max_bytes)
    except Exception as exc:
        raise _errors(exc) from exc


@router.post("/videos/demo", tags=["videos"])
async def demo_video(
    request: Request, duration_s: Annotated[float, Query(gt=0.5, le=30)] = 6.0
) -> dict:
    store = _store(request)
    video = await run_in_threadpool(store.demo_video, duration_s)
    return {**video, "suggested_params": demo_params(video).model_dump()}


@router.get("/videos/{video_id}", tags=["videos"])
def get_video(request: Request, video_id: str) -> dict:
    try:
        return _store(request).video(video_id)
    except Exception as exc:
        raise _errors(exc) from exc


@router.get("/videos/{video_id}/frame", tags=["videos"])
async def video_frame(
    request: Request,
    video_id: str,
    index: Annotated[int, Query(ge=0)] = 0,
    max_width: Annotated[int, Query(ge=64, le=4096)] = 1600,
) -> Response:
    store = _store(request)
    try:
        video = store.video(video_id)
        frame = await run_in_threadpool(
            read_frame, store.video_path(video_id), min(index, video["frame_count"] - 1)
        )
    except Exception as exc:
        raise _errors(exc) from exc
    if frame.shape[1] > max_width:
        scale = max_width / frame.shape[1]
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return _jpeg(frame, 90)


@router.post("/videos/{video_id}/preview", tags=["videos"])
async def preview(request: Request, video_id: str, body: PreviewRequest) -> dict:
    """Detect bubbles on one frame with the given settings (to tune them)."""
    store = _store(request)
    try:
        path = store.video_path(video_id)
        out = await run_in_threadpool(preview_detection, path, body.params, body.frame)
    except Exception as exc:
        raise _errors(exc) from exc
    boxes = out["boxes"]
    diameters = [math.sqrt(w * h) for _, _, w, h, _ in boxes]
    outlines = [None if poly is None else np.round(poly, 1).tolist() for poly in out["outlines"]]
    return {
        "outlines": outlines,
        "count": len(boxes),
        "median_diameter_px": round(float(np.median(diameters)), 2) if diameters else None,
        "inference_ms": out["inference_ms"],
        "roi": out["roi"],
        "detections": [[round(v, 2) for v in box] for box in boxes],
    }


# --------------------------------------------------------------------- jobs
@router.post("/jobs", tags=["jobs"])
def create_job(request: Request, body: JobRequest) -> dict:
    try:
        return _store(request).submit(body.video_id, body.params)
    except Exception as exc:
        raise _errors(exc) from exc


@router.get("/jobs", tags=["jobs"])
def list_jobs(request: Request) -> list[dict]:
    return _store(request).list_jobs()


@router.get("/jobs/{job_id}", tags=["jobs"])
def job_status(request: Request, job_id: str) -> dict:
    try:
        return _store(request).status(job_id)
    except Exception as exc:
        raise _errors(exc) from exc


@router.post("/jobs/{job_id}/cancel", tags=["jobs"])
def cancel_job(request: Request, job_id: str) -> dict:
    try:
        return _store(request).cancel(job_id)
    except Exception as exc:
        raise _errors(exc) from exc


@router.get("/jobs/{job_id}/result", tags=["results"])
async def job_result(request: Request, job_id: str) -> JSONResponse:
    try:
        view = await run_in_threadpool(_store(request).view, job_id)
    except Exception as exc:
        raise _errors(exc) from exc
    return JSONResponse(view.result)


@router.post("/jobs/{job_id}/reanalyze", tags=["results"])
async def reanalyze(request: Request, job_id: str, params: AnalysisParams) -> JSONResponse:
    """Re-run tracking and metrics (calibration, liquid, tracking, counting line)."""
    try:
        result = await run_in_threadpool(_store(request).reanalyze, job_id, params)
    except Exception as exc:
        raise _errors(exc) from exc
    return JSONResponse(result)


@router.get("/jobs/{job_id}/frames", tags=["results"])
def job_frames(request: Request, job_id: str) -> dict:
    try:
        view = _store(request).view(job_id)
    except Exception as exc:
        raise _errors(exc) from exc
    times = view.run.step_time
    return {
        "steps": view.run.preview_steps,
        "times": [round(float(times[s]), 4) for s in view.run.preview_steps],
        "frame_index": [int(view.run.frame_index[s]) for s in view.run.preview_steps],
    }


@router.get("/jobs/{job_id}/frames/{step}.jpg", tags=["results"])
async def job_frame(
    request: Request,
    job_id: str,
    step: int,
    trail: Annotated[int, Query(ge=0, le=500)] = 15,
    labels: bool = True,
    untracked: bool = True,
    outline: Literal["contour", "ellipse", "none"] = "contour",
) -> Response:
    store = _store(request)
    try:
        view = await run_in_threadpool(store.view, job_id)
        path = store.job_dir(job_id) / "frames" / f"{step}.jpg"
    except Exception as exc:
        raise _errors(exc) from exc
    image = cv2.imread(str(path)) if path.exists() else None
    if image is None:
        raise HTTPException(404, "No preview for this frame")
    run = view.run
    det_ids = np.flatnonzero(run.det_step == step)
    out = annotate_frame(
        image,
        scale=run.preview_scale,
        step=step,
        time_s=float(run.step_time[step]),
        index=view.index,
        det=run.det[det_ids],
        det_ids=det_ids,
        outlines=run.outlines,
        outline=outline,
        roi=run.roi,
        line_y=view.result["summary"]["counting_line_y"],
        trail=trail,
        labels=labels,
        untracked=untracked,
    )
    return _jpeg(out)


# ------------------------------------------------------- annotated video export
@router.post("/jobs/{job_id}/video", tags=["results"])
def start_video_export(request: Request, job_id: str, options: VideoExportOptions) -> dict:
    """Render every analysed frame with the overlays into a video file (background task)."""
    try:
        return _store(request).start_export(job_id, options)
    except Exception as exc:
        raise _errors(exc) from exc


@router.get("/jobs/{job_id}/video", tags=["results"])
def video_export_status(request: Request, job_id: str) -> dict:
    try:
        return _store(request).export_status(job_id)
    except Exception as exc:
        raise _errors(exc) from exc


@router.post("/jobs/{job_id}/video/cancel", tags=["results"])
def cancel_video_export(request: Request, job_id: str) -> dict:
    try:
        return _store(request).cancel_export(job_id)
    except Exception as exc:
        raise _errors(exc) from exc


@router.get("/jobs/{job_id}/video/file", tags=["results"])
def video_export_file(request: Request, job_id: str, download: bool = False) -> FileResponse:
    try:
        path = _store(request).export_file(job_id)
    except Exception as exc:
        raise _errors(exc) from exc
    media = VIDEO_TYPES.get(path.suffix, "application/octet-stream")
    name = f"bubbles-{job_id[:8]}-annotated{path.suffix}"
    disposition = "attachment" if download else "inline"
    return FileResponse(path, media_type=media, filename=name, content_disposition_type=disposition)


# ----------------------------------------------------- synthetic training sets
@router.post("/training-sets", tags=["training"])
def create_training_set(request: Request, options: TrainingSetOptions) -> dict:
    """Generate synthetic bubble images with exact YOLO labels (background task)."""
    return _store(request).start_training_set(options)


@router.get("/training-sets", tags=["training"])
def list_training_sets(request: Request) -> list[dict]:
    return _store(request).list_training_sets()


@router.get("/training-sets/{set_id}", tags=["training"])
def training_set_status(request: Request, set_id: str) -> dict:
    try:
        return _store(request).training_status(set_id)
    except Exception as exc:
        raise _errors(exc) from exc


@router.post("/training-sets/{set_id}/cancel", tags=["training"])
def cancel_training_set(request: Request, set_id: str) -> dict:
    try:
        return _store(request).cancel_training_set(set_id)
    except Exception as exc:
        raise _errors(exc) from exc


@router.get("/training-sets/{set_id}/file", tags=["training"])
def training_set_file(request: Request, set_id: str) -> FileResponse:
    try:
        path = _store(request).training_file(set_id)
    except Exception as exc:
        raise _errors(exc) from exc
    return FileResponse(
        path, media_type="application/zip", filename=f"bubbles-synthetic-{set_id[:8]}.zip"
    )


@router.get("/training-sets/{set_id}/previews/{number}.jpg", tags=["training"])
def training_set_preview(request: Request, set_id: str, number: int) -> FileResponse:
    try:
        path = _store(request).training_file(set_id, f"previews/{int(number)}.jpg")
    except Exception as exc:
        raise _errors(exc) from exc
    return FileResponse(path, media_type="image/jpeg")


@router.get("/jobs/{job_id}/trajectories.jpg", tags=["results"])
async def trajectories(request: Request, job_id: str) -> Response:
    store = _store(request)
    try:
        view = await run_in_threadpool(store.view, job_id)
    except Exception as exc:
        raise _errors(exc) from exc
    run = view.run
    folder = store.job_dir(job_id) / "frames"
    image = cv2.imread(str(folder / f"{run.preview_steps[0]}.jpg")) if run.preview_steps else None
    if image is None:
        width = round(run.video.width * run.preview_scale)
        height = round(run.video.height * run.preview_scale)
        image = np.full((height, width, 3), 40, np.uint8)
    tracks = _tracks_from_index(view.index)
    out = trajectory_map(
        image,
        scale=run.preview_scale,
        tracks=tracks,
        track_metrics=view.result["tracks"],
        sites=view.result["sites"],
        roi=run.roi,
        velocity_unit=view.result["units"]["velocity"],
    )
    return _jpeg(out, 90)


def _tracks_from_index(index) -> list[Track]:
    order = np.lexsort((index.step, index.track_id))
    tracks: dict[int, Track] = {}
    for i in order:
        track_id = int(index.track_id[i])
        track = tracks.setdefault(track_id, Track(track_id))
        track.steps.append(int(index.step[i]))
        track.x.append(float(index.x[i]))
        track.y.append(float(index.y[i]))
        track.w.append(float(index.w[i]))
        track.h.append(float(index.h[i]))
    return list(tracks.values())


@router.get("/jobs/{job_id}/export/{name}", tags=["results"])
async def export(
    request: Request, job_id: str, name: str, every: Annotated[int, Query(ge=1)] = 1
) -> Response:
    store = _store(request)
    try:
        view = await run_in_threadpool(store.view, job_id)
    except Exception as exc:
        raise _errors(exc) from exc
    stem = f"bubbles-{job_id[:8]}"
    if name == "tracks.csv":
        body, media = tracks_csv(view.result), "text/csv"
    elif name == "detections.csv":
        run = view.run
        body = await run_in_threadpool(
            detections_csv, run.frame_index, run.capture_fps, run.det_step, run.det, view.index
        )
        media = "text/csv"
    elif name == "result.json":
        return JSONResponse(
            view.result,
            headers={"Content-Disposition": f'attachment; filename="{stem}-result.json"'},
        )
    elif name == "yolo_dataset.zip":
        body = await run_in_threadpool(
            yolo_dataset_zip, store.job_dir(job_id), view.run, view.index, every
        )
        media = "application/zip"
    else:
        raise HTTPException(404, "Unknown export")
    return Response(
        body,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="{stem}-{name}"'},
    )
