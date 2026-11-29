"""Videos and analysis jobs on disk, run in background threads.

data/videos/<id>/video.<ext>, meta.json
data/jobs/<id>/params.json, status.json, detections.{npz,json}, frames/*.jpg,
               result.json, tracks.npz, background.png
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from fermentation_analyzer.params import AnalysisParams, Calibration
from fermentation_analyzer.pipeline import (
    AnalysisCancelled,
    DetectionRun,
    analyze_run,
    run_detection,
)
from fermentation_analyzer.render import TrackIndex
from fermentation_analyzer.synthetic import SyntheticConfig, generate
from fermentation_analyzer.video import VideoError, probe

ID = re.compile(r"^[0-9a-f]{32}$")
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mpg", ".mpeg", ".wmv"}


class NotFoundError(LookupError):
    pass


class ConflictError(RuntimeError):
    pass


def _check_id(value: str) -> str:
    if not ID.match(value):
        raise NotFoundError("Unknown id")
    return value


@dataclass
class JobView:
    """Loaded job data used by the viewer and exports."""

    run: DetectionRun
    index: TrackIndex
    result: dict


class Store:
    def __init__(self, root: str | Path, workers: int = 1) -> None:
        self.root = Path(root)
        self.videos = self.root / "videos"
        self.jobs = self.root / "jobs"
        self.videos.mkdir(parents=True, exist_ok=True)
        self.jobs.mkdir(parents=True, exist_ok=True)
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="analysis")
        self._lock = threading.Lock()
        self._cancel: dict[str, threading.Event] = {}
        self._status: dict[str, dict] = {}
        self._views: OrderedDict[str, JobView] = OrderedDict()
        self._recover()

    # ------------------------------------------------------------------ videos
    def add_video(self, filename: str, stream: BinaryIO, max_bytes: int) -> dict:
        suffix = Path(filename or "video.mp4").suffix.lower()
        if suffix not in VIDEO_SUFFIXES:
            raise VideoError(f"Unsupported file type {suffix or '(none)'}")
        video_id = uuid.uuid4().hex
        folder = self.videos / video_id
        folder.mkdir()
        path = folder / f"video{suffix}"
        written = 0
        try:
            with path.open("wb") as out:
                while chunk := stream.read(1 << 20):
                    written += len(chunk)
                    if written > max_bytes:
                        raise VideoError(f"The video exceeds {max_bytes // (1 << 20)} MB")
                    out.write(chunk)
            return self._register_video(video_id, path, Path(filename).name or path.name)
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    def demo_video(self, duration_s: float = 6.0, seed: int = 7) -> dict:
        video_id = uuid.uuid4().hex
        folder = self.videos / video_id
        folder.mkdir()
        path = folder / "video.mp4"
        config = SyntheticConfig(duration_s=duration_s, seed=seed)
        truth = generate(path, config)
        return self._register_video(
            video_id,
            path,
            "demo-fermentation.mp4",
            demo={
                "px_per_mm": config.px_per_mm,
                "truth": truth["summary"],
                "sites": truth["sites"],
            },
        )

    def _register_video(self, video_id: str, path: Path, name: str, demo: dict | None = None):
        info = probe(path)
        meta = {
            "id": video_id,
            "name": name,
            "file": path.name,
            "created_at": time.time(),
            **info.to_dict(),
            "demo": demo,
        }
        meta.pop("path")
        (path.parent / "meta.json").write_text(json.dumps(meta))
        return meta

    def video(self, video_id: str) -> dict:
        folder = self.videos / _check_id(video_id)
        if not (folder / "meta.json").exists():
            raise NotFoundError("Unknown video")
        return json.loads((folder / "meta.json").read_text())

    def video_path(self, video_id: str) -> Path:
        return self.videos / video_id / self.video(video_id)["file"]

    # -------------------------------------------------------------------- jobs
    def submit(self, video_id: str, params: AnalysisParams) -> dict:
        video = self.video(video_id)
        job_id = uuid.uuid4().hex
        folder = self.jobs / job_id
        folder.mkdir()
        (folder / "params.json").write_text(params.model_dump_json())
        status = {
            "id": job_id,
            "video_id": video_id,
            "video_name": video["name"],
            "state": "queued",
            "stage": "Queued",
            "progress": 0.0,
            "error": None,
            "created_at": time.time(),
            "finished_at": None,
        }
        with self._lock:
            self._status[job_id] = status
            self._cancel[job_id] = threading.Event()
        self._write_status(job_id)
        self._executor.submit(self._run, job_id, self.video_path(video_id), params)
        return dict(status)

    def _run(self, job_id: str, video_path: Path, params: AnalysisParams) -> None:
        folder = self.jobs / job_id
        cancel = self._cancel[job_id]

        def progress(stage: str, fraction: float) -> None:
            self._update(job_id, state="running", stage=stage, progress=round(fraction, 4))

        try:
            self._update(job_id, state="running", stage="Starting", progress=0.0)
            run = run_detection(
                video_path, params, out_dir=folder, progress=progress, cancel=cancel
            )
            self._update(job_id, stage="Tracking and measuring", progress=1.0)
            self._analyze(job_id, run, params)
            self._update(job_id, state="done", stage="Done", finished_at=time.time())
        except AnalysisCancelled:
            self._update(job_id, state="cancelled", stage="Cancelled", finished_at=time.time())
        except Exception as exc:  # reported to the user, the worker keeps running
            self._update(
                job_id, state="failed", stage="Failed", error=str(exc), finished_at=time.time()
            )

    def _analyze(self, job_id: str, run: DetectionRun, params: AnalysisParams) -> dict:
        folder = self.jobs / job_id
        run.capture_fps = params.calibration.capture_fps or run.video.fps
        result, tracks = analyze_run(run, params)
        index = TrackIndex.from_tracks(tracks)
        result["job_id"] = job_id
        result["params"] = params.model_dump()
        np.savez_compressed(folder / "tracks.npz", **index.arrays())
        (folder / "result.json").write_text(json.dumps(result))
        (folder / "params.json").write_text(params.model_dump_json())
        with self._lock:
            self._views[job_id] = JobView(run, index, result)
            self._views.move_to_end(job_id)
            while len(self._views) > 4:
                self._views.popitem(last=False)
        return result

    def reanalyze(self, job_id: str, params: AnalysisParams) -> dict:
        """New calibration / liquid / tracking settings on the stored detections."""
        status = self.status(job_id)
        if status["state"] != "done":
            raise ConflictError("The analysis is not finished")
        view = self.view(job_id)
        old = AnalysisParams.model_validate(view.result["params"])
        # Detection settings are frozen in the stored run: keep them.
        params = params.model_copy(
            update={"detector": old.detector, "sampling": old.sampling, "roi": old.roi}
        )
        return self._analyze(job_id, view.run, params)

    def cancel(self, job_id: str) -> dict:
        status = self.status(job_id)
        if status["state"] in ("queued", "running"):
            self._cancel[job_id].set()
        return status

    def status(self, job_id: str) -> dict:
        _check_id(job_id)
        with self._lock:
            if job_id in self._status:
                return dict(self._status[job_id])
        path = self.jobs / job_id / "status.json"
        if not path.exists():
            raise NotFoundError("Unknown job")
        return json.loads(path.read_text())

    def list_jobs(self) -> list[dict]:
        items = []
        for folder in self.jobs.iterdir():
            if ID.match(folder.name) and (folder / "status.json").exists():
                items.append(self.status(folder.name))
        return sorted(items, key=lambda s: s["created_at"], reverse=True)

    def view(self, job_id: str) -> JobView:
        with self._lock:
            if job_id in self._views:
                self._views.move_to_end(job_id)
                return self._views[job_id]
        if self.status(job_id)["state"] != "done":
            raise ConflictError("The analysis is not finished")
        folder = self.jobs / job_id
        run = DetectionRun.load(folder)
        result = json.loads((folder / "result.json").read_text())
        run.capture_fps = result["params"]["calibration"]["capture_fps"] or run.video.fps
        view = JobView(run, TrackIndex.from_arrays(np.load(folder / "tracks.npz")), result)
        with self._lock:
            self._views[job_id] = view
            while len(self._views) > 4:
                self._views.popitem(last=False)
        return view

    def job_dir(self, job_id: str) -> Path:
        return self.jobs / _check_id(job_id)

    # ----------------------------------------------------------------- helpers
    def _update(self, job_id: str, **changes) -> None:
        with self._lock:
            self._status[job_id].update(changes)
        if "state" in changes or "error" in changes:
            self._write_status(job_id)

    def _write_status(self, job_id: str) -> None:
        with self._lock:
            data = json.dumps(self._status[job_id])
        (self.jobs / job_id / "status.json").write_text(data)

    def _recover(self) -> None:
        """Jobs interrupted by a restart are marked failed."""
        for folder in self.jobs.iterdir():
            path = folder / "status.json"
            if path.exists():
                status = json.loads(path.read_text())
                if status["state"] in ("queued", "running"):
                    status.update(
                        state="failed", stage="Failed", error="Interrupted by a server restart"
                    )
                    path.write_text(json.dumps(status))

    def shutdown(self) -> None:
        for event in self._cancel.values():
            event.set()
        self._executor.shutdown(wait=True, cancel_futures=True)


def demo_params(video: dict) -> AnalysisParams:
    """Suggested parameters for the demo video (its scale is known)."""
    demo = video.get("demo") or {}
    return AnalysisParams(calibration=Calibration(px_per_mm=demo.get("px_per_mm")))
