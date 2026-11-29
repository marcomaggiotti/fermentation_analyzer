"""Videos and analysis jobs on disk, run in background threads.

data/videos/<id>/video.<ext>, meta.json
data/jobs/<id>/params.json, status.json, detections.{npz,json}, frames/*.jpg,
               result.json, tracks.npz, background.png, export/ (annotated video)
data/training/<id>/bubbles-synthetic.zip, previews/*.jpg, status.json
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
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
from fermentation_analyzer.training_data import TrainingSetOptions, build_training_set
from fermentation_analyzer.video import VideoError, probe
from fermentation_analyzer.video_export import (
    ExportCancelled,
    VideoExportOptions,
    export_annotated_video,
)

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
        self.training = self.root / "training"
        for folder in (self.videos, self.jobs, self.training):
            folder.mkdir(parents=True, exist_ok=True)
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="analysis")
        # Video exports and training sets: separate queue, so they do not wait for analyses.
        self._task_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="task")
        self._lock = threading.Lock()
        self._cancel: dict[str, threading.Event] = {}
        self._status: dict[str, dict] = {}
        self._tasks: dict[Path, dict] = {}  # status file -> status
        self._task_cancel: dict[Path, threading.Event] = {}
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
        self._drop_export(job_id)  # drawn with the previous tracks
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

    # --------------------------------------------------------- annotated video
    def start_export(self, job_id: str, options: VideoExportOptions) -> dict:
        view = self.view(job_id)
        video_path = self.video_path(self.status(job_id)["video_id"])
        folder = self.job_dir(job_id) / "export"
        line_y = view.result["summary"]["counting_line_y"]

        def work(progress, cancel) -> dict:
            for old in folder.glob("annotated.*"):
                old.unlink()
            return export_annotated_video(
                view.run,
                view.index,
                line_y,
                video_path,
                folder / "annotated",
                options,
                progress=progress,
                cancel=cancel,
            )

        return self._start_task(folder, work, options=options.model_dump())

    def export_status(self, job_id: str) -> dict:
        self.status(job_id)  # 404 for unknown jobs
        return self._task_status(self.job_dir(job_id) / "export")

    def export_file(self, job_id: str) -> Path:
        status = self.export_status(job_id)
        if status["state"] != "done":
            raise NotFoundError("No exported video")
        return self.job_dir(job_id) / "export" / status["file"]

    def cancel_export(self, job_id: str) -> dict:
        return self._cancel_task(self.job_dir(job_id) / "export")

    def _drop_export(self, job_id: str) -> None:
        folder = self.job_dir(job_id) / "export"
        self._cancel_task(folder)
        with self._lock:
            self._tasks.pop(folder, None)
        shutil.rmtree(folder, ignore_errors=True)

    # --------------------------------------------------- synthetic training sets
    def start_training_set(self, options: TrainingSetOptions) -> dict:
        set_id = uuid.uuid4().hex
        folder = self.training / set_id

        def work(progress, cancel) -> dict:
            return build_training_set(
                folder / "bubbles-synthetic.zip",
                options,
                previews=folder / "previews",
                progress=progress,
                cancel=cancel,
            )

        return self._start_task(folder, work, id=set_id, options=options.model_dump())

    def training_status(self, set_id: str) -> dict:
        folder = self.training / _check_id(set_id)
        status = self._task_status(folder)
        if status["state"] == "none":
            raise NotFoundError("Unknown training set")
        return status

    def training_file(self, set_id: str, name: str = "bubbles-synthetic.zip") -> Path:
        if self.training_status(set_id)["state"] != "done":
            raise NotFoundError("The training set is not ready")
        path = self.training / set_id / name
        if not path.is_file():
            raise NotFoundError("Unknown file")
        return path

    def cancel_training_set(self, set_id: str) -> dict:
        return self._cancel_task(self.training / _check_id(set_id))

    def list_training_sets(self) -> list[dict]:
        items = [
            self._task_status(folder)
            for folder in self.training.iterdir()
            if ID.match(folder.name) and (folder / "status.json").exists()
        ]
        return sorted(items, key=lambda s: s["created_at"], reverse=True)

    # ------------------------------------------------------- background tasks
    def _start_task(
        self,
        folder: Path,
        work: Callable[[Callable[[float], None], threading.Event], dict],
        **extra,
    ) -> dict:
        """Run ``work(progress, cancel)`` on the task queue; its dict lands in the status."""
        folder.mkdir(parents=True, exist_ok=True)
        with self._lock:
            current = self._tasks.get(folder)
            if current and current["state"] in ("queued", "running"):
                raise ConflictError("Already running")
            status = {
                "state": "queued",
                "progress": 0.0,
                "error": None,
                "created_at": time.time(),
                "finished_at": None,
                **extra,
            }
            self._tasks[folder] = status
            cancel = self._task_cancel[folder] = threading.Event()
        self._save_task(folder)

        def progress(fraction: float) -> None:
            with self._lock:
                status.update(state="running", progress=round(fraction, 4))

        def run() -> None:
            progress(0.0)
            try:
                info = work(progress, cancel)
                outcome = {"state": "done", "progress": 1.0, **info}
            except (ExportCancelled, InterruptedError):
                outcome = {"state": "cancelled"}
            except Exception as exc:  # reported to the user
                outcome = {"state": "failed", "error": str(exc)}
            with self._lock:
                status.update(outcome, finished_at=time.time())
            self._save_task(folder)

        self._task_executor.submit(run)
        return dict(status)

    def _task_status(self, folder: Path) -> dict:
        with self._lock:
            if folder in self._tasks:
                return dict(self._tasks[folder])
        path = folder / "status.json"
        if path.exists():
            return json.loads(path.read_text())
        return {"state": "none", "progress": 0.0, "error": None}

    def _cancel_task(self, folder: Path) -> dict:
        with self._lock:
            event = self._task_cancel.get(folder)
        if event is not None:
            event.set()
        return self._task_status(folder)

    def _save_task(self, folder: Path) -> None:
        with self._lock:
            if folder not in self._tasks:  # dropped meanwhile (e.g. re-analysis)
                return
            data = json.dumps(self._tasks[folder])
        if folder.exists():
            (folder / "status.json").write_text(data)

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
        """Jobs and tasks interrupted by a restart are marked failed."""
        paths = [folder / "status.json" for folder in self.jobs.iterdir()]
        paths += [folder / "export" / "status.json" for folder in self.jobs.iterdir()]
        paths += [folder / "status.json" for folder in self.training.iterdir()]
        for path in paths:
            if path.exists():
                status = json.loads(path.read_text())
                if status["state"] in ("queued", "running"):
                    status.update(
                        state="failed", stage="Failed", error="Interrupted by a server restart"
                    )
                    path.write_text(json.dumps(status))

    def shutdown(self) -> None:
        for event in [*self._cancel.values(), *self._task_cancel.values()]:
            event.set()
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._task_executor.shutdown(wait=True, cancel_futures=True)


def demo_params(video: dict) -> AnalysisParams:
    """Suggested parameters for the demo video (its scale is known)."""
    demo = video.get("demo") or {}
    return AnalysisParams(calibration=Calibration(px_per_mm=demo.get("px_per_mm")))
