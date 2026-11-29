import io
import time
import zipfile

import pytest
from fastapi.testclient import TestClient

from fermentation_analyzer.config import Settings
from fermentation_analyzer.web.app import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    settings = Settings(_env_file=None, data_dir=str(tmp_path_factory.mktemp("data")))
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture(scope="module")
def video_id(client, demo_video):
    path, _ = demo_video
    with open(path, "rb") as fh:
        response = client.post("/api/videos", files={"file": ("demo.mp4", fh, "video/mp4")})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["width"] == 640 and body["fps"] == pytest.approx(60)
    return body["id"]


@pytest.fixture(scope="module")
def job_id(client, video_id):
    params = {"calibration": {"px_per_mm": 15}, "sampling": {"max_frames": 120}}
    job = client.post("/api/jobs", json={"video_id": video_id, "params": params}).json()
    for _ in range(300):
        status = client.get(f"/api/jobs/{job['id']}").json()
        if status["state"] not in ("queued", "running"):
            break
        time.sleep(0.1)
    assert status["state"] == "done", status
    return job["id"]


def test_health_config_and_ui(client):
    assert client.get("/api/health").json()["status"] == "ok"
    config = client.get("/api/config").json()
    assert config["defaults"]["detector"]["kind"] == "opencv"
    assert "beer_wort" in config["liquid_presets"]
    page = client.get("/")
    assert page.status_code == 200 and "Fermentation Bubble Analyzer" in page.text
    assert client.get("/vendor/chart.umd.min.js").status_code == 200


def test_engine_is_mounted_with_the_bubble_detector(client, video_id):
    model = client.get("/engine/v1/model").json()
    assert model["backend"] == "opencv-bubbles"
    frame = client.get(f"/api/videos/{video_id}/frame", params={"index": 30}).content
    body = client.post("/engine/v1/detect", files={"image": ("f.jpg", frame)}).json()
    assert body["counts"].get("bubble", 0) >= 3


def test_frame_and_preview(client, video_id):
    frame = client.get(f"/api/videos/{video_id}/frame", params={"index": 10})
    assert frame.headers["content-type"] == "image/jpeg"
    preview = client.post(f"/api/videos/{video_id}/preview", json={"frame": 60}).json()
    assert preview["count"] >= 3 and preview["median_diameter_px"] > 3


def test_rejects_bad_input(client):
    bad = client.post("/api/videos", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert bad.status_code == 400
    assert client.get("/api/videos/../../etc").status_code == 404
    assert client.get("/api/jobs/0123456789abcdef0123456789abcdef").status_code == 404
    missing = client.post("/api/jobs", json={"video_id": "0" * 32})
    assert missing.status_code == 404


def test_job_results_viewer_and_exports(client, job_id):
    result = client.get(f"/api/jobs/{job_id}/result").json()
    assert result["summary"]["unique_bubbles"] > 10
    assert result["units"]["length"] == "mm"
    frames = client.get(f"/api/jobs/{job_id}/frames").json()
    assert frames["steps"][0] == 0 and len(frames["steps"]) == 120
    image = client.get(f"/api/jobs/{job_id}/frames/{frames['steps'][5]}.jpg")
    assert image.status_code == 200 and image.content[:2] == b"\xff\xd8"
    assert client.get(f"/api/jobs/{job_id}/trajectories.jpg").status_code == 200

    tracks = client.get(f"/api/jobs/{job_id}/export/tracks.csv").text
    assert tracks.splitlines()[1].startswith("id,n,t_start")
    assert len(tracks.splitlines()) == result["summary"]["unique_bubbles"] + 2
    detections = client.get(f"/api/jobs/{job_id}/export/detections.csv").text.splitlines()
    assert detections[0].startswith("step,frame,time_s,track_id")
    archive = zipfile.ZipFile(
        io.BytesIO(client.get(f"/api/jobs/{job_id}/export/yolo_dataset.zip?every=20").content)
    )
    names = archive.namelist()
    assert "classes.txt" in names and any(n.startswith("labels/") for n in names)
    label = next(n for n in names if n.startswith("labels/"))
    first = archive.read(label).decode().splitlines()[0].split()
    assert first[0] == "0" and all(0 <= float(v) <= 1 for v in first[1:])
    assert client.get(f"/api/jobs/{job_id}/export/nope").status_code == 404


def test_reanalyze_keeps_detections(client, job_id):
    before = client.get(f"/api/jobs/{job_id}/result").json()
    params = before["params"]
    params["calibration"]["px_per_mm"] = 30
    after = client.post(f"/api/jobs/{job_id}/reanalyze", json=params).json()
    assert after["summary"]["unique_bubbles"] == before["summary"]["unique_bubbles"]
    ratio = after["summary"]["rise_velocity"]["mean"] / before["summary"]["rise_velocity"]["mean"]
    assert ratio == pytest.approx(0.5, rel=1e-3)
    listed = client.get("/api/jobs").json()
    assert any(job["id"] == job_id for job in listed)


def wait(client, url, timeout=60.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = client.get(url).json()
        if status["state"] not in ("queued", "running"):
            return status
        time.sleep(0.1)
    raise AssertionError(f"{url} did not finish")


def test_outlines_in_preview_and_frames(client, video_id, job_id):
    preview = client.post(f"/api/videos/{video_id}/preview", json={"frame": 60}).json()
    assert len(preview["outlines"]) == preview["count"]
    assert all(len(poly) >= 3 for poly in preview["outlines"] if poly)
    steps = client.get(f"/api/jobs/{job_id}/frames").json()["steps"]
    images = {
        outline: client.get(f"/api/jobs/{job_id}/frames/{steps[40]}.jpg?outline={outline}").content
        for outline in ("contour", "ellipse", "none")
    }
    assert len(set(images.values())) == 3
    assert client.get(f"/api/jobs/{job_id}/frames/{steps[40]}.jpg?outline=x").status_code == 422


def test_annotated_video_export(client, job_id):
    assert client.get(f"/api/jobs/{job_id}/video").json()["state"] == "none"
    assert client.get(f"/api/jobs/{job_id}/video/file").status_code == 404
    started = client.post(f"/api/jobs/{job_id}/video", json={"max_width": 320, "trail": 10})
    assert started.status_code == 200, started.text
    status = wait(client, f"/api/jobs/{job_id}/video")
    assert status["state"] == "done", status
    assert status["frames"] == 120 and status["width"] == 320
    video = client.get(f"/api/jobs/{job_id}/video/file")
    assert video.headers["content-type"] in ("video/mp4", "video/webm")
    assert len(video.content) == status["size_bytes"]
    download = client.get(f"/api/jobs/{job_id}/video/file?download=true")
    assert download.headers["content-disposition"].startswith("attachment")

    # Recomputing changes the tracks: the old drawing is dropped.
    params = client.get(f"/api/jobs/{job_id}/result").json()["params"]
    client.post(f"/api/jobs/{job_id}/reanalyze", json=params)
    assert client.get(f"/api/jobs/{job_id}/video").json()["state"] == "none"


def test_synthetic_training_set(client):
    options = {"images": 12, "width": 320, "height": 240, "max_diameter_px": 20, "seed": 2}
    started = client.post("/api/training-sets", json=options).json()
    status = wait(client, f"/api/training-sets/{started['id']}")
    assert status["state"] == "done", status
    assert status["images"] == 12 and status["boxes"] > 0
    archive = zipfile.ZipFile(
        io.BytesIO(client.get(f"/api/training-sets/{status['id']}/file").content)
    )
    assert "dataset.yaml" in archive.namelist()
    preview = client.get(f"/api/training-sets/{status['id']}/previews/0.jpg")
    assert preview.status_code == 200 and preview.content[:2] == b"\xff\xd8"
    assert client.get(f"/api/training-sets/{status['id']}/previews/99.jpg").status_code == 404
    assert any(s["id"] == status["id"] for s in client.get("/api/training-sets").json())
    bad = client.post("/api/training-sets", json={"min_diameter_px": 30, "max_diameter_px": 10})
    assert bad.status_code == 422
    assert client.get("/api/training-sets/" + "0" * 32).status_code == 404
