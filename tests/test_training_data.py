import json
import zipfile

import pytest
from pydantic import ValidationError

from fermentation_analyzer.training_data import (
    TrainingSetOptions,
    build_training_set,
    yolo_labels,
)


def test_labels_are_clipped_and_partly_hidden_bubbles_filtered():
    bubbles = [
        [0, 50, 50, 10, 10],  # inside
        [1, 2, 50, 10, 10],  # 70% visible at the left edge
        [2, -3, 50, 10, 10],  # 20% visible
        [3, 50, 99, 10, 10],  # 60% visible at the bottom
    ]
    boxes = yolo_labels(bubbles, 100, 100, min_visible=0.4)
    assert len(boxes) == 3
    xc, yc, w, h = boxes[1]
    assert w == pytest.approx(0.07) and xc == pytest.approx(0.035)
    assert all(0 <= v <= 1 for box in boxes for v in box)


def test_options_are_validated():
    with pytest.raises(ValidationError):
        TrainingSetOptions(min_diameter_px=20, max_diameter_px=10)
    with pytest.raises(ValidationError):
        TrainingSetOptions(width=200, height=150, max_diameter_px=80)


def test_builds_a_yolo_dataset(tmp_path):
    options = TrainingSetOptions(
        images=30,
        width=320,
        height=240,
        max_diameter_px=24,
        frames_per_scene=3,
        empty_fraction=0.1,
        seed=4,
    )
    progress = []
    stats = build_training_set(
        tmp_path / "set.zip", options, previews=tmp_path / "previews", progress=progress.append
    )
    assert stats["images"] == 30 and stats["train"] + stats["val"] == 30
    assert stats["val"] > 0 and stats["boxes"] > 30 and stats["empty"] >= 3
    assert progress[-1] == 1.0 and stats["previews"] >= 1
    assert (tmp_path / "previews" / "0.jpg").exists()

    archive = zipfile.ZipFile(tmp_path / "set.zip")
    names = archive.namelist()
    yaml = archive.read("dataset.yaml").decode()
    assert "train: images/train" in yaml and "val: images/val" in yaml and "0: bubble" in yaml
    images = sorted(n for n in names if n.startswith("images/"))
    labels = sorted(n for n in names if n.startswith("labels/"))
    assert len(images) == len(labels) == 30
    assert [n.replace("images/", "labels/").replace(".jpg", ".txt") for n in images] == labels
    for name in labels:
        for line in archive.read(name).decode().splitlines():
            cls, *box = line.split()
            assert cls == "0" and all(0 <= float(v) <= 1 for v in box)
    # A scene never feeds both splits.
    scenes = json.loads(archive.read("scenes.json"))["scenes"]
    for scene in scenes:
        for image in scene["images"]:
            assert f"images/{scene['split']}/{image}.jpg" in names
    assert {s["split"] for s in scenes} == {"train", "val"}
