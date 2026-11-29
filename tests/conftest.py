from __future__ import annotations

import os

import pytest

# The engine's app.main builds a default app on import; keep its lab off (see web/app.py).
os.environ.setdefault("DETECT_LAB_ENABLED", "false")

from fermentation_analyzer.synthetic import SyntheticConfig, generate  # noqa: E402

DEMO = SyntheticConfig(duration_s=3.0, seed=11)


@pytest.fixture(scope="session")
def demo_video(tmp_path_factory):
    """A 3 s synthetic fermentation video and its ground truth."""
    path = tmp_path_factory.mktemp("video") / "demo.mp4"
    truth = generate(path, DEMO)
    return path, truth
