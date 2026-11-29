import numpy as np

from fermentation_analyzer.tracking import estimate_flow, track_detections


def rising_trains(steps=40, speed=18.0, columns=(50.0, 150.0, 250.0), seed=3):
    """Bubble trains: same size, ~60 px apart with jitter, rising fast (speed > diameter)."""
    rng = np.random.default_rng(seed)
    births = {
        x: np.cumsum(rng.normal(60 / speed, 0.25, 40)) - 30 + 0.7 * i for i, x in enumerate(columns)
    }  # birth steps
    det_step, det = [], []
    for step in range(steps):
        for x, born in births.items():
            for b in born:
                y = 600 - speed * (step - b)
                if b <= step and 0 <= y <= 600:
                    det_step.append(step)
                    det.append((x + rng.normal(0, 0.3), y, 8.0, 8.0, 0.9))
    return np.array(det_step), np.array(det)


def test_flow_estimate_finds_the_rise():
    det_step, det = rising_trains()
    fx, fy, support = estimate_flow(det_step, det)
    assert abs(fx) < 1.0
    assert abs(fy + 18.0) < 1.0
    assert support > 0.3


def test_trains_are_tracked_without_swaps():
    det_step, det = rising_trains()
    tracks, info = track_detections(det_step, det, min_length=4)
    assert info["flow_px_per_step"][1] < -17
    for track in tracks:
        assert np.ptp(track.x) < 2.0  # never jumps to another column
        dy = np.diff(track.y) / np.diff(track.steps)
        assert np.allclose(dy, -18.0, atol=1.0)  # never jumps to another bubble in the train


def test_gaps_are_bridged():
    det_step = np.array([0, 1, 2, 4, 5, 6])  # missed at step 3
    det = np.array([[100, 500 - 10 * s, 6, 6, 0.9] for s in det_step], dtype=float)
    tracks, _ = track_detections(det_step, det, max_gap=2, min_length=4, gate_px=10)
    assert len(tracks) == 1 and len(tracks[0]) == 6
    tracks, _ = track_detections(det_step, det, max_gap=0, min_length=3, gate_px=10)
    assert len(tracks) == 2


def test_short_noise_is_dropped_and_static_bubbles_kept():
    det_step = np.array([0, 1, 2, 3, 4, 5, 2])
    det = np.array([[50, 50, 6, 6, 0.9]] * 6 + [[300, 300, 5, 5, 0.5]], dtype=float)
    tracks, _ = track_detections(det_step, det, min_length=4)
    assert len(tracks) == 1 and len(tracks[0]) == 6
