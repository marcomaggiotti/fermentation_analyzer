import pytest

from fermentation_analyzer.params import AnalysisParams, Calibration, Roi
from fermentation_analyzer.pipeline import analyze_run, run_detection
from fermentation_analyzer.synthetic import summarize_truth

PX_PER_MM = 15.0


@pytest.fixture(scope="module")
def run(demo_video, tmp_path_factory):
    path, _ = demo_video
    out = tmp_path_factory.mktemp("job")
    params = AnalysisParams(calibration=Calibration(px_per_mm=PX_PER_MM))
    return run_detection(path, params, out_dir=out), out


def test_counts_sizes_and_velocities_match_the_truth(demo_video, run):
    _, truth = demo_video
    detection_run, _ = run
    result, tracks = analyze_run(
        detection_run, AnalysisParams(calibration=Calibration(px_per_mm=PX_PER_MM))
    )
    s, t = result["summary"], truth["summary"]
    assert s["unique_bubbles"] == pytest.approx(t["bubbles"], rel=0.1)
    assert s["line_crossings"] == pytest.approx(t["crossings"], rel=0.1)
    assert s["count_per_frame"]["mean"] == pytest.approx(t["mean_count_per_frame"], rel=0.1)
    assert s["rise_velocity"]["mean"] == pytest.approx(t["mean_rise_velocity_mm_s"], rel=0.08)
    assert s["diameter"]["median"] == pytest.approx(t["median_diameter_mm"], rel=0.12)
    assert s["attached_bubbles"] == 0
    assert result["units"]["length"] == "mm"
    assert s["gas_flux_ml_min"] > 0 and s["co2_mg_min"] > s["gas_flux_ml_min"]


def test_nucleation_sites_and_their_rates(demo_video, run):
    _, truth = demo_video
    result, _ = analyze_run(run[0], AnalysisParams(calibration=Calibration(px_per_mm=PX_PER_MM)))
    found = result["sites"]
    assert len(found) == len(truth["sites"])
    for site in truth["sites"]:
        best = min(found, key=lambda f: abs(f["x"] - site["x"]) + abs(f["y"] - site["y"]))
        assert abs(best["x"] - site["x"]) < 6
        assert best["frequency_hz"] == pytest.approx(site["frequency_hz"], rel=0.15)


def test_physics_is_consistent_with_the_simulated_liquid(run):
    result, _ = analyze_run(run[0], AnalysisParams(calibration=Calibration(px_per_mm=PX_PER_MM)))
    physics = result["physics"]
    assert physics["velocity_ratio"]["median"] == pytest.approx(1.0, abs=0.12)
    assert physics["effective_viscosity_mpa_s"] == pytest.approx(1.6, rel=0.35)
    assert result["model_curve"] and len(result["model_curve"]["d"]) == 40


def test_uncalibrated_results_are_in_pixels(run):
    result, _ = analyze_run(run[0], AnalysisParams())
    assert result["units"]["length"] == "px"
    assert result["summary"]["gas_flux_ml_min"] is None
    assert result["physics"] is None


def test_capture_fps_override_scales_velocities(run):
    detection_run, _ = run
    base, _ = analyze_run(detection_run, AnalysisParams())
    detection_run.capture_fps = detection_run.video.fps * 4  # slow motion: 4x real speed
    fast, _ = analyze_run(detection_run, AnalysisParams())
    detection_run.capture_fps = detection_run.video.fps
    ratio = fast["summary"]["rise_velocity"]["mean"] / base["summary"]["rise_velocity"]["mean"]
    assert ratio == pytest.approx(4.0, rel=1e-3)


def test_roi_and_counting_line(demo_video, tmp_path):
    path, truth = demo_video
    params = AnalysisParams(
        roi=Roi(x=0, y=100, width=640, height=300),
        counting_line_y=200,
        calibration=Calibration(px_per_mm=PX_PER_MM),
        sampling={"stride": 1, "max_frames": 120},
    )
    detection_run = run_detection(path, params, out_dir=tmp_path)
    assert detection_run.roi == (0, 100, 640, 400)
    assert detection_run.det[:, 1].min() >= 100 - 10
    result, _ = analyze_run(detection_run, params)
    truth_line = summarize_truth({**truth, "frames": truth["frames"][:120]}, line_y=200)
    assert result["summary"]["line_crossings"] == pytest.approx(truth_line["crossings"], abs=3)
