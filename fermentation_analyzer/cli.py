"""Command line: analyse a video, make a demo video, or start the web app."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _analyze(args: argparse.Namespace) -> int:
    from fermentation_analyzer.export import tracks_csv
    from fermentation_analyzer.params import AnalysisParams
    from fermentation_analyzer.pipeline import analyze_video

    params = (
        AnalysisParams.model_validate_json(Path(args.params).read_text())
        if args.params
        else AnalysisParams()
    )
    if args.px_per_mm:
        params.calibration.px_per_mm = args.px_per_mm
    if args.fps:
        params.calibration.capture_fps = args.fps
    if args.background:
        params.detector.background = args.background
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def progress(stage: str, fraction: float) -> None:
        print(f"\r{stage}: {fraction:5.1%}", end="", file=sys.stderr, flush=True)

    result, tracks, run = analyze_video(args.video, params, out_dir=out, progress=progress)
    print(file=sys.stderr)
    if args.annotated_video:
        from fermentation_analyzer.render import TrackIndex
        from fermentation_analyzer.video_export import VideoExportOptions, export_annotated_video

        info = export_annotated_video(
            run,
            TrackIndex.from_tracks(tracks),
            result["summary"]["counting_line_y"],
            args.video,
            out / "annotated",
            VideoExportOptions(outline=args.outline),
            progress=lambda f: progress("Rendering annotated video", f),
        )
        print(file=sys.stderr)
        result["annotated_video"] = info
    result["params"] = params.model_dump()
    (out / "result.json").write_text(json.dumps(result, indent=1))
    (out / "tracks.csv").write_text(tracks_csv(result))
    s, u = result["summary"], result["units"]
    print(
        json.dumps(
            {
                "bubbles": s["unique_bubbles"],
                "production_rate_hz": s["production_rate_hz"],
                "crossing_rate_hz": s["crossing_rate_hz"],
                f"mean_rise_velocity_{u['velocity']}": s["rise_velocity"]["mean"],
                f"sauter_diameter_{u['length']}": s["diameter"].get("d32_sauter"),
                "gas_flux_ml_min": s["gas_flux_ml_min"],
                "nucleation_sites": s["nucleation_sites"],
                "annotated_video": result.get("annotated_video", {}).get("file"),
                "output": str(out),
            },
            indent=1,
        )
    )
    return 0


def _demo(args: argparse.Namespace) -> int:
    from fermentation_analyzer.synthetic import SyntheticConfig, generate

    truth = generate(args.output, SyntheticConfig(duration_s=args.duration, seed=args.seed))
    print(json.dumps(truth["summary"], indent=1))
    return 0


def _training_set(args: argparse.Namespace) -> int:
    from fermentation_analyzer.training_data import TrainingSetOptions, build_training_set

    width, height = (int(v) for v in args.size.lower().split("x"))
    options = TrainingSetOptions(
        images=args.images,
        width=width,
        height=height,
        min_diameter_px=args.min_diameter,
        max_diameter_px=args.max_diameter,
        density=args.density,
        seed=args.seed,
    )
    stats = build_training_set(
        Path(args.output),
        options,
        progress=lambda f: print(f"\rGenerating: {f:5.1%}", end="", file=sys.stderr, flush=True),
    )
    print(file=sys.stderr)
    print(json.dumps(stats, indent=1))
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("fermentation_analyzer.web.app:app", host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fermentation-analyzer", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="Analyse a video and write result.json + tracks.csv")
    analyze.add_argument("video")
    analyze.add_argument("--out", default="analysis")
    analyze.add_argument("--params", help="JSON file with AnalysisParams")
    analyze.add_argument("--px-per-mm", type=float)
    analyze.add_argument("--fps", type=float, help="Real capture frame rate (slow motion)")
    analyze.add_argument("--background", choices=["median", "local"])
    analyze.add_argument(
        "--annotated-video", action="store_true", help="Also write the video with the drawings"
    )
    analyze.add_argument("--outline", choices=["contour", "ellipse", "none"], default="contour")
    analyze.set_defaults(func=_analyze)

    demo = sub.add_parser("demo-video", help="Write a synthetic fermentation video + truth")
    demo.add_argument("output")
    demo.add_argument("--duration", type=float, default=6.0)
    demo.add_argument("--seed", type=int, default=7)
    demo.set_defaults(func=_demo)

    training = sub.add_parser(
        "training-set", help="Synthetic bubble images with exact YOLO labels (zip)"
    )
    training.add_argument("output", help="e.g. bubbles-synthetic.zip")
    training.add_argument("--images", type=int, default=300)
    training.add_argument("--size", default="640x480", help="WIDTHxHEIGHT")
    training.add_argument("--min-diameter", type=float, default=4.0, help="Pixels")
    training.add_argument("--max-diameter", type=float, default=40.0, help="Pixels")
    training.add_argument("--density", choices=["low", "medium", "high", "mixed"], default="mixed")
    training.add_argument("--seed", type=int, default=0)
    training.set_defaults(func=_training_set)

    serve = sub.add_parser("serve", help="Start the web app")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    serve.set_defaults(func=_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
