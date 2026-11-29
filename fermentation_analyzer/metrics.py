"""Bubble characteristics from tracks: counts, sizes, kinematics, nucleation, gas flux, physics.

Lengths are reported in mm when a scale (px/mm) is given, otherwise in pixels;
``result["units"]`` says which. Positions (``x``, ``y`` fields) always stay in
original-frame pixels so they can be drawn on the video.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from fermentation_analyzer.params import AnalysisParams
from fermentation_analyzer.physics import (
    SUGAR_PER_CO2,
    Liquid,
    co2_density,
    drag_coefficient,
    eotvos,
    fit_effective_viscosity,
    regime,
    reynolds,
    terminal_velocity,
    weber,
)
from fermentation_analyzer.tracking import Track

if TYPE_CHECKING:
    from fermentation_analyzer.pipeline import DetectionRun

NICE_BINS = [0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600]


def _r(value: float | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    if value == 0:
        return 0.0
    return round(value, max(0, digits - 1 - int(math.floor(math.log10(abs(value))))))


def _stats(values: list[float]) -> dict:
    if not values:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p10": None,
            "median": None,
            "p90": None,
            "max": None,
        }
    a = np.asarray(values, dtype=float)
    return {
        "n": int(a.size),
        "mean": _r(a.mean()),
        "std": _r(a.std()),
        "min": _r(a.min()),
        "p10": _r(np.percentile(a, 10)),
        "median": _r(np.median(a)),
        "p90": _r(np.percentile(a, 90)),
        "max": _r(a.max()),
    }


def _histogram(values: list[float], max_bins: int = 30) -> dict:
    if not values:
        return {"edges": [], "counts": []}
    a = np.asarray(values, dtype=float)
    bins = min(max_bins, max(5, int(math.sqrt(a.size)) + 1))
    counts, edges = np.histogram(a, bins=bins)
    return {"edges": [_r(e) for e in edges], "counts": counts.tolist()}


def _slope(t: np.ndarray, v: np.ndarray) -> float:
    if len(t) < 2 or np.ptp(t) == 0:
        return 0.0
    return float(np.polyfit(t, v, 1)[0])


class _Context:
    def __init__(self, run: DetectionRun, params: AnalysisParams, tracks: list[Track]):
        self.run = run
        self.params = params
        self.px_per_mm = params.calibration.px_per_mm
        self.calibrated = self.px_per_mm is not None
        self.mm_per_px = 1.0 / self.px_per_mm if self.calibrated else 1.0
        self.times = run.step_time
        self.steps = len(self.times)
        self.step_dt = run.step_dt
        self.duration = float(self.times[-1] - self.times[0] + self.step_dt)
        self.x0, self.y0, self.x1, self.y1 = run.roi
        line = params.counting_line_y
        self.line_y = (self.y0 + self.y1) / 2 if line is None else min(max(line, self.y0), self.y1)
        lp = params.liquid
        self.gas_density = co2_density(lp.temperature_c, lp.pressure_kpa)
        self.liquid = Liquid(
            density=lp.density_kg_m3,
            viscosity=lp.viscosity_mpa_s / 1000,
            surface_tension=lp.surface_tension_mn_m / 1000,
            gas_density=self.gas_density,
        )
        self.max_gap = params.tracking.max_gap

    def length(self, px: float) -> float:
        return px * self.mm_per_px

    def to_m(self, px: float) -> float:
        return px * self.mm_per_px / 1000.0


def _track_metrics(track: Track, ctx: _Context) -> dict:
    steps = np.asarray(track.steps)
    t = ctx.times[steps]
    x, y = np.asarray(track.x), np.asarray(track.y)
    w, h = np.asarray(track.w), np.asarray(track.h)
    d = np.sqrt(w * h)
    n = len(steps)
    d_med = float(np.median(d))
    volume_px = float(np.median(math.pi / 6 * w * w * h))  # axisymmetric ellipsoid
    vx, vy = _slope(t, x), _slope(t, y)
    rise = -vy
    segments = np.hypot(np.diff(x), np.diff(y))
    path = float(segments.sum())
    net = float(math.hypot(x[-1] - x[0], y[-1] - y[0]))
    speeds = segments / np.maximum(np.diff(t), 1e-9)
    stationary = net < max(d_med, 3.0)

    accel = None
    growth = None
    if n >= 5 and np.ptp(t) > 0:
        accel = -2.0 * float(np.polyfit(t, y, 2)[0])
        growth = _slope(t, d)
    wobble_amp = None
    wobble_hz = None
    if n >= 6 and not stationary:
        residual = x - np.polyval(np.polyfit(t, x, 1), t)
        wobble_amp = math.sqrt(2) * float(residual.std())
        if n >= 8 and wobble_amp > 0.4:
            crossings = int(np.count_nonzero(np.diff(np.sign(residual)) != 0))
            wobble_hz = crossings / (2 * max(float(np.ptp(t)), 1e-9))

    # A bubble coming in through an edge is first seen at most about one step of
    # its motion inside it; one leaving may also be missed a frame or two before.
    # The first / last moves are used, not the mean speed: a bubble detaching from a
    # nucleation site starts slowly, one entering from below is already fast.
    per_step = segments / np.maximum(np.diff(steps), 1)
    first_motion = float(np.median(per_step[:2])) if len(per_step) else 0.0
    last_motion = float(np.median(per_step[-2:])) if len(per_step) else 0.0
    entry = d_med / 2 + 1.2 * first_motion + 2
    leave = d_med + 1.5 * last_motion + 2
    if steps[0] == 0:
        origin = "present_at_start"
    elif y[0] > ctx.y1 - entry:
        origin = "entered_bottom"
    elif y[0] < ctx.y0 + entry:
        origin = "entered_top"
    elif x[0] < ctx.x0 + entry or x[0] > ctx.x1 - entry:
        origin = "entered_side"
    else:
        origin = "nucleated"
    if steps[-1] >= ctx.steps - 1 - ctx.max_gap:
        fate = "in_view_at_end"
    elif y[-1] < ctx.y0 + leave:
        fate = "exited_top"
    elif y[-1] > ctx.y1 - leave:
        fate = "exited_bottom"
    elif x[-1] < ctx.x0 + leave or x[-1] > ctx.x1 - leave:
        fate = "exited_side"
    else:
        fate = "vanished"

    crossing_t = None
    crossing_volume_px = None
    crossed_down = False
    for i in range(n - 1):
        if crossing_t is None and y[i] > ctx.line_y >= y[i + 1]:
            frac = (y[i] - ctx.line_y) / (y[i] - y[i + 1])
            crossing_t = float(t[i] + frac * (t[i + 1] - t[i]))
            v_i = math.pi / 6 * w[i] ** 2 * h[i]
            v_j = math.pi / 6 * w[i + 1] ** 2 * h[i + 1]
            crossing_volume_px = float((v_i + v_j) / 2)
        if y[i] < ctx.line_y <= y[i + 1]:
            crossed_down = True

    L = ctx.length
    m = {
        "id": track.id,
        "n": n,
        "first_step": int(steps[0]),
        "last_step": int(steps[-1]),
        "t_start": _r(t[0], 6),
        "t_end": _r(t[-1], 6),
        "duration_s": _r(t[-1] - t[0]),
        "x0": _r(x[0], 5),
        "y0": _r(y[0], 5),
        "x1": _r(x[-1], 5),
        "y1": _r(y[-1], 5),
        "d_px": _r(d_med),
        "d": _r(L(d_med)),
        "aspect_ratio": _r(float(np.median(w / h))),
        "volume": _r(volume_px * ctx.mm_per_px**3),
        "vx": _r(L(vx)),
        "rise_velocity": _r(L(rise)),
        "speed": _r(L(math.hypot(vx, vy))),
        "max_speed": _r(L(float(speeds.max()))) if len(speeds) else None,
        "rise_acceleration": _r(L(accel)) if accel is not None else None,
        "growth_rate": _r(L(growth)) if growth is not None else None,
        "straightness": _r(net / path) if path > 0 else None,
        "wobble_amplitude": _r(L(wobble_amp)) if wobble_amp is not None else None,
        "wobble_hz": _r(wobble_hz) if wobble_hz is not None else None,
        "stationary": bool(stationary),
        "origin": origin,
        "fate": fate,
        "crossed_line": crossing_t is not None,
        "crossing_t": _r(crossing_t, 6),
        "crossed_down": crossed_down,
        "_crossing_volume_px": crossing_volume_px,
    }
    if ctx.calibrated and not stationary and rise > 0:
        d_m, v_m = ctx.to_m(d_med), ctx.to_m(rise)
        re, eo = reynolds(ctx.liquid, d_m, v_m), eotvos(ctx.liquid, d_m)
        m.update(
            reynolds=_r(re),
            eotvos=_r(eo),
            weber=_r(weber(ctx.liquid, d_m, v_m)),
            drag_coefficient=_r(drag_coefficient(ctx.liquid, d_m, v_m)),
            regime=regime(eo, re),
            model_velocity=_r(terminal_velocity(ctx.liquid, d_m) * 1000),
            velocity_ratio=_r(v_m / max(terminal_velocity(ctx.liquid, d_m), 1e-9)),
        )
    return m


def _nucleation_sites(tracks: list[dict], ctx: _Context, radius: float) -> list[dict]:
    births = sorted(
        (m["t_start"], m["x0"], m["y0"], m["d"]) for m in tracks if m["origin"] == "nucleated"
    )
    sites: list[dict] = []
    for t, x, y, d in births:
        best, best_dist = None, radius
        for site in sites:
            dist = math.hypot(site["x"] - x, site["y"] - y)
            if dist <= best_dist:
                best, best_dist = site, dist
        if best is None:
            sites.append({"x": x, "y": y, "times": [t], "d": [d]})
        else:
            k = len(best["times"])
            best["x"] = (best["x"] * k + x) / (k + 1)
            best["y"] = (best["y"] * k + y) / (k + 1)
            best["times"].append(t)
            best["d"].append(d)
    out = []
    for site in sorted(sites, key=lambda s: -len(s["times"])):
        times = np.asarray(sorted(site["times"]))
        if len(times) < 3:
            continue
        intervals = np.diff(times)
        span = float(times[-1] - times[0])
        out.append(
            {
                "id": len(out) + 1,
                "x": _r(site["x"], 5),
                "y": _r(site["y"], 5),
                "height": _r(ctx.length(ctx.y1 - site["y"])),
                "bubbles": int(len(times)),
                "frequency_hz": _r((len(times) - 1) / span) if span > 0 else None,
                "interval_cv": _r(intervals.std() / intervals.mean())
                if intervals.mean() > 0
                else None,
                "mean_d": _r(float(np.mean(site["d"]))),
            }
        )
    return out


def _bin_width(duration: float, step_dt: float) -> float:
    target = max(duration / 40, 2 * step_dt)
    return next((b for b in NICE_BINS if b >= target), NICE_BINS[-1])


def compute_metrics(run: DetectionRun, tracks: list[Track], params: AnalysisParams) -> dict:
    ctx = _Context(run, params, tracks)
    per_track = [_track_metrics(track, ctx) for track in tracks]
    moving = [m for m in per_track if not m["stationary"]]
    rising = [m for m in moving if (m["rise_velocity"] or 0) > 0]
    unit = "mm" if ctx.calibrated else "px"

    # --- per-frame series --------------------------------------------------
    steps = ctx.steps
    det_counts = np.bincount(run.det_step, minlength=steps)[:steps]
    tracked_counts = np.zeros(steps, dtype=int)
    void = np.zeros(steps, dtype=float)
    for track in tracks:
        s = np.asarray(track.steps)
        tracked_counts[s] += 1
        void[s] += math.pi / 4 * np.asarray(track.w) * np.asarray(track.h)
    roi_area_px = (ctx.x1 - ctx.x0) * (ctx.y1 - ctx.y0)
    void /= roi_area_px

    # --- sizes and velocities ----------------------------------------------
    diameters = [m["d"] for m in moving]
    d_arr = np.asarray(diameters, dtype=float)
    size = _stats(diameters)
    if d_arr.size:
        size["d32_sauter"] = _r((d_arr**3).sum() / (d_arr**2).sum())
        size["d43"] = _r((d_arr**4).sum() / (d_arr**3).sum())
    rise_v = [m["rise_velocity"] for m in moving]

    # --- events: births, line crossings, gas flux --------------------------
    births = [m for m in per_track if m["origin"] != "present_at_start"]
    crossing = [m for m in per_track if m["crossed_line"] and not m["stationary"]]
    crossed_down = sum(1 for m in per_track if m["crossed_down"])
    gas_ml_min = co2_mg_min = sugar_mg_min = None
    if ctx.calibrated:
        volume_mm3 = sum(m["_crossing_volume_px"] for m in crossing) * ctx.mm_per_px**3
        gas_ml_min = volume_mm3 / ctx.duration * 60 / 1000
        co2_mg_min = gas_ml_min * ctx.gas_density  # kg/m³ == mg/mL
        sugar_mg_min = co2_mg_min * SUGAR_PER_CO2

    # --- nucleation sites ----------------------------------------------------
    median_d_px = float(np.median([m["d_px"] for m in moving])) if moving else 5.0
    speeds_px = [m["speed"] / ctx.mm_per_px for m in moving]
    step_motion = (float(np.median(speeds_px)) if speeds_px else 0.0) * ctx.step_dt
    site_radius = max(2.5 * median_d_px, 0.75 * step_motion, 8.0)
    sites = _nucleation_sites(per_track, ctx, site_radius)

    # --- timeline ------------------------------------------------------------
    bin_s = _bin_width(ctx.duration, ctx.step_dt)
    n_bins = max(1, int(math.ceil(ctx.duration / bin_s)))
    edges = np.arange(n_bins + 1) * bin_s
    covered = np.minimum(edges[1:], ctx.duration) - edges[:-1]
    birth_hist = np.histogram([m["t_start"] for m in births], bins=edges)[0]
    cross_hist = np.histogram([m["crossing_t"] for m in crossing], bins=edges)[0]
    t_steps = ctx.times
    bin_of_step = np.minimum((t_steps / bin_s).astype(int), n_bins - 1)
    mean_count = np.bincount(bin_of_step, weights=tracked_counts, minlength=n_bins) / np.maximum(
        np.bincount(bin_of_step, minlength=n_bins), 1
    )
    mean_rise = []
    for b in range(n_bins):
        values = [
            m["rise_velocity"]
            for m in moving
            if edges[b] <= (m["t_start"] + m["t_end"]) / 2 < edges[b + 1]
        ]
        mean_rise.append(_r(np.mean(values)) if values else None)
    timeline = {
        "bin_s": bin_s,
        "t": [_r(e + bin_s / 2, 6) for e in edges[:-1]],
        "births_per_s": [
            _r(c / max(cov, 1e-9)) for c, cov in zip(birth_hist, covered, strict=True)
        ],
        "crossings_per_s": [
            _r(c / max(cov, 1e-9)) for c, cov in zip(cross_hist, covered, strict=True)
        ],
        "mean_count": [_r(v) for v in mean_count],
        "mean_rise_velocity": mean_rise,
    }
    if ctx.calibrated:
        flux = np.zeros(n_bins)
        for m in crossing:
            b = min(int(m["crossing_t"] / bin_s), n_bins - 1)
            flux[b] += m["_crossing_volume_px"] * ctx.mm_per_px**3
        timeline["gas_flux_ml_min"] = [
            _r(f / max(cov, 1e-9) * 60 / 1000) for f, cov in zip(flux, covered, strict=True)
        ]

    activity_trend = None
    rates = np.asarray(timeline["crossings_per_s"], dtype=float)
    if n_bins >= 4 and ctx.duration >= 20 and rates.mean() > 0:
        slope = _slope(edges[:-1] + bin_s / 2, rates)
        activity_trend = slope / rates.mean() * 60 * 100  # % per minute

    # --- profiles along the height --------------------------------------------
    profile = _height_profile(tracks, per_track, ctx)

    # --- velocity-size relation and physics ------------------------------------
    power_law = None
    usable = [(m["d"], m["rise_velocity"]) for m in rising if m["n"] >= 5]
    if len(usable) >= 5:
        ld = np.log([u[0] for u in usable])
        lv = np.log([u[1] for u in usable])
        if np.ptp(ld) > math.log(1.3):
            b, a = np.polyfit(ld, lv, 1)
            pred = a + b * ld
            r2 = 1 - ((lv - pred) ** 2).sum() / max(((lv - lv.mean()) ** 2).sum(), 1e-12)
            power_law = {"a": _r(math.exp(a)), "b": _r(b), "r2": _r(r2)}

    physics = None
    model_curve = None
    if ctx.calibrated and rising:
        mu_eff = fit_effective_viscosity(
            ctx.liquid,
            [m["d"] / 1000 for m in rising if m["n"] >= 5],
            [m["rise_velocity"] / 1000 for m in rising if m["n"] >= 5],
        )
        physics = {
            "co2_density_g_l": _r(ctx.gas_density),
            "reynolds": _stats([m["reynolds"] for m in rising]),
            "eotvos": _stats([m["eotvos"] for m in rising]),
            "drag_coefficient": _stats([m["drag_coefficient"] for m in rising]),
            "velocity_ratio": _stats([m["velocity_ratio"] for m in rising]),
            "regimes": _count([m["regime"] for m in rising]),
            "effective_viscosity_mpa_s": _r(mu_eff * 1000) if mu_eff else None,
        }
        lo, hi = min(diameters), max(diameters)
        grid = np.linspace(max(lo * 0.8, 0.02), hi * 1.2, 40)
        model_curve = {
            "d": [_r(g) for g in grid],
            "contaminated": [_r(terminal_velocity(ctx.liquid, g / 1000) * 1000) for g in grid],
            "pure": [_r(terminal_velocity(ctx.liquid, g / 1000, "pure") * 1000) for g in grid],
        }

    total_dets = int(len(run.det))
    summary = {
        "frames_processed": steps,
        "duration_s": _r(ctx.duration),
        "capture_fps": _r(run.capture_fps),
        "effective_fps": _r(1 / ctx.step_dt),
        "unique_bubbles": len(per_track),
        "moving_bubbles": len(moving),
        "attached_bubbles": len(per_track) - len(moving),
        "new_bubbles": len(births),
        "production_rate_hz": _r(len(births) / ctx.duration),
        "line_crossings": len(crossing),
        "line_crossings_down": crossed_down,
        "crossing_rate_hz": _r(len(crossing) / ctx.duration),
        "counting_line_y": _r(ctx.line_y, 5),
        "count_per_frame": _stats(tracked_counts.tolist()),
        "raw_detections_per_frame": _r(total_dets / steps),
        "untracked_fraction": _r(1 - tracked_counts.sum() / total_dets) if total_dets else None,
        "number_density_per_cm2": _r(tracked_counts.mean() / (roi_area_px * ctx.mm_per_px**2 / 100))
        if ctx.calibrated
        else None,
        "void_fraction": _stats(void.tolist()),
        "diameter": size,
        "volume": _stats([m["volume"] for m in moving]),
        "aspect_ratio": _stats([m["aspect_ratio"] for m in moving]),
        "rise_velocity": _stats(rise_v),
        "speed": _stats([m["speed"] for m in moving]),
        "horizontal_velocity": _stats([m["vx"] for m in moving]),
        "rise_acceleration": _stats(
            [m["rise_acceleration"] for m in moving if m["rise_acceleration"] is not None]
        ),
        "growth_rate": _stats([m["growth_rate"] for m in moving if m["growth_rate"] is not None]),
        "straightness": _stats([m["straightness"] for m in moving if m["straightness"]]),
        "wobble_amplitude": _stats(
            [m["wobble_amplitude"] for m in moving if m["wobble_amplitude"] is not None]
        ),
        "wobble_hz": _stats([m["wobble_hz"] for m in moving if m["wobble_hz"] is not None]),
        "residence_time_s": _stats([m["duration_s"] for m in moving]),
        "gas_flux_ml_min": _r(gas_ml_min),
        "co2_mg_min": _r(co2_mg_min),
        "sugar_equivalent_mg_min": _r(sugar_mg_min),
        "nucleation_sites": len(sites),
        "activity_trend_pct_per_min": _r(activity_trend),
        "velocity_size_power_law": power_law,
        "origins": _count([m["origin"] for m in per_track]),
        "fates": _count([m["fate"] for m in per_track]),
        "mean_inference_ms": run.inference_ms,
    }
    for m in per_track:
        m.pop("_crossing_volume_px", None)
    return {
        "units": {
            "length": unit,
            "velocity": f"{unit}/s",
            "acceleration": f"{unit}/s²",
            "volume": f"{unit}³",
            "calibrated": ctx.calibrated,
        },
        "video": run.video.to_dict(),
        "roi": list(run.roi),
        "detector": run.detector,
        "summary": summary,
        "physics": physics,
        "series": _series(ctx.times, det_counts, tracked_counts, void),
        "timeline": timeline,
        "histograms": {
            "diameter": _histogram(diameters),
            "rise_velocity": _histogram(rise_v),
        },
        "profile": profile,
        "model_curve": model_curve,
        "sites": sites,
        "tracks": per_track,
    }


def _count(values: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return out


def _series(times, det_counts, tracked_counts, void, max_points: int = 800) -> dict:
    every = max(1, -(-len(times) // max_points))
    return {
        "every": every,
        "t": [_r(v, 6) for v in times[::every]],
        "detections": det_counts[::every].tolist(),
        "tracked": tracked_counts[::every].tolist(),
        "void_fraction": [_r(v) for v in void[::every]],
    }


def _height_profile(tracks: list[Track], per_track: list[dict], ctx: _Context, bins: int = 12):
    """Mean instantaneous rise velocity and diameter vs height above the ROI bottom."""
    heights, velocities, diameters = [], [], []
    for track, m in zip(tracks, per_track, strict=True):
        if m["stationary"] or len(track) < 3:
            continue
        t = ctx.times[np.asarray(track.steps)]
        y = np.asarray(track.y)
        heights.append(ctx.y1 - y)
        velocities.append(-np.gradient(y, t))
        diameters.append(np.sqrt(np.multiply(track.w, track.h)))
    if not heights:
        return None
    hgt = np.concatenate(heights)
    vel = np.concatenate(velocities)
    dia = np.concatenate(diameters)
    edges = np.linspace(0, ctx.y1 - ctx.y0, bins + 1)
    index = np.clip(np.digitize(hgt, edges) - 1, 0, bins - 1)
    out = {"height": [], "rise_velocity": [], "diameter": [], "n": []}
    for b in range(bins):
        sel = index == b
        out["height"].append(_r(ctx.length((edges[b] + edges[b + 1]) / 2)))
        out["n"].append(int(sel.sum()))
        out["rise_velocity"].append(
            _r(ctx.length(float(np.median(vel[sel])))) if sel.any() else None
        )
        out["diameter"].append(_r(ctx.length(float(np.median(dia[sel])))) if sel.any() else None)
    return out
