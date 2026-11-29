"use strict";

const $ = (id) => document.getElementById(id);
const api = (path) => `api/${path}`;
const state = {
  config: null,
  video: null,
  params: null,
  tool: "roi",
  roi: null,
  lineY: null,
  calib: [],
  frameImage: null,
  frameIndex: 0,
  preview: [],
  jobId: null,
  result: null,
  frames: null,
  playing: false,
  charts: {},
  trackSort: { key: "id", dir: 1 },
  showAllTracks: false,
};

// ---------------------------------------------------------------- helpers
async function request(path, options = {}) {
  const response = await fetch(api(path), options);
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = typeof body.detail === "string"
        ? body.detail
        : Array.isArray(body.detail)
          ? body.detail.map((e) => `${(e.loc || []).slice(-1)[0] ?? ""} ${e.msg}`.trim()).join("; ")
          : JSON.stringify(body.detail);
    } catch { /* not JSON */ }
    throw new Error(detail);
  }
  return response.headers.get("content-type")?.includes("json") ? response.json() : response;
}
const postJSON = (path, body) =>
  request(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

function fmt(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(value)) return "–";
  if (typeof value !== "number") return String(value);
  if (value === 0) return "0";
  const abs = Math.abs(value);
  if (abs >= 10000) return Math.round(value).toLocaleString();
  if (abs >= 1000) return value.toLocaleString(undefined, { maximumFractionDigits: 0 });
  return Number(value.toPrecision(digits)).toString();
}
const getPath = (obj, path) => path.split(".").reduce((o, k) => (o == null ? undefined : o[k]), obj);
function setPath(obj, path, value) {
  const keys = path.split(".");
  let target = obj;
  for (const key of keys.slice(0, -1)) target = target[key] ??= {};
  target[keys.at(-1)] = value;
}
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const clone = (value) => JSON.parse(JSON.stringify(value));

// ------------------------------------------------------------------ init
async function init() {
  state.config = await request("config");
  state.params = clone(state.config.defaults);
  $("version").textContent = `v${state.config.version}`;
  if (!state.config.engine.mounted) $("engine-link").classList.add("hidden");
  bindForm();
  bindSetupCanvas();
  bindViewer();
  loadRecent();
  request("training-sets").then((sets) => sets[0] && showTraining(sets[0])).catch(() => {});
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => state.result && renderCharts());
}

async function loadRecent() {
  try {
    const jobs = (await request("jobs")).filter((j) => j.state === "done").slice(0, 6);
    if (!jobs.length) return;
    $("recent").classList.remove("hidden");
    $("jobs-list").replaceChildren(
      ...jobs.map((job) => {
        const button = document.createElement("button");
        const when = new Date(job.created_at * 1000).toLocaleString();
        button.innerHTML = `<span>${escapeHtml(job.video_name)} <span class="muted small">· ${when}</span></span><span class="badge done">done</span>`;
        button.onclick = () => openJob(job.id, job.video_id);
        return button;
      }),
    );
  } catch { /* first start */ }
}

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

// ------------------------------------------------------------------ video
const drop = $("drop");
["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (ev) => ev.dataTransfer.files[0] && uploadVideo(ev.dataTransfer.files[0]));
$("file").addEventListener("change", () => $("file").files[0] && uploadVideo($("file").files[0]));
$("demo").addEventListener("click", async () => {
  setVideoStatus("Generating a synthetic fermentation video…");
  $("demo").disabled = true;
  try {
    const video = await request("videos/demo?duration_s=6", { method: "POST" });
    state.params = clone(video.suggested_params);
    await setVideo(video);
  } catch (err) {
    setVideoStatus(err.message, true);
  } finally {
    $("demo").disabled = false;
  }
});

function setVideoStatus(text, error = false) {
  $("video-status").textContent = text;
  $("video-status").classList.toggle("error", error);
}

function uploadVideo(file) {
  const form = new FormData();
  form.append("file", file);
  const xhr = new XMLHttpRequest();
  xhr.open("POST", api("videos"));
  xhr.upload.onprogress = (e) => e.lengthComputable && setVideoStatus(`Uploading ${file.name}… ${Math.round((100 * e.loaded) / e.total)}%`);
  xhr.onload = async () => {
    let body = {};
    try { body = JSON.parse(xhr.responseText); } catch { /* empty */ }
    if (xhr.status >= 400) return setVideoStatus(body.detail || "Upload failed", true);
    state.params = clone(state.config.defaults);
    await setVideo(body);
  };
  xhr.onerror = () => setVideoStatus("Upload failed", true);
  xhr.send(form);
}

async function setVideo(video) {
  state.video = video;
  state.roi = state.params.roi ? { ...state.params.roi } : null;
  state.lineY = state.params.counting_line_y;
  state.calib = [];
  state.preview = [];
  const demo = video.demo ? " · demo video, scale 15 px/mm" : "";
  setVideoStatus(`${video.name}: ${video.width}×${video.height}, ${fmt(video.fps)} fps, ${video.frame_count} frames (${fmt(video.duration_s)} s)${demo}`);
  fillForm();
  $("frame-slider").max = Math.max(0, video.frame_count - 1);
  $("frame-slider").value = Math.min(Math.round(video.fps), video.frame_count - 1);
  $("step-setup").classList.remove("hidden");
  await loadSetupFrame(+$("frame-slider").value);
  $("step-setup").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ------------------------------------------------------------------- form
function bindForm() {
  document.querySelectorAll("[data-path]").forEach((el) => {
    el.addEventListener("change", () => {
      const path = el.dataset.path;
      let value;
      if (el.type === "checkbox") value = el.checked;
      else if (el.type === "number") value = el.value === "" ? null : Number(el.value);
      else if (path === "detector.classes") value = el.value.split(",").map((s) => s.trim()).filter(Boolean);
      else value = el.value === "" ? null : el.value;
      setPath(state.params, path, value);
      if (path === "detector.kind") updateKind();
      if (path.startsWith("liquid.")) $("liquid-preset").value = "";
      if (path.startsWith("detector.") || path.startsWith("sampling.process")) state.preview = [], drawSetup();
    });
  });
  $("liquid-preset").addEventListener("change", () => {
    const preset = state.config.liquid_presets[$("liquid-preset").value];
    if (!preset) return;
    state.params.liquid = { ...preset };
    fillForm();
  });
}

function fillForm() {
  document.querySelectorAll("[data-path]").forEach((el) => {
    const value = getPath(state.params, el.dataset.path);
    if (el.type === "checkbox") el.checked = !!value;
    else if (Array.isArray(value)) el.value = value.join(",");
    else el.value = value ?? "";
  });
  if (state.params.detector.kind === "remote" && !state.params.detector.engine_url) {
    state.params.detector.engine_url = state.config.engine.remote_url;
    document.querySelector('[data-path="detector.engine_url"]').value = state.config.engine.remote_url;
  }
  updateKind();
}

function updateKind() {
  const kind = state.params.detector.kind;
  document.querySelectorAll("[data-kind]").forEach((el) => {
    el.classList.toggle("hidden", !el.dataset.kind.split(" ").includes(kind));
  });
  if (kind === "remote" && !state.params.detector.engine_url) {
    state.params.detector.engine_url = state.config.engine.remote_url;
    document.querySelector('[data-path="detector.engine_url"]').value = state.config.engine.remote_url;
  }
}

function currentParams() {
  const params = clone(state.params);
  params.roi = state.roi ? roundRoi(state.roi) : null;
  params.counting_line_y = state.lineY;
  return params;
}
const roundRoi = (r) => ({ x: Math.round(r.x), y: Math.round(r.y), width: Math.round(r.width), height: Math.round(r.height) });

// ------------------------------------------------------------ setup canvas
const HINTS = {
  roi: "Drag on the image to select the region of interest. Keep the liquid, leave out the surface foam and labels.",
  line: "Click to place the horizontal counting line. Bubbles crossing it upwards are counted and give the gas flux.",
  calibrate: "Click the two ends of something of known length (vessel width, a ruler, a scale bar).",
};

function bindSetupCanvas() {
  document.querySelectorAll("[data-tool]").forEach((button) => {
    button.addEventListener("click", () => {
      state.tool = button.dataset.tool;
      document.querySelectorAll("[data-tool]").forEach((b) => b.classList.toggle("active", b === button));
      $("tool-hint").textContent = HINTS[state.tool];
      $("calib-box").classList.toggle("hidden", state.tool !== "calibrate" || state.calib.length < 2);
    });
  });
  $("reset-roi").addEventListener("click", () => { state.roi = null; state.preview = []; drawSetup(); });
  let timer = null;
  $("frame-slider").addEventListener("input", () => {
    $("frame-label").textContent = $("frame-slider").value;
    clearTimeout(timer);
    timer = setTimeout(() => loadSetupFrame(+$("frame-slider").value), 120);
  });
  $("test-detect").addEventListener("click", testDetection);
  $("calib-apply").addEventListener("click", applyCalibration);
  $("run").addEventListener("click", runAnalysis);

  const canvas = $("setup-canvas");
  let dragStart = null;
  const toVideo = (ev) => {
    const rect = canvas.getBoundingClientRect();
    const sx = state.video.width / rect.width;
    const sy = state.video.height / rect.height;
    return {
      x: Math.min(Math.max((ev.clientX - rect.left) * sx, 0), state.video.width),
      y: Math.min(Math.max((ev.clientY - rect.top) * sy, 0), state.video.height),
    };
  };
  canvas.addEventListener("pointerdown", (ev) => {
    if (!state.video) return;
    const p = toVideo(ev);
    if (state.tool === "roi") {
      dragStart = p;
      canvas.setPointerCapture(ev.pointerId);
    } else if (state.tool === "line") {
      state.lineY = Math.round(p.y);
      drawSetup();
    } else {
      state.calib = state.calib.length >= 2 ? [p] : [...state.calib, p];
      if (state.calib.length === 2) {
        const [a, b] = state.calib;
        $("calib-px").textContent = fmt(Math.hypot(a.x - b.x, a.y - b.y), 4);
        $("calib-box").classList.remove("hidden");
        $("calib-mm").focus();
      } else $("calib-box").classList.add("hidden");
      drawSetup();
    }
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (!dragStart) return;
    const p = toVideo(ev);
    state.roi = {
      x: Math.min(dragStart.x, p.x), y: Math.min(dragStart.y, p.y),
      width: Math.abs(p.x - dragStart.x), height: Math.abs(p.y - dragStart.y),
    };
    drawSetup();
  });
  canvas.addEventListener("pointerup", () => {
    if (!dragStart) return;
    dragStart = null;
    if (state.roi && (state.roi.width < 16 || state.roi.height < 16)) state.roi = null;
    state.preview = [];
    drawSetup();
  });
  window.addEventListener("resize", () => drawSetup());
}

function applyCalibration() {
  const mm = Number($("calib-mm").value);
  if (!(mm > 0) || state.calib.length < 2) return;
  const [a, b] = state.calib;
  const pxPerMm = Math.hypot(a.x - b.x, a.y - b.y) / mm;
  state.params.calibration.px_per_mm = Number(pxPerMm.toPrecision(5));
  fillForm();
  $("tool-hint").textContent = `Scale set to ${fmt(pxPerMm, 4)} px/mm.`;
}

async function loadSetupFrame(index) {
  state.frameIndex = index;
  $("frame-label").textContent = index;
  const image = new Image();
  image.src = api(`videos/${state.video.id}/frame?index=${index}&max_width=1600`);
  await image.decode().catch(() => null);
  state.frameImage = image;
  state.preview = [];
  $("test-result").textContent = "";
  drawSetup();
}

function drawSetup() {
  const canvas = $("setup-canvas");
  const image = state.frameImage;
  if (!image || !state.video) return;
  const width = canvas.parentElement.clientWidth || 640;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round((width * state.video.height / state.video.width) * ratio);
  const ctx = canvas.getContext("2d");
  const s = canvas.width / state.video.width;
  ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
  const lw = Math.max(1.5, ratio * 1.5);
  if (state.roi) {
    const r = state.roi;
    ctx.fillStyle = "rgba(0,0,0,0.45)";
    ctx.beginPath();
    ctx.rect(0, 0, canvas.width, canvas.height);
    ctx.rect(r.x * s, r.y * s, r.width * s, r.height * s);
    ctx.fill("evenodd");
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = lw;
    ctx.strokeRect(r.x * s, r.y * s, r.width * s, r.height * s);
  }
  const roi = state.roi || { x: 0, y: 0, width: state.video.width, height: state.video.height };
  const lineY = state.lineY ?? roi.y + roi.height / 2;
  ctx.setLineDash([8 * ratio, 6 * ratio]);
  ctx.strokeStyle = "#ffd60a";
  ctx.lineWidth = lw;
  ctx.beginPath();
  ctx.moveTo(roi.x * s, lineY * s);
  ctx.lineTo((roi.x + roi.width) * s, lineY * s);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.font = `${12 * ratio}px system-ui, sans-serif`;
  ctx.fillStyle = "#ffd60a";
  ctx.fillText("counting line", roi.x * s + 6 * ratio, lineY * s - 6 * ratio);

  ctx.strokeStyle = "#3dff8f";
  ctx.lineWidth = Math.max(1, ratio);
  state.preview.forEach(([cx, cy, w, h], i) => {
    const outline = state.previewOutlines?.[i];
    ctx.beginPath();
    if (outline) {
      outline.forEach(([x, y], k) => (k ? ctx.lineTo(x * s, y * s) : ctx.moveTo(x * s, y * s)));
      ctx.closePath();
    } else {
      ctx.ellipse(cx * s, cy * s, Math.max(1.5, (w / 2) * s), Math.max(1.5, (h / 2) * s), 0, 0, Math.PI * 2);
    }
    ctx.stroke();
  });
  if (state.calib.length) {
    ctx.strokeStyle = "#ff4fd8";
    ctx.fillStyle = "#ff4fd8";
    ctx.lineWidth = lw;
    ctx.beginPath();
    state.calib.forEach((p, i) => (i ? ctx.lineTo(p.x * s, p.y * s) : ctx.moveTo(p.x * s, p.y * s)));
    ctx.stroke();
    state.calib.forEach((p) => { ctx.beginPath(); ctx.arc(p.x * s, p.y * s, 4 * ratio, 0, Math.PI * 2); ctx.fill(); });
  }
}

async function testDetection() {
  $("test-detect").disabled = true;
  $("test-result").textContent = "Detecting…";
  $("test-result").classList.remove("error");
  try {
    const out = await postJSON(`videos/${state.video.id}/preview`, { frame: state.frameIndex, params: currentParams() });
    state.preview = out.detections;
    state.previewOutlines = out.outlines;
    const d = out.median_diameter_px ? `, median ${fmt(out.median_diameter_px)} px` : "";
    $("test-result").textContent = `${out.count} bubbles${d} · ${fmt(out.inference_ms)} ms`;
    drawSetup();
  } catch (err) {
    $("test-result").textContent = err.message;
    $("test-result").classList.add("error");
  } finally {
    $("test-detect").disabled = false;
  }
}

// --------------------------------------------------------------- analysis
async function runAnalysis() {
  $("run").disabled = true;
  try {
    const job = await postJSON("jobs", { video_id: state.video.id, params: currentParams() });
    state.jobId = job.id;
    $("step-progress").classList.remove("hidden");
    $("results").classList.add("hidden");
    $("progress-text").classList.remove("error");
    $("step-progress").scrollIntoView({ behavior: "smooth", block: "center" });
    poll();
  } catch (err) {
    alert(err.message);
    $("run").disabled = false;
  }
}

async function poll() {
  let status;
  try {
    status = await request(`jobs/${state.jobId}`);
  } catch (err) {
    $("progress-text").textContent = err.message;
    return;
  }
  $("progress-bar").style.width = `${Math.round(status.progress * 100)}%`;
  $("progress-text").textContent = `${status.stage} · ${Math.round(status.progress * 100)}%`;
  if (status.state === "done") {
    $("run").disabled = false;
    $("step-progress").classList.add("hidden");
    await loadResults();
    $("results").scrollIntoView({ behavior: "smooth", block: "start" });
  } else if (status.state === "failed" || status.state === "cancelled") {
    $("run").disabled = false;
    $("progress-text").textContent = status.state === "failed" ? `Failed: ${status.error}` : "Cancelled";
    $("progress-text").classList.add("error");
  } else {
    setTimeout(poll, 600);
  }
}
$("cancel").addEventListener("click", () => state.jobId && request(`jobs/${state.jobId}/cancel`, { method: "POST" }));

async function openJob(jobId, videoId) {
  state.jobId = jobId;
  try {
    const video = await request(`videos/${videoId}`);
    const result = await request(`jobs/${jobId}/result`);
    state.params = clone(result.params);
    await setVideo(video);
  } catch { /* video deleted: results alone */ }
  await loadResults();
  $("results").scrollIntoView({ behavior: "smooth", block: "start" });
}

async function loadResults() {
  state.result = await request(`jobs/${state.jobId}/result`);
  state.frames = await request(`jobs/${state.jobId}/frames`);
  $("results").classList.remove("hidden");
  renderResults();
  const slider = $("viewer-slider");
  slider.max = Math.max(0, state.frames.steps.length - 1);
  slider.value = 0;
  showFrame(0);
  $("map-img").src = api(`jobs/${state.jobId}/trajectories.jpg?v=${Date.now()}`);
  showExport(await request(`jobs/${state.jobId}/video`));
}

function renderResults() {
  const r = state.result;
  const u = r.units;
  $("results-meta").textContent = `· ${r.summary.frames_processed} frames · ${fmt(r.summary.duration_s)} s · ${r.detector.backend}`;
  $("results-units").textContent = u.calibrated
    ? `Lengths in mm, velocities in mm/s (scale ${fmt(r.params.calibration.px_per_mm, 4)} px/mm, ${fmt(r.summary.effective_fps)} analysed frames per second).`
    : "No scale set: lengths are in pixels. Set a scale (px/mm) below to get mm, mm/s, gas flux and the physics.";
  renderKpis();
  renderCharts();
  renderSites();
  renderTracks();
  fillRecompute();
  const base = api(`jobs/${state.jobId}/export`);
  $("downloads").innerHTML = [
    ["tracks.csv", "Bubbles (CSV)"],
    ["detections.csv", "Detections (CSV)"],
    ["result.json", "Full result (JSON)"],
    ["yolo_dataset.zip", "YOLO training set"],
  ].map(([name, label]) => `<a class="button" href="${base}/${name}" download>${label}</a>`).join("");
}

// ------------------------------------------------------------------- KPIs
function tile(label, value, unit, note, tag) {
  const off = value === null || value === undefined;
  return `<div class="kpi${off ? " off" : ""}"><div class="label">${label}${tag ? `<span class="tag">${tag}</span>` : ""}</div>
    <div class="value">${off ? (note || "–") : `${fmt(value)}<span class="unit">${unit || ""}</span>`}</div>
    ${off ? "" : note ? `<div class="note">${note}</div>` : ""}</div>`;
}

function renderKpis() {
  const r = state.result;
  const s = r.summary;
  const u = r.units;
  const L = u.length;
  const V = u.velocity;
  const cal = u.calibrated;
  const needScale = "Set a scale to compute";
  const sites = r.sites;
  const meanSiteHz = sites.length ? sites.reduce((a, b) => a + (b.frequency_hz || 0), 0) / sites.length : null;
  const p = r.physics || {};
  const pl = s.velocity_size_power_law;
  const sections = [
    ["Count & activity", [
      tile("Bubbles counted", s.unique_bubbles, "", `${s.moving_bubbles} moving · ${s.attached_bubbles} attached`),
      tile("New bubbles", s.production_rate_hz, "/s", `${s.new_bubbles} appeared during the clip`),
      tile("Line crossings", s.crossing_rate_hz, "/s", `${s.line_crossings} bubbles crossed upwards`),
      tile("In view", s.count_per_frame.mean, "per frame", `max ${fmt(s.count_per_frame.max)}`),
      tile("Nucleation sites", s.nucleation_sites, "", meanSiteHz ? `mean ${fmt(meanSiteHz)} Hz per site` : "none with ≥ 3 bubbles"),
      tile("Activity trend", s.activity_trend_pct_per_min, "%/min", s.activity_trend_pct_per_min === null ? "needs a clip of 20 s or more" : "change of the crossing rate"),
    ]],
    ["Gas release", [
      tile("Gas flux", s.gas_flux_ml_min, "mL/min", cal ? "volume of the bubbles crossing the line" : needScale),
      tile("CO₂ released", s.co2_mg_min, "mg/min", cal ? `at ${fmt(r.params.liquid.temperature_c)} °C, ${fmt(r.params.liquid.pressure_kpa)} kPa` : needScale),
      tile("Sugar fermented", s.sugar_equivalent_mg_min, "mg/min", cal ? "glucose equivalent of the CO₂" : needScale, "estimate"),
      tile("Void fraction", s.void_fraction.mean !== null ? s.void_fraction.mean * 100 : null, "%", "projected bubble area / region"),
      tile("Number density", s.number_density_per_cm2, "/cm²", cal ? "bubbles in view per area" : needScale),
    ]],
    ["Size & shape", [
      tile("Sauter diameter d₃₂", s.diameter.d32_sauter, L, `median ${fmt(s.diameter.median)} ${L}`),
      tile("Diameter p10 – p90", s.diameter.p10 === null ? null : `${fmt(s.diameter.p10)}–${fmt(s.diameter.p90)}`, L, `min ${fmt(s.diameter.min)} · max ${fmt(s.diameter.max)} ${L}`),
      tile("Bubble volume", s.volume.median, `${L}³`, "median, as ellipsoid"),
      tile("Aspect ratio", s.aspect_ratio.median, "", "width / height (1 = sphere)"),
      tile("Growth while rising", s.growth_rate.median, `${L}/s`, "median diameter change"),
    ]],
    ["Motion", [
      tile("Rise velocity", s.rise_velocity.mean, V, `median ${fmt(s.rise_velocity.median)} · p90 ${fmt(s.rise_velocity.p90)}`),
      tile("Acceleration", s.rise_acceleration.median, u.acceleration, "median, upward"),
      tile("Lateral drift", s.horizontal_velocity.mean, V, "mean horizontal velocity"),
      tile("Path straightness", s.straightness.median, "", "net / travelled distance"),
      tile("Wobble", s.wobble_hz.median, "Hz", s.wobble_amplitude.median !== null ? `amplitude ${fmt(s.wobble_amplitude.median)} ${L}` : ""),
      tile("Residence time", s.residence_time_s.median, "s", "median time in the region"),
      tile("Velocity ∝ dᵇ", pl ? pl.b : null, "", pl ? `v = ${fmt(pl.a)}·d^${fmt(pl.b)}, R² ${fmt(pl.r2)}` : "needs ≥ 5 bubbles of varied size"),
    ]],
  ];
  if (cal) {
    const regimes = p.regimes ? Object.entries(p.regimes).map(([k, v]) => `${k} ${v}`).join(", ") : "";
    sections.push(["Hydrodynamics", [
      tile("Reynolds number", p.reynolds?.median, "", "median ρvd/μ"),
      tile("Eötvös number", p.eotvos?.median, "", regimes),
      tile("Drag coefficient", p.drag_coefficient?.median, "", "median, from the force balance"),
      tile("Measured / model velocity", p.velocity_ratio?.median, "", "1 = Tomiyama contaminated model"),
      tile("Effective viscosity", p.effective_viscosity_mpa_s, "mPa·s", p.effective_viscosity_mpa_s ? `input ${fmt(r.params.liquid.viscosity_mpa_s)} mPa·s` : "needs small, viscous-regime bubbles", "experimental"),
    ]]);
  }
  $("kpis").innerHTML = sections.map(([title, tiles]) =>
    `<div class="kpi-section"><h3>${title}</h3><div class="kpis">${tiles.join("")}</div></div>`).join("");
}

// ----------------------------------------------------------------- charts
function chartTheme() {
  return {
    ink: css("--ink-2"), grid: css("--grid"), axis: css("--axis"), surface: css("--surface"),
    s1: css("--series-1"), s2: css("--series-2"), s3: css("--series-3"),
  };
}

function baseOptions(t, xTitle, yTitle, extra = {}) {
  const axis = (title) => ({
    title: { display: !!title, text: title, color: t.ink, font: { size: 11 } },
    ticks: { color: t.ink, font: { size: 11 }, maxTicksLimit: 7, includeBounds: false },
    grid: { color: t.grid, lineWidth: 1, drawTicks: false },
    border: { color: t.axis },
  });
  return {
    responsive: true, maintainAspectRatio: false, animation: false,
    interaction: { mode: "nearest", intersect: false },
    plugins: {
      legend: { display: false, labels: { color: t.ink, boxWidth: 12, boxHeight: 2, font: { size: 11 } } },
      tooltip: { backgroundColor: "rgba(25,25,25,0.92)", padding: 8, displayColors: true },
    },
    scales: { x: { type: "linear", ...axis(xTitle) }, y: { beginAtZero: true, ...axis(yTitle) } },
    ...extra,
  };
}

function makeChart(id, config) {
  state.charts[id]?.destroy();
  if (!window.Chart) {
    $(id).parentElement.innerHTML = '<p class="muted small">Charts could not load. The tables and downloads hold the data.</p>';
    return;
  }
  state.charts[id] = new Chart($(id), config);
}

function lineSeries(points, color, label) {
  return { label, data: points, borderColor: color, backgroundColor: color, borderWidth: 2, pointRadius: 0, pointHoverRadius: 4, tension: 0, spanGaps: true };
}

function histogram(id, hist, t, xTitle) {
  const data = hist.counts.map((c, i) => ({ x: (hist.edges[i] + hist.edges[i + 1]) / 2, y: c, lo: hist.edges[i], hi: hist.edges[i + 1] }));
  makeChart(id, {
    type: "bar",
    data: { datasets: [{ data, backgroundColor: t.s1, borderRadius: { topLeft: 4, topRight: 4 }, borderSkipped: "bottom", barPercentage: 0.92, categoryPercentage: 1, maxBarThickness: 24 }] },
    options: baseOptions(t, xTitle, "bubbles", {
      plugins: { legend: { display: false }, tooltip: { callbacks: { title: (items) => `${fmt(items[0].raw.lo)} – ${fmt(items[0].raw.hi)}`, label: (item) => `${item.raw.y} bubbles` } } },
    }),
  });
  const chart = state.charts[id];
  if (chart && data.length) {
    chart.options.scales.x.min = hist.edges[0];
    chart.options.scales.x.max = hist.edges.at(-1);
    chart.update();
  }
}

function renderCharts() {
  const r = state.result;
  const t = chartTheme();
  const L = r.units.length;
  const V = r.units.velocity;
  renderTimeChart();
  renderActivityChart();
  histogram("c-size", r.histograms.diameter, t, `diameter (${L})`);
  $("c-size-desc").textContent = `Moving bubbles per diameter class (${L})`;
  histogram("c-vel", r.histograms.rise_velocity, t, `rise velocity (${V})`);
  $("c-vel-desc").textContent = `Moving bubbles per rise-velocity class (${V})`;

  const dots = r.tracks.filter((m) => !m.stationary).map((m) => ({ x: m.d, y: m.rise_velocity, id: m.id }));
  const datasets = [{ label: "Measured bubbles", type: "scatter", data: dots, backgroundColor: t.s1, borderColor: t.surface, borderWidth: 2, pointRadius: 4, pointHoverRadius: 6 }];
  if (r.model_curve) {
    const curve = (key) => r.model_curve.d.map((d, i) => ({ x: d, y: r.model_curve[key][i] }));
    datasets.push({ ...lineSeries(curve("contaminated"), t.s2, "Model: contaminated liquid"), type: "line" });
    datasets.push({ ...lineSeries(curve("pure"), t.s3, "Model: pure liquid"), type: "line" });
  }
  makeChart("c-scatter", {
    type: "scatter",
    data: { datasets },
    options: baseOptions(t, `diameter (${L})`, `rise velocity (${V})`, {
      plugins: {
        legend: { display: datasets.length > 1, position: "bottom", labels: { color: t.ink, boxWidth: 12, font: { size: 11 }, usePointStyle: true } },
        tooltip: { callbacks: { label: (item) => item.raw.id ? `bubble ${item.raw.id}: ${fmt(item.raw.x)} ${L}, ${fmt(item.raw.y)} ${V}` : `${item.dataset.label}: ${fmt(item.raw.y)} ${V}` } },
      },
    }),
  });
  $("c-scatter-desc").textContent = r.model_curve
    ? "One dot per bubble, with the Tomiyama terminal velocity for the liquid set below"
    : "One dot per bubble. Set a scale to compare with the terminal-velocity models";
  renderProfileChart();
}

function renderTimeChart() {
  const r = state.result;
  const t = chartTheme();
  const metric = $("c-time-metric").value;
  const titles = { tracked: ["Bubbles in view", "Tracked bubbles per frame"], void: ["Void fraction", "Projected bubble area as % of the region"], detections: ["Raw detections", "Detector output per frame, before tracking"] };
  const key = { tracked: "tracked", void: "void_fraction", detections: "detections" }[metric];
  const scale = metric === "void" ? 100 : 1;
  const points = r.series.t.map((x, i) => ({ x, y: r.series[key][i] * scale }));
  $("c-time-title").textContent = titles[metric][0];
  $("c-time-desc").textContent = titles[metric][1];
  makeChart("c-time", { type: "line", data: { datasets: [lineSeries(points, t.s1, titles[metric][0])] }, options: baseOptions(t, "time (s)", metric === "void" ? "%" : "bubbles") });
}

function renderActivityChart() {
  const r = state.result;
  const t = chartTheme();
  const select = $("c-activity-metric");
  const fluxOption = select.querySelector('[value="gas_flux_ml_min"]');
  fluxOption.disabled = !r.timeline.gas_flux_ml_min;
  if (fluxOption.disabled && select.value === "gas_flux_ml_min") select.value = "crossings_per_s";
  const metric = select.value;
  const labels = {
    crossings_per_s: ["Line crossings", "bubbles/s"],
    births_per_s: ["New bubbles", "bubbles/s"],
    gas_flux_ml_min: ["Gas flux", "mL/min"],
    mean_rise_velocity: ["Mean rise velocity", r.units.velocity],
    mean_count: ["Bubbles in view", "bubbles"],
  }[metric];
  const tl = r.timeline;
  const data = tl.t.map((x, i) => ({ x, y: tl[metric][i] }));
  $("c-activity-title").textContent = labels[0];
  $("c-activity-desc").textContent = `${labels[1]} in ${fmt(tl.bin_s)} s bins`;
  makeChart("c-activity", {
    type: "bar",
    data: { datasets: [{ label: labels[0], data, backgroundColor: t.s1, borderRadius: { topLeft: 4, topRight: 4 }, borderSkipped: "bottom", barPercentage: 0.85, categoryPercentage: 1, maxBarThickness: 24 }] },
    options: baseOptions(t, "time (s)", labels[1], { plugins: { legend: { display: false }, tooltip: { callbacks: { label: (item) => `${fmt(item.raw.y)} ${labels[1]}` } } } }),
  });
  const chart = state.charts["c-activity"];
  if (chart) { chart.options.scales.x.min = 0; chart.options.scales.x.max = tl.t.length * tl.bin_s; chart.update(); }
}

function renderProfileChart() {
  const r = state.result;
  const t = chartTheme();
  if (!r.profile) return makeChart("c-profile", { type: "line", data: { datasets: [] }, options: baseOptions(t, "", "") });
  const metric = $("c-profile-metric").value;
  const unit = metric === "diameter" ? r.units.length : r.units.velocity;
  const points = r.profile.height.map((h, i) => ({ x: h, y: r.profile[metric][i], n: r.profile.n[i] }));
  $("c-profile-title").textContent = metric === "diameter" ? "Diameter along the height" : "Rise velocity along the height";
  makeChart("c-profile", {
    type: "line",
    data: { datasets: [{ ...lineSeries(points, t.s1, metric), pointRadius: 4, pointBackgroundColor: t.s1, pointBorderColor: t.surface, pointBorderWidth: 2 }] },
    options: baseOptions(t, `height above region bottom (${r.units.length})`, unit, { plugins: { legend: { display: false }, tooltip: { callbacks: { label: (item) => `${fmt(item.raw.y)} ${unit} (${item.raw.n} observations)` } } } }),
  });
}
$("c-time-metric").addEventListener("change", renderTimeChart);
$("c-activity-metric").addEventListener("change", renderActivityChart);
$("c-profile-metric").addEventListener("change", renderProfileChart);

// ----------------------------------------------------------------- tables
function renderSites() {
  const r = state.result;
  const L = r.units.length;
  const rows = r.sites.map((s) => `<tr><td>S${s.id}</td><td>${fmt(s.x, 4)}, ${fmt(s.y, 4)}</td><td>${fmt(s.height)}</td><td>${s.bubbles}</td><td>${fmt(s.frequency_hz)}</td><td>${fmt(s.interval_cv)}</td><td>${fmt(s.mean_d)}</td></tr>`);
  $("sites-table").innerHTML = `<thead><tr><th>Site</th><th>x, y (px)</th><th>Height (${L})</th><th>Bubbles</th><th>Rate (Hz)</th><th>Interval CV</th><th>Mean d (${L})</th></tr></thead>
    <tbody>${rows.join("") || '<tr><td colspan="7" class="text muted">No site emitted 3 or more bubbles.</td></tr>'}</tbody>`;
}

const TRACK_COLUMNS = [
  ["id", "#"], ["t_start", "Start (s)"], ["duration_s", "Duration (s)"], ["d", "d"], ["aspect_ratio", "Aspect"],
  ["rise_velocity", "Rise v"], ["speed", "Speed"], ["rise_acceleration", "Accel."], ["growth_rate", "Growth"],
  ["wobble_amplitude", "Wobble"], ["wobble_hz", "Wobble Hz"], ["straightness", "Straight."], ["reynolds", "Re"],
  ["origin", "Origin", true], ["fate", "Fate", true],
];

function renderTracks() {
  const r = state.result;
  const { key, dir } = state.trackSort;
  const tracks = [...r.tracks].sort((a, b) => {
    const va = a[key] ?? -Infinity;
    const vb = b[key] ?? -Infinity;
    return (va > vb ? 1 : va < vb ? -1 : 0) * dir;
  });
  const limit = state.showAllTracks ? tracks.length : 300;
  const L = r.units.length;
  const V = r.units.velocity;
  const units = { d: L, rise_velocity: V, speed: V, rise_acceleration: r.units.acceleration, growth_rate: `${L}/s`, wobble_amplitude: L };
  const head = TRACK_COLUMNS.map(([k, label, text]) =>
    `<th data-key="${k}" class="${text ? "text" : ""}">${label}${units[k] ? ` (${units[k]})` : ""}${k === key ? (dir > 0 ? " ▲" : " ▼") : ""}</th>`).join("");
  const body = tracks.slice(0, limit).map((m) =>
    `<tr>${TRACK_COLUMNS.map(([k, , text]) => `<td class="${text ? "text" : ""}">${text ? escapeHtml(String(m[k]).replace(/_/g, " ")) : fmt(m[k])}</td>`).join("")}</tr>`).join("");
  $("tracks-table").innerHTML = `<thead><tr>${head}</tr></thead><tbody>${body}</tbody>`;
  $("tracks-count").textContent = `${tracks.length} bubbles`;
  $("tracks-more").classList.toggle("hidden", tracks.length <= limit);
  $("tracks-table").querySelectorAll("th").forEach((th) => th.addEventListener("click", () => {
    const k = th.dataset.key;
    state.trackSort = { key: k, dir: state.trackSort.key === k ? -state.trackSort.dir : 1 };
    renderTracks();
  }));
}
$("tracks-more").addEventListener("click", () => { state.showAllTracks = true; renderTracks(); });

// -------------------------------------------------------------- recompute
function fillRecompute() {
  const params = state.result.params;
  document.querySelectorAll("[data-re]").forEach((el) => { el.value = getPath(params, el.dataset.re) ?? ""; });
}
$("recompute").addEventListener("click", async () => {
  const params = clone(state.result.params);
  document.querySelectorAll("[data-re]").forEach((el) => setPath(params, el.dataset.re, el.value === "" ? null : Number(el.value)));
  $("recompute").disabled = true;
  $("re-status").textContent = "Recomputing…";
  $("re-status").classList.remove("error");
  try {
    state.result = await postJSON(`jobs/${state.jobId}/reanalyze`, params);
    state.frames = await request(`jobs/${state.jobId}/frames`);
    renderResults();
    showFrame(+$("viewer-slider").value);
    $("map-img").src = api(`jobs/${state.jobId}/trajectories.jpg?v=${Date.now()}`);
    showExport(await request(`jobs/${state.jobId}/video`));
    $("re-status").textContent = "Updated.";
  } catch (err) {
    $("re-status").textContent = err.message;
    $("re-status").classList.add("error");
  } finally {
    $("recompute").disabled = false;
  }
});

// ----------------------------------------------------------------- viewer
function viewOptions() {
  return {
    outline: $("opt-outline").value,
    trail: $("opt-trails").checked ? 20 : 0,
    labels: $("opt-labels").checked,
    untracked: $("opt-untracked").checked,
  };
}

function frameUrl(position) {
  const step = state.frames.steps[position];
  const query = new URLSearchParams({ ...viewOptions(), v: state.result.summary.unique_bubbles });
  return api(`jobs/${state.jobId}/frames/${step}.jpg?${query}`);
}

function showFrame(position) {
  if (!state.frames || !state.frames.steps.length) return;
  position = Math.min(Math.max(position, 0), state.frames.steps.length - 1);
  $("viewer-img").src = frameUrl(position);
  $("viewer-time").textContent = `t = ${fmt(state.frames.times[position], 4)} s · frame ${state.frames.frame_index[position]}`;
}

function bindViewer() {
  $("viewer-slider").addEventListener("input", () => showFrame(+$("viewer-slider").value));
  ["opt-outline", "opt-trails", "opt-labels", "opt-untracked"].forEach((id) => $(id).addEventListener("change", () => showFrame(+$("viewer-slider").value)));
  $("export-video").addEventListener("click", startExport);
  $("export-cancel").addEventListener("click", () => request(`jobs/${state.jobId}/video/cancel`, { method: "POST" }));
  $("play").addEventListener("click", () => {
    state.playing = !state.playing;
    $("play").textContent = state.playing ? "❚❚" : "▶";
    if (state.playing) playNext();
  });
  document.querySelectorAll("[data-view]").forEach((button) => button.addEventListener("click", () => {
    document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("active", b === button));
    $("viewer-tracked").classList.toggle("hidden", button.dataset.view !== "tracked");
    $("viewer-map").classList.toggle("hidden", button.dataset.view !== "map");
  }));
}

async function playNext() {
  if (!state.playing || !state.frames) return;
  const slider = $("viewer-slider");
  let position = +slider.value + 1;
  if (position >= state.frames.steps.length) position = 0;
  const image = new Image();
  image.src = frameUrl(position);
  const started = performance.now();
  await image.decode().catch(() => null);
  if (!state.playing) return;
  slider.value = position;
  $("viewer-img").src = image.src;
  $("viewer-time").textContent = `t = ${fmt(state.frames.times[position], 4)} s · frame ${state.frames.frame_index[position]}`;
  setTimeout(playNext, Math.max(0, 66 - (performance.now() - started)));
}

// ------------------------------------------------------------ video export
const megabytes = (bytes) => `${(bytes / 1048576).toFixed(bytes < 10485760 ? 1 : 0)} MB`;

async function startExport() {
  const width = $("export-width").value;
  const options = {
    ...viewOptions(),
    hud: $("export-hud").checked,
    guides: $("export-guides").checked,
    max_width: width ? Number(width) : null,
  };
  try {
    showExport(await postJSON(`jobs/${state.jobId}/video`, options));
  } catch (err) {
    $("export-status").textContent = err.message;
    $("export-status").classList.add("error");
  }
}

function showExport(status) {
  const running = status.state === "queued" || status.state === "running";
  const done = status.state === "done";
  $("export-video").disabled = running;
  $("export-cancel").classList.toggle("hidden", !running);
  $("export-download").classList.toggle("hidden", !done);
  $("export-status").classList.toggle("error", status.state === "failed");
  const player = $("export-player");
  if (running) {
    $("export-status").textContent = `Rendering… ${Math.round(status.progress * 100)}%`;
    clearTimeout(state.exportTimer);
    const jobId = state.jobId;
    state.exportTimer = setTimeout(async () => {
      if (jobId === state.jobId) showExport(await request(`jobs/${jobId}/video`));
    }, 700);
  } else if (done) {
    const url = api(`jobs/${state.jobId}/video/file`);
    $("export-status").textContent = `${status.width}×${status.height}, ${status.frames} frames at ${fmt(status.fps)} fps, ${status.codec}, ${megabytes(status.size_bytes)}`;
    $("export-download").href = `${url}?download=true`;
    $("export-download").textContent = `Download ${status.file.split(".").pop().toUpperCase()}`;
    const src = `${url}?v=${status.finished_at}`;
    if (status.browser_playable && player.dataset.src !== src) {
      player.dataset.src = src;
      player.src = src;
    }
    player.classList.toggle("hidden", !status.browser_playable);
  } else {
    $("export-status").textContent = status.state === "failed" ? `Export failed: ${status.error}` : status.state === "cancelled" ? "Export cancelled" : "";
    player.classList.add("hidden");
    player.removeAttribute("src");
    delete player.dataset.src;
  }
}

// --------------------------------------------------------- training sets
function trainingOptions() {
  const number = (id) => Number($(id).value);
  return {
    images: number("ts-images"),
    width: number("ts-width"),
    height: number("ts-height"),
    min_diameter_px: number("ts-min"),
    max_diameter_px: number("ts-max"),
    density: $("ts-density").value,
    empty_fraction: number("ts-empty") / 100,
    val_fraction: number("ts-val") / 100,
    frames_per_scene: number("ts-per-scene"),
    seed: number("ts-seed"),
  };
}

$("ts-generate").addEventListener("click", async () => {
  try {
    showTraining(await postJSON("training-sets", trainingOptions()));
  } catch (err) {
    $("ts-status").textContent = err.message;
    $("ts-status").classList.add("error");
  }
});
$("ts-cancel").addEventListener("click", () => state.trainingId && request(`training-sets/${state.trainingId}/cancel`, { method: "POST" }));

function showTraining(status) {
  state.trainingId = status.id;
  const running = status.state === "queued" || status.state === "running";
  const done = status.state === "done";
  $("ts-generate").disabled = running;
  $("ts-cancel").classList.toggle("hidden", !running);
  $("ts-download").classList.toggle("hidden", !done);
  $("ts-status").classList.toggle("error", status.state === "failed");
  if (running) {
    $("ts-status").textContent = `Generating… ${Math.round(status.progress * 100)}%`;
    $("ts-previews").replaceChildren();
    setTimeout(async () => showTraining(await request(`training-sets/${status.id}`)), 700);
  } else if (done) {
    $("ts-status").textContent = `${status.images} images (${status.train} train / ${status.val} validation), ${status.boxes} bubbles, ${status.empty} empty · ${megabytes(status.size_bytes)}`;
    $("ts-download").href = api(`training-sets/${status.id}/file`);
    $("ts-previews").replaceChildren(
      ...Array.from({ length: status.previews }, (_, i) => {
        const img = document.createElement("img");
        img.src = api(`training-sets/${status.id}/previews/${i}.jpg`);
        img.alt = `Synthetic training image ${i + 1} with its labels`;
        img.loading = "lazy";
        return img;
      }),
    );
  } else {
    $("ts-status").textContent = status.state === "failed" ? `Failed: ${status.error}` : "Cancelled";
  }
}

init().catch((err) => setVideoStatus(`Cannot start: ${err.message}`, true));
