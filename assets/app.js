"use strict";
/* PolypScope: real-time polyp segmentation in the browser (ONNX Runtime Web + WebGPU). */

const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
ort.env.wasm.wasmPaths = ORT_DIST;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const S = 256;                     // network input size
const N = S * S;
const MODELS = { gpu: ["models/kc_s42_fp16.onnx", "models/kc_s1_fp16.onnx", "models/kc_s2_fp16.onnx"], cpu: "models/kc_s42_int8.onnx" };
const CASES = Array.from({ length: 9 }, (_, i) => ({ name: `Case ${i + 1}`, src: `videos/case${i + 1}.mp4`, thumb: `samples/thumbs/case${i + 1}.jpg` }));
const SAMPLES = [1, 2, 3, 4, 5].map(i => `samples/case${i}.jpg`);
const $ = id => document.getElementById(id);

/* ------------------------------------------------------------------ engine */
const engine = { backend: null, label: "", live: null, ensemble: null, ensembleLoading: null };

async function hasWebGPU() {
  try { return !!(navigator.gpu && await navigator.gpu.requestAdapter()); } catch { return false; }
}

async function fetchBuffer(url, onProgress) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const total = +r.headers.get("content-length") || 0;
  if (!r.body || !total) { const b = new Uint8Array(await r.arrayBuffer()); onProgress && onProgress(1); return b; }
  const reader = r.body.getReader(), chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    onProgress && onProgress(Math.min(1, got / total));
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

async function createSession(bytes, backend) {
  const s = await ort.InferenceSession.create(bytes, { executionProviders: [backend], graphOptimizationLevel: "all" });
  await runModel(s, new Float32Array(3 * N), 1);   // warm-up: compiles GPU kernels
  return s;
}

let runQueue = Promise.resolve();   // ONNX Runtime Web allows one run at a time across all sessions
function runModel(sess, data, n) {   // returns Float32Array of n*N probabilities
  const job = runQueue.then(async () => {
    const out = await sess.run({ image: new ort.Tensor("float32", data, [n, 3, S, S]) });
    return out.prob.data;
  });
  runQueue = job.catch(() => {});
  return job;
}

function setEngine(state, text) {
  const el = $("engine");
  el.className = "engine " + state;
  $("engineText").textContent = text;
}

async function initEngine() {
  const loadingText = $("loadingText"), bar = $("loadingBar");
  const gpu = await hasWebGPU();
  const tryLoad = async (backend, url, label) => {
    loadingText.textContent = `Downloading model (${label})…`;
    const bytes = await fetchBuffer(url, p => { bar.style.width = `${Math.round(p * 100)}%`; });
    loadingText.textContent = backend === "webgpu" ? "Compiling GPU kernels…" : "Preparing CPU inference…";
    return createSession(bytes, backend);
  };
  try {
    if (gpu) {
      try {
        engine.live = await tryLoad("webgpu", MODELS.gpu[0], "56 MB");
        engine.backend = "webgpu"; engine.label = "WebGPU · fp16";
      } catch (e) { console.warn("WebGPU failed, falling back to CPU", e); }
    }
    if (!engine.live) {
      engine.live = await tryLoad("wasm", MODELS.cpu, "29 MB");
      engine.backend = "wasm"; engine.label = "CPU (WASM) · int8";
    }
    setEngine(engine.backend === "webgpu" ? "ok" : "slow", engine.label);
    $("aboutEngine").textContent = engine.backend === "webgpu"
      ? "Running on your GPU via WebGPU, with a half-precision (fp16) copy of the model that matches the original's test Dice to within 0.0001."
      : "WebGPU is not available in this browser, so the model runs on the CPU (WebAssembly) using an 8-bit compressed copy. It works, but is slower and slightly less accurate. Use a recent Chrome or Edge for the full experience.";
    if (engine.backend !== "webgpu") {
      const opt = $("upMode").querySelector('option[value="ensemble"]');
      opt.disabled = true; opt.textContent += " (needs WebGPU)"; $("upMode").value = "single";
    }
    $("loading").classList.add("hide");
    if (up.img && !up.prob) analyzeImage();
  } catch (e) {
    console.error(e);
    setEngine("err", "Model failed to load");
    loadingText.textContent = "Could not load the model: " + e.message;
    document.querySelector("#loading .spinner").style.display = "none";
  }
}

async function ensureEnsemble(onProgress) {
  if (engine.ensemble) return engine.ensemble;
  if (!engine.ensembleLoading) {
    engine.ensembleLoading = (async () => {
      const extra = [];
      for (let k = 1; k < MODELS.gpu.length; k++) {
        const bytes = await fetchBuffer(MODELS.gpu[k], p => onProgress && onProgress((k - 1 + p) / (MODELS.gpu.length - 1)));
        extra.push(await createSession(bytes, "webgpu"));
      }
      engine.ensemble = [engine.live, ...extra];
      return engine.ensemble;
    })();
  }
  return engine.ensembleLoading;
}

/* ------------------------------------------------------------------ image helpers */
function toTensor(rgba, out = new Float32Array(3 * N), offset = 0) {
  for (let i = 0, j = 0; i < N; i++, j += 4) {
    out[offset + i] = rgba[j] / 255;
    out[offset + N + i] = rgba[j + 1] / 255;
    out[offset + 2 * N + i] = rgba[j + 2] / 255;
  }
  return out;
}

const lab = new Int32Array(N), stack = new Int32Array(N);
function components(p, thr) {
  lab.fill(0);
  const comps = [];
  let id = 0;
  for (let i = 0; i < N; i++) {
    if (p[i] <= thr || lab[i]) continue;
    id++;
    let sp = 0, area = 0, sum = 0, mx = 0, x0 = S, y0 = S, x1 = 0, y1 = 0;
    stack[sp++] = i; lab[i] = id;
    while (sp) {
      const j = stack[--sp], x = j % S, y = (j / S) | 0, v = p[j];
      area++; sum += v; if (v > mx) mx = v;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      if (x > 0 && p[j - 1] > thr && !lab[j - 1]) { lab[j - 1] = id; stack[sp++] = j - 1; }
      if (x < S - 1 && p[j + 1] > thr && !lab[j + 1]) { lab[j + 1] = id; stack[sp++] = j + 1; }
      if (y > 0 && p[j - S] > thr && !lab[j - S]) { lab[j - S] = id; stack[sp++] = j - S; }
      if (y < S - 1 && p[j + S] > thr && !lab[j + S]) { lab[j + S] = id; stack[sp++] = j + S; }
    }
    comps.push({ area, mean: sum / area, max: mx, x0, y0, x1, y1 });
  }
  return comps;
}

function turbo(v) {   // compact approximation of the Turbo colormap
  const r = Math.max(0, Math.min(1, 0.13 + 4.6 * v - 4.9 * v * v + 1.2 * v * v * v));
  const g = Math.max(0, Math.min(1, 0.09 + 2.2 * v + 1.0 * v * v - 3.3 * v * v * v));
  const b = Math.max(0, Math.min(1, 0.35 + 3.3 * v - 9.0 * v * v + 5.6 * v * v * v));
  return [r * 255, g * 255, b * 255];
}

function paintOverlay(img, prob, w, h, thr, heat, edgeR = 1) {
  const d = img.data;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x, o = i * 4, v = prob[i];
      if (heat) {
        if (v < 0.1) { d[o + 3] = 0; continue; }
        const c = turbo(v); d[o] = c[0]; d[o + 1] = c[1]; d[o + 2] = c[2]; d[o + 3] = 60 + 150 * v;
      } else if (v > thr) {
        const edge = x < edgeR || y < edgeR || x >= w - edgeR || y >= h - edgeR ||
          prob[i - edgeR] <= thr || prob[i + edgeR] <= thr || prob[i - edgeR * w] <= thr || prob[i + edgeR * w] <= thr;
        d[o] = 25; d[o + 1] = 227; d[o + 2] = 177; d[o + 3] = edge ? 255 : 70;
      } else d[o + 3] = 0;
    }
  }
}

/* ------------------------------------------------------------------ live scope */
const video = $("video");
const disp = $("view"), dctx = disp.getContext("2d");
const W = disp.width, H = disp.height;
const mcan = document.createElement("canvas"); mcan.width = mcan.height = S;
const mctx = mcan.getContext("2d", { willReadFrequently: true });
const ocan = document.createElement("canvas"); ocan.width = ocan.height = S;
const octx = ocan.getContext("2d");
const oimg = octx.createImageData(S, S);

const view = { zoom: 1, rot: 0, px: 0, py: 0 };
const live = {
  active: true, caseIdx: 0, camera: null, busy: false, prob: new Float32Array(N), haveProb: false, comps: [],
  streak: 0, offStreak: 0, detected: false, marks: new Set(), fpsT: [], ms: 0, held: {}, reverse: false, advance: false,
  lastT: performance.now(), lastSeekReset: 0, gpPrev: [],
};

function srcInfo() {
  const src = live.camera ? live.camera : video;
  const sw = src.videoWidth, sh = src.videoHeight;
  if (!sw || !sh) return null;
  // crop to the display's 5:4 aspect (the HyperKvasir videos already are 5:4)
  const target = W / H;
  let cw = sw, ch = sh;
  if (sw / sh > target) cw = sh * target; else ch = sw / target;
  return { src, sx: (sw - cw) / 2, sy: (sh - ch) / 2, cw, ch };
}

function drawSource(ctx, w, h, info) {
  ctx.save();
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, w, h);
  ctx.translate(w / 2, h / 2); ctx.rotate(view.rot); ctx.scale(view.zoom, view.zoom);
  ctx.translate(view.px * w, view.py * h);
  ctx.drawImage(info.src, info.sx, info.sy, info.cw, info.ch, -w / 2, -h / 2, w, h);
  ctx.restore();
}

function loadCase(i) {
  live.caseIdx = i;
  live.marks.clear(); drawMarks();
  resetSmoothing();
  video.src = CASES[i].src;
  video.loop = true;
  video.playbackRate = +$("speed").value;
  video.play().catch(() => {});
  document.querySelectorAll(".cases button").forEach((b, k) => b.classList.toggle("active", k === i));
  $("hudCase").textContent = CASES[i].name.toUpperCase();
  updatePlayBtn();
}

function resetSmoothing() { live.haveProb = false; live.streak = 0; }

async function infer() {
  const info = srcInfo();
  if (!info || !engine.live) return;
  live.busy = true;
  const t0 = performance.now();
  try {
    drawSource(mctx, S, S, info);
    const p = await runModel(engine.live, toTensor(mctx.getImageData(0, 0, S, S).data), 1);
    const smooth = $("optSmooth").checked && live.haveProb;
    const a = 0.45;
    for (let i = 0; i < N; i++) live.prob[i] = smooth ? a * p[i] + (1 - a) * live.prob[i] : p[i];
    live.haveProb = true;
    analyze();
    paintOverlay(oimg, live.prob, S, S, +$("optThr").value, $("optHeat").checked);
    octx.putImageData(oimg, 0, 0);
    live.ms = performance.now() - t0;
    const now = performance.now();
    live.fpsT.push(now); while (live.fpsT.length && now - live.fpsT[0] > 1000) live.fpsT.shift();
  } catch (e) { console.error(e); }
  live.busy = false;
}

let audioCtx = null;
function beep() {
  try {
    audioCtx = audioCtx || new AudioContext();
    const o = audioCtx.createOscillator(), g = audioCtx.createGain();
    o.frequency.value = 880; g.gain.setValueAtTime(0.12, audioCtx.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.25);
    o.connect(g).connect(audioCtx.destination); o.start(); o.stop(audioCtx.currentTime + 0.26);
  } catch {}
}

function analyze() {
  const thr = +$("optThr").value;
  live.comps = components(live.prob, thr).filter(c => c.area >= 40);
  const area = live.comps.reduce((s, c) => s + c.area, 0) / N;
  const conf = live.comps.length ? Math.max(...live.comps.map(c => c.mean)) : 0;
  const confident = live.comps.some(c => c.max > 0.85 && c.area >= 80);
  if (confident) { live.streak++; live.offStreak = 0; } else { live.offStreak++; live.streak = 0; }
  const was = live.detected;
  if (live.streak >= 3) live.detected = true;
  if (live.offStreak >= 4) live.detected = false;
  if (live.detected && !was && $("optBeep").checked) beep();
  if (live.detected && !live.camera && video.duration) {
    const bin = Math.floor(video.currentTime * 4);
    if (!live.marks.has(bin)) { live.marks.add(bin); drawMarks(); }
  }
  $("alert").classList.toggle("on", live.detected);
  $("alertConf").textContent = live.detected ? `${Math.round(conf * 100)}%` : "";
  $("stArea").textContent = live.comps.length ? `${(area * 100).toFixed(1)}%` : "0%";
  $("stConf").textContent = live.comps.length ? `${Math.round(conf * 100)}%` : "—";
  $("stRegions").textContent = live.comps.length;
  $("stFlagged").textContent = live.camera ? "—" : `${(live.marks.size / 4).toFixed(1)} s`;
}

function drawBoxes() {
  const sx = W / S, sy = H / S;
  dctx.save();
  dctx.font = "600 13px 'JetBrains Mono', monospace";
  for (const c of live.comps) {
    const x = c.x0 * sx - 4, y = c.y0 * sy - 4, w = (c.x1 - c.x0 + 1) * sx + 8, h = (c.y1 - c.y0 + 1) * sy + 8;
    const strong = c.max > 0.85;
    dctx.strokeStyle = strong ? "#ffffff" : "rgba(255,255,255,.55)";
    dctx.lineWidth = 2;
    const k = Math.min(18, w / 3, h / 3);
    dctx.beginPath();
    for (const [cx, cy, dx, dy] of [[x, y, 1, 1], [x + w, y, -1, 1], [x, y + h, 1, -1], [x + w, y + h, -1, -1]]) {
      dctx.moveTo(cx + dx * k, cy); dctx.lineTo(cx, cy); dctx.lineTo(cx, cy + dy * k);
    }
    dctx.stroke();
    const label = `polyp ${Math.round(c.mean * 100)}%`;
    const tw = dctx.measureText(label).width + 12;
    const ly = y > 24 ? y - 22 : y + h + 4;
    dctx.fillStyle = strong ? "rgba(25,227,177,.92)" : "rgba(120,140,160,.85)";
    dctx.fillRect(x, ly, tw, 19);
    dctx.fillStyle = "#04140f";
    dctx.fillText(label, x + 6, ly + 14);
  }
  dctx.restore();
}

function drawMarks() {
  const c = $("tlMarks"), ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  if (!video.duration || live.camera) return;
  ctx.fillStyle = "#ff5a5f";
  const binW = Math.max(2, c.width / (video.duration * 4));
  for (const b of live.marks) ctx.fillRect((b / 4) / video.duration * c.width, 0, binW, c.height);
}

function fmt(t) { t = Math.max(0, t || 0); return `${String(Math.floor(t / 60)).padStart(2, "0")}:${String(Math.floor(t % 60)).padStart(2, "0")}`; }

function updatePlayBtn() { $("btnPlay").textContent = video.paused || live.camera ? "▶" : "❚❚"; }

function clampView() {
  view.zoom = Math.min(4, Math.max(0.6, view.zoom));
  view.px = Math.min(0.6, Math.max(-0.6, view.px));
  view.py = Math.min(0.6, Math.max(-0.6, view.py));
}

function panScreen(dx, dy) {   // move content by a screen-space delta (in display pixels)
  const c = Math.cos(-view.rot), s = Math.sin(-view.rot);
  const ux = (c * dx - s * dy) / view.zoom, uy = (s * dx + c * dy) / view.zoom;
  view.px += ux / W; view.py += uy / H; clampView();
}

function handleInput(dt) {
  const h = live.held, sp = dt * 60;
  if (h.a) view.rot -= 0.03 * sp;
  if (h.d) view.rot += 0.03 * sp;
  if (h.ArrowLeft) panScreen(8 * sp, 0);
  if (h.ArrowRight) panScreen(-8 * sp, 0);
  if (h.ArrowUp) panScreen(0, 8 * sp);
  if (h.ArrowDown) panScreen(0, -8 * sp);
  if (h.e) view.zoom *= 1 + 0.02 * sp;
  if (h.q) view.zoom /= 1 + 0.02 * sp;
  // gamepad = scope handle
  const gp = navigator.getGamepads ? [...navigator.getGamepads()].find(Boolean) : null;
  let gpAdvance = 0, gpWithdraw = 0;
  if (gp) {
    const dz = v => (Math.abs(v) < 0.15 ? 0 : v);
    panScreen(-dz(gp.axes[0] || 0) * 10 * sp, -dz(gp.axes[1] || 0) * 10 * sp);
    view.rot += dz(gp.axes[2] || 0) * 0.04 * sp;
    const b = i => (gp.buttons[i] ? gp.buttons[i].value || (gp.buttons[i].pressed ? 1 : 0) : 0);
    if (b(5)) view.zoom *= 1 + 0.02 * sp;
    if (b(4)) view.zoom /= 1 + 0.02 * sp;
    gpAdvance = b(7); gpWithdraw = b(6);
    if (b(0) && !live.gpPrev[0]) togglePlay();
    if (b(3) && !live.gpPrev[3]) resetView();
    live.gpPrev = gp.buttons.map(x => x.pressed);
  }
  clampView();
  if (live.camera || !video.duration) return;
  const speed = +$("speed").value;
  const withdraw = h.s || live.reverse || gpWithdraw > 0.1;
  const advance = h.w || live.advance || gpAdvance > 0.1;
  if (withdraw) {
    if (!video.paused) video.pause();
    if (!video.seeking) {
      const rate = gpWithdraw > 0.1 ? gpWithdraw * 2 : speed;
      video.currentTime = Math.max(0, video.currentTime - dt * rate);
    }
    live.wasHolding = true;
  } else if (advance) {
    video.playbackRate = gpAdvance > 0.1 ? 0.25 + gpAdvance * 1.75 : speed;
    if (video.paused) video.play().catch(() => {});
    live.wasHolding = true;
  } else if (live.wasHolding) {
    live.wasHolding = false;
    if (!live.playing) video.pause();
    video.playbackRate = speed;
  }
  updatePlayBtn();
}

function frame(t) {
  const dt = Math.min(0.1, (t - live.lastT) / 1000); live.lastT = t;
  if (live.active) {
    handleInput(dt);
    const info = srcInfo();
    if (info) {
      drawSource(dctx, W, H, info);
      if ($("optOverlay").checked && live.haveProb) {
        dctx.save(); dctx.imageSmoothingEnabled = true; dctx.imageSmoothingQuality = "high";
        dctx.drawImage(ocan, 0, 0, W, H); dctx.restore();
        if ($("optBox").checked && !$("optHeat").checked) drawBoxes();
      }
    }
    $("hudFps").textContent = `${live.fpsT.length} fps`;
    $("hudMs").textContent = `${Math.round(live.ms)} ms`;
    if (!live.camera && video.duration) {
      const f = video.currentTime / video.duration;
      $("tlFill").style.width = `${f * 100}%`; $("tlHead").style.left = `${f * 100}%`;
      $("hudTime").textContent = `${fmt(video.currentTime)} / ${fmt(video.duration)}`;
    }
  }
  requestAnimationFrame(frame);
}

function togglePlay() {
  if (live.camera) return;
  if (video.paused) { video.play().catch(() => {}); live.playing = true; } else { video.pause(); live.playing = false; }
  updatePlayBtn();
}
function resetView() { Object.assign(view, { zoom: 1, rot: 0, px: 0, py: 0 }); resetSmoothing(); }

async function toggleCamera() {
  const btn = $("btnCam");
  if (live.camera) {
    live.camera.srcObject.getTracks().forEach(t => t.stop());
    live.camera = null; btn.textContent = "Use camera"; btn.classList.remove("on");
    $("hudCase").textContent = CASES[live.caseIdx].name.toUpperCase();
    video.play().catch(() => {}); resetSmoothing(); drawMarks(); return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: { ideal: 1280 } }, audio: false });
    const cam = document.createElement("video");
    cam.muted = true; cam.playsInline = true; cam.srcObject = stream; await cam.play();
    live.camera = cam; video.pause(); live.playing = false;
    btn.textContent = "Stop camera"; btn.classList.add("on");
    $("hudCase").textContent = "CAMERA"; $("hudTime").textContent = "LIVE";
    resetSmoothing(); drawMarks(); updatePlayBtn();
  } catch (e) { alert("Could not open a camera: " + e.message); }
}

function setupLive() {
  const cases = $("cases");
  CASES.forEach((c, i) => {
    const b = document.createElement("button");
    b.innerHTML = `<img src="${c.thumb}" alt="${c.name}"><span>${i + 1}</span>`;
    b.title = c.name;
    b.onclick = () => { if (live.camera) toggleCamera(); loadCase(i); live.playing = true; };
    cases.appendChild(b);
  });
  video.addEventListener("seeked", () => { if (Math.abs(video.currentTime - (live.lastSeekT || 0)) > 0.5) resetSmoothing(); live.lastSeekT = video.currentTime; });
  video.addEventListener("loadedmetadata", drawMarks);
  $("btnPlay").onclick = togglePlay;
  $("btnReset").onclick = resetView;
  $("btnCam").onclick = toggleCamera;
  $("speed").onchange = () => { video.playbackRate = +$("speed").value; };
  for (const [id, key] of [["btnBack", "reverse"], ["btnFwd", "advance"]]) {
    const el = $(id);
    el.onpointerdown = e => { e.preventDefault(); live[key] = true; };
    for (const ev of ["pointerup", "pointerleave", "pointercancel"]) el.addEventListener(ev, () => { live[key] = false; });
  }
  $("optThr").oninput = () => { $("thrOut").textContent = (+$("optThr").value).toFixed(2); };
  // timeline scrubbing
  const tl = $("timeline");
  const seekTo = e => {
    if (live.camera || !video.duration) return;
    const r = tl.getBoundingClientRect();
    video.currentTime = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * video.duration;
  };
  tl.onpointerdown = e => { tl.setPointerCapture(e.pointerId); seekTo(e); tl.onpointermove = seekTo; };
  tl.onpointerup = () => { tl.onpointermove = null; };
  // mouse: drag to pan, wheel to zoom
  const scope = $("scope");
  scope.tabIndex = 0;
  let drag = null;
  scope.onpointerdown = e => { scope.focus(); drag = { x: e.clientX, y: e.clientY }; scope.setPointerCapture(e.pointerId); $("hint").classList.add("hide"); };
  scope.onpointermove = e => {
    if (!drag) return;
    const r = scope.getBoundingClientRect(), k = W / r.width;
    panScreen((e.clientX - drag.x) * k, (e.clientY - drag.y) * k); drag = { x: e.clientX, y: e.clientY };
  };
  scope.onpointerup = () => { drag = null; };
  scope.addEventListener("wheel", e => { e.preventDefault(); view.zoom *= Math.exp(-e.deltaY * 0.0015); clampView(); }, { passive: false });
  // keyboard
  const map = k => (k.length === 1 ? k.toLowerCase() : k);
  window.addEventListener("keydown", e => {
    if (!live.active || /INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) return;
    const k = map(e.key);
    if ([" ", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(k)) e.preventDefault();
    if (k === " " && !e.repeat) togglePlay();
    else if (k === "r") resetView();
    else live.held[k] = true;
    $("hint").classList.add("hide");
  });
  window.addEventListener("keyup", e => { live.held[map(e.key)] = false; });
  window.addEventListener("blur", () => { live.held = {}; live.reverse = live.advance = false; });
  loadCase(0); live.playing = true;
  setTimeout(() => $("hint").classList.add("hide"), 9000);
  requestAnimationFrame(frame);
  inferLoop();
}

async function inferLoop() {   // runs as fast as the model allows, independent of screen refresh
  for (;;) {
    if (live.active && engine.live && srcInfo() && !up.running) await infer();
    else await new Promise(r => setTimeout(r, 60));
    await new Promise(r => setTimeout(r, 0));
  }
}

/* ------------------------------------------------------------------ upload */
const up = { img: null, prob: null, running: false };

function setupUpload() {
  const drop = $("drop"), file = $("file");
  $("pick").onclick = () => file.click();
  file.onchange = () => file.files[0] && loadFile(file.files[0]);
  drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) loadFile(f); };
  SAMPLES.forEach(src => {
    const b = document.createElement("button");
    b.innerHTML = `<img src="${src}" alt="Sample colonoscopy frame">`;
    b.onclick = () => loadUrl(src);
    $("samples").appendChild(b);
  });
  $("upMode").onchange = () => up.img && analyzeImage();
  $("upHeat").onchange = () => up.img && renderUpload();
  $("upSave").onclick = () => {
    const a = document.createElement("a");
    a.download = "polypscope_result.png"; a.href = $("upOut").toDataURL("image/png"); a.click();
  };
}

function loadFile(f) { const url = URL.createObjectURL(f); loadUrl(url); }
function loadUrl(url) {
  const img = new Image();
  img.onload = () => { up.img = img; analyzeImage(); };
  img.onerror = () => alert("Could not read that image.");
  img.src = url;
}

function flipBatch(x) {   // x: 3*N tensor -> 4 versions: none, horizontal, vertical, both
  const out = new Float32Array(4 * 3 * N);
  for (let f = 0; f < 4; f++) {
    const fx = f & 1, fy = f & 2;
    for (let c = 0; c < 3; c++) {
      const base = f * 3 * N + c * N, src = c * N;
      for (let y = 0; y < S; y++) {
        const sy = fy ? S - 1 - y : y;
        for (let xx = 0; xx < S; xx++) out[base + y * S + xx] = x[src + sy * S + (fx ? S - 1 - xx : xx)];
      }
    }
  }
  return out;
}
function unflipMean(p, acc) {
  for (let f = 0; f < 4; f++) {
    const fx = f & 1, fy = f & 2, base = f * N;
    for (let y = 0; y < S; y++) {
      const sy = fy ? S - 1 - y : y;
      for (let x = 0; x < S; x++) acc[y * S + x] += p[base + sy * S + (fx ? S - 1 - x : x)];
    }
  }
}

async function analyzeImage() {
  if (!engine.live || up.running) return;
  up.running = true;
  const cap = $("upCap");
  try {
    const img = up.img, maxSide = 1400, k = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
    const w = Math.round(img.naturalWidth * k), h = Math.round(img.naturalHeight * k);
    for (const c of [$("upOrig"), $("upOut")]) { c.width = w; c.height = h; }
    $("upOrig").getContext("2d").drawImage(img, 0, 0, w, h);
    const t = document.createElement("canvas"); t.width = t.height = S;
    const tctx = t.getContext("2d", { willReadFrequently: true }); tctx.imageSmoothingQuality = "high";
    tctx.drawImage(img, 0, 0, S, S);
    const batch = flipBatch(toTensor(tctx.getImageData(0, 0, S, S).data));
    let sessions = [engine.live];
    if ($("upMode").value === "ensemble" && engine.backend === "webgpu") {
      if (!engine.ensemble) cap.textContent = "Downloading the other two models (2 × 56 MB)…";
      sessions = await ensureEnsemble(p => { cap.textContent = `Downloading the other two models… ${Math.round(p * 100)}%`; });
    }
    cap.textContent = "Running…";
    const t0 = performance.now();
    const acc = new Float32Array(N);
    for (const s of sessions) unflipMean(await runModel(s, batch, 4), acc);
    for (let i = 0; i < N; i++) acc[i] /= 4 * sessions.length;
    up.ms = performance.now() - t0; up.passes = 4 * sessions.length; up.prob = acc;
    renderUpload();
  } catch (e) { console.error(e); cap.textContent = "Error: " + e.message; }
  up.running = false;
}

function renderUpload() {
  const out = $("upOut"), w = out.width, h = out.height, ctx = out.getContext("2d");
  // upsample the 256x256 probability map to the image size (bilinear, via canvas)
  const pc = document.createElement("canvas"); pc.width = pc.height = S;
  const pctx = pc.getContext("2d"), pim = pctx.createImageData(S, S);
  for (let i = 0; i < N; i++) { const v = up.prob[i] * 255; pim.data[4 * i] = pim.data[4 * i + 1] = pim.data[4 * i + 2] = v; pim.data[4 * i + 3] = 255; }
  pctx.putImageData(pim, 0, 0);
  const big = document.createElement("canvas"); big.width = w; big.height = h;
  const bctx = big.getContext("2d", { willReadFrequently: true }); bctx.imageSmoothingQuality = "high";
  bctx.drawImage(pc, 0, 0, w, h);
  const bd = bctx.getImageData(0, 0, w, h).data, prob = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) prob[i] = bd[4 * i] / 255;
  const ov = ctx.createImageData(w, h);
  paintOverlay(ov, prob, w, h, 0.5, $("upHeat").checked, Math.max(1, Math.round(Math.max(w, h) / 350)));
  const oc = document.createElement("canvas"); oc.width = w; oc.height = h; oc.getContext("2d").putImageData(ov, 0, 0);
  ctx.drawImage(up.img, 0, 0, w, h); ctx.drawImage(oc, 0, 0);
  const comps = components(up.prob, 0.5).filter(c => c.area >= 40);
  const area = comps.reduce((s, c) => s + c.area, 0) / N;
  const conf = comps.length ? comps.reduce((s, c) => s + c.mean * c.area, 0) / comps.reduce((s, c) => s + c.area, 0) : 0;
  $("upCap").textContent = comps.length ? `Prediction: polyp outlined (${up.passes} network passes)` : `Prediction: no polyp found (${up.passes} network passes)`;
  $("upStats").innerHTML = [
    [comps.length ? `${(area * 100).toFixed(1)}%` : "0%", "of the image is polyp"],
    [comps.length ? `${Math.round(conf * 100)}%` : "—", "mean confidence inside the outline"],
    [comps.length, comps.length === 1 ? "region" : "regions"],
    [`${Math.round(up.ms)} ms`, engine.backend === "webgpu" ? "on your GPU" : "on your CPU"],
  ].map(([b, s]) => `<div class="card"><b>${b}</b><span>${s}</span></div>`).join("");
  $("upSave").disabled = false;
}

/* ------------------------------------------------------------------ tabs + boot */
function setupTabs() {
  document.querySelectorAll(".tab").forEach(t => t.onclick = () => {
    document.querySelectorAll(".tab").forEach(x => x.classList.toggle("active", x === t));
    document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + t.dataset.tab));
    live.active = t.dataset.tab === "live";
    if (!live.active && !video.paused) { video.pause(); live.resumeOnReturn = true; }
    if (live.active && live.resumeOnReturn) { video.play().catch(() => {}); live.resumeOnReturn = false; }
    if (t.dataset.tab === "upload" && !up.img) loadUrl(SAMPLES[0]);
  });
}

setupTabs();
setupLive();
setupUpload();
initEngine();
