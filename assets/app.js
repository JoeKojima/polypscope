"use strict";
/* PolypScope: real-time polyp segmentation in the browser (ONNX Runtime Web + WebGPU). */

const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
ort.env.wasm.wasmPaths = ORT_DIST;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const S = 256;                     // network input size
const N = S * S;
const MODELS = { gpu: ["models/kcp_s1_fp16.onnx", "models/kcp_s42_fp16.onnx", "models/kcp_s2_fp16.onnx"], cpu: "models/kcp_s1_int8.onnx" };
const CASES = Array.from({ length: 9 }, (_, i) => ({ name: `Case ${i + 1}`, src: `videos/case${i + 1}.mp4`, thumb: `samples/thumbs/case${i + 1}.jpg` }));
const SAMPLES = [1, 2, 3, 4, 5].map(i => `samples/case${i}.jpg`);
const $ = id => document.getElementById(id);
const sleep = ms => new Promise(r => setTimeout(r, ms));

/* ------------------------------------------------------------------ engine */
const engine = { backend: null, label: "", live: null, ensemble: null, ensembleLoading: null, busy: 0 };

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

let runQueue = Promise.resolve();   // ONNX Runtime Web allows one run at a time across all sessions
function runModel(sess, data, n) {   // returns Float32Array of n*N probabilities
  const job = runQueue.then(async () => {
    const out = await sess.run({ image: new ort.Tensor("float32", data, [n, 3, S, S]) });
    return out.prob.data;
  });
  runQueue = job.catch(() => {});
  return job;
}

async function createSession(bytes, backend) {
  const s = await ort.InferenceSession.create(bytes, { executionProviders: [backend], graphOptimizationLevel: "all" });
  await runModel(s, new Float32Array(3 * N), 1);   // warm-up: compiles GPU kernels
  return s;
}

function setEngine(state, text) {
  $("engine").className = "engine " + state;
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
  if (onProgress) engine.onEnsembleProgress = onProgress;
  if (engine.ensemble) return engine.ensemble;
  if (!engine.ensembleLoading) {
    engine.ensembleLoading = (async () => {
      const extra = [];
      for (let k = 1; k < MODELS.gpu.length; k++) {
        const bytes = await fetchBuffer(MODELS.gpu[k], p => engine.onEnsembleProgress && engine.onEnsembleProgress((k - 1 + p) / (MODELS.gpu.length - 1)));
        extra.push(await createSession(bytes, "webgpu"));
      }
      engine.ensemble = [engine.live, ...extra];
      return engine.ensemble;
    })();
    engine.ensembleLoading.catch(() => { engine.ensembleLoading = null; });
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

function paintOverlay(img, prob, w, h, thr, heat, edgeR = 1, rgb = [25, 227, 177], fillA = 70) {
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
        d[o] = rgb[0]; d[o + 1] = rgb[1]; d[o + 2] = rgb[2]; d[o + 3] = edge ? 255 : fillA;
      } else d[o + 3] = 0;
    }
  }
}

function drawLayer(ctx, prob, w, h, opts) {   // draw a mask / probability layer on top of ctx
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const cx = c.getContext("2d"), im = cx.createImageData(w, h);
  paintOverlay(im, prob, w, h, opts.thr ?? 0.5, !!opts.heat, opts.edge ?? 1, opts.rgb, opts.fill ?? 70);
  cx.putImageData(im, 0, 0);
  ctx.drawImage(c, 0, 0);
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

async function predictImage(img, useEnsemble, onStatus) {   // best-quality prediction for a still image -> 256x256 probabilities
  const t = document.createElement("canvas"); t.width = t.height = S;
  const tctx = t.getContext("2d", { willReadFrequently: true }); tctx.imageSmoothingQuality = "high";
  tctx.drawImage(img, 0, 0, S, S);
  const batch = flipBatch(toTensor(tctx.getImageData(0, 0, S, S).data));
  let sessions = [engine.live];
  if (useEnsemble && engine.backend === "webgpu") {
    if (!engine.ensemble && onStatus) onStatus("Downloading the other two models (2 × 56 MB)…");
    sessions = await ensureEnsemble(p => onStatus && onStatus(`Downloading the other two models… ${Math.round(p * 100)}%`));
  }
  engine.busy++;
  try {
    const t0 = performance.now(), acc = new Float32Array(N);
    for (const s of sessions) unflipMean(await runModel(s, batch, 4), acc);
    for (let i = 0; i < N; i++) acc[i] /= 4 * sessions.length;
    return { prob: acc, ms: performance.now() - t0, passes: 4 * sessions.length };
  } finally { engine.busy--; }
}

function upsample(prob256, w, h) {   // bilinear upsampling of a 256x256 map via canvas
  const pc = document.createElement("canvas"); pc.width = pc.height = S;
  const pctx = pc.getContext("2d"), pim = pctx.createImageData(S, S);
  for (let i = 0; i < N; i++) { const v = prob256[i] * 255; pim.data[4 * i] = pim.data[4 * i + 1] = pim.data[4 * i + 2] = v; pim.data[4 * i + 3] = 255; }
  pctx.putImageData(pim, 0, 0);
  const big = document.createElement("canvas"); big.width = w; big.height = h;
  const bctx = big.getContext("2d", { willReadFrequently: true }); bctx.imageSmoothingQuality = "high";
  bctx.drawImage(pc, 0, 0, w, h);
  const bd = bctx.getImageData(0, 0, w, h).data, out = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) out[i] = bd[4 * i] / 255;
  return out;
}

function dice(a, b, thrA = 0.5, thrB = 0.5) {
  let tp = 0, sa = 0, sb = 0;
  for (let i = 0; i < a.length; i++) { const x = a[i] > thrA, y = b[i] > thrB; sa += x; sb += y; tp += x && y; }
  return (2 * tp + 1e-7) / (sa + sb + 1e-7);
}

function loadImage(src) {
  return new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src; });
}

/* ------------------------------------------------------------------ live monitor (video, no steering) */
const video = $("video");
const disp = $("view"), dctx = disp.getContext("2d");
const W = disp.width, H = disp.height;
const mcan = document.createElement("canvas"); mcan.width = mcan.height = S;
const mctx = mcan.getContext("2d", { willReadFrequently: true });
const ocan = document.createElement("canvas"); ocan.width = ocan.height = S;
const octx = ocan.getContext("2d");
const oimg = octx.createImageData(S, S);

const live = { active: true, caseIdx: 0, prob: new Float32Array(N), haveProb: false, comps: [], streak: 0, offStreak: 0, detected: false, marks: new Set(), fpsT: [], ms: 0 };

function srcInfo() {
  const sw = video.videoWidth, sh = video.videoHeight;
  if (!sw || !sh || video.readyState < 2) return null;
  const target = W / H;
  let cw = sw, ch = sh;
  if (sw / sh > target) cw = sh * target; else ch = sw / target;
  return { sx: (sw - cw) / 2, sy: (sh - ch) / 2, cw, ch };
}
function drawFrame(ctx, w, h, info) { ctx.drawImage(video, info.sx, info.sy, info.cw, info.ch, 0, 0, w, h); }

function loadCase(i) {
  live.caseIdx = i;
  live.marks.clear(); drawMarks();
  live.haveProb = false; live.streak = 0;
  video.src = CASES[i].src;
  video.loop = false;
  if (live.active) video.play().catch(() => {});
  document.querySelectorAll(".cases button").forEach((b, k) => b.classList.toggle("active", k === i));
  $("hudCase").textContent = CASES[i].name.toUpperCase();
}

async function infer() {
  const info = srcInfo();
  if (!info) return;
  const t0 = performance.now();
  try {
    drawFrame(mctx, S, S, info);
    const p = await runModel(engine.live, toTensor(mctx.getImageData(0, 0, S, S).data), 1);
    const smooth = $("optSmooth").checked && live.haveProb, a = 0.45;
    for (let i = 0; i < N; i++) live.prob[i] = smooth ? a * p[i] + (1 - a) * live.prob[i] : p[i];
    live.haveProb = true;
    analyzeLive();
    paintOverlay(oimg, live.prob, S, S, +$("optThr").value, $("optHeat").checked);
    octx.putImageData(oimg, 0, 0);
    live.ms = performance.now() - t0;
    const now = performance.now();
    live.fpsT.push(now); while (live.fpsT.length && now - live.fpsT[0] > 1000) live.fpsT.shift();
  } catch (e) { console.error(e); }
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

function analyzeLive() {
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
  if (live.detected && video.duration) {
    const bin = Math.floor(video.currentTime * 4);
    if (!live.marks.has(bin)) { live.marks.add(bin); drawMarks(); }
  }
  $("alert").classList.toggle("on", live.detected);
  $("alertConf").textContent = live.detected ? `${Math.round(conf * 100)}%` : "";
  $("stArea").textContent = live.comps.length ? `${(area * 100).toFixed(1)}%` : "0%";
  $("stConf").textContent = live.comps.length ? `${Math.round(conf * 100)}%` : "—";
  $("stRegions").textContent = live.comps.length;
  $("stFlagged").textContent = `${(live.marks.size / 4).toFixed(1)} s`;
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
  if (!video.duration) return;
  ctx.fillStyle = "#ff5a5f";
  const binW = Math.max(2, c.width / (video.duration * 4));
  for (const b of live.marks) ctx.fillRect((b / 4) / video.duration * c.width, 0, binW, c.height);
}

function fmt(t) { t = Math.max(0, t || 0); return `${String(Math.floor(t / 60)).padStart(2, "0")}:${String(Math.floor(t % 60)).padStart(2, "0")}`; }

function frame() {
  if (live.active) {
    const info = srcInfo();
    if (info) {
      drawFrame(dctx, W, H, info);
      if ($("optOverlay").checked && live.haveProb) {
        dctx.save(); dctx.imageSmoothingEnabled = true; dctx.imageSmoothingQuality = "high";
        dctx.drawImage(ocan, 0, 0, W, H); dctx.restore();
        if ($("optBox").checked && !$("optHeat").checked) drawBoxes();
      }
    }
    $("hudFps").textContent = `${live.fpsT.length} fps`;
    $("hudMs").textContent = `${Math.round(live.ms)} ms`;
    if (video.duration) {
      const f = video.currentTime / video.duration;
      $("tlFill").style.width = `${f * 100}%`; $("tlHead").style.left = `${f * 100}%`;
      $("hudTime").textContent = `${fmt(video.currentTime)} / ${fmt(video.duration)}`;
    }
  }
  requestAnimationFrame(frame);
}

async function inferLoop() {   // runs as fast as the model allows, independent of screen refresh
  for (;;) {
    if (live.active && engine.live && !engine.busy && srcInfo()) await infer();
    else await sleep(60);
    await sleep(0);
  }
}

function setupLive() {
  const cases = $("cases");
  CASES.forEach((c, i) => {
    const b = document.createElement("button");
    b.innerHTML = `<img src="${c.thumb}" alt="${c.name}"><span>${i + 1}</span>`;
    b.title = c.name;
    b.onclick = () => loadCase(i);
    cases.appendChild(b);
  });
  video.addEventListener("ended", () => loadCase((live.caseIdx + 1) % CASES.length));   // cases play back to back
  video.addEventListener("loadedmetadata", drawMarks);
  $("optThr").oninput = () => { $("thrOut").textContent = (+$("optThr").value).toFixed(2); };
  loadCase(0);
  requestAnimationFrame(frame);
  inferLoop();
}

/* ------------------------------------------------------------------ beat the AI */
const game = { items: [], order: [], round: 0, rounds: [], cur: null, img: null, gt: null, pts: [], drawing: false, timer: null, left: 0, phase: "intro", best: null };
const GAME_ROUNDS = 5, GAME_SECONDS = 15;
const gc = $("gCanvas"), gctx = gc.getContext("2d");

async function loadMask(src, w, h) {
  const im = await loadImage(src);
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const cx = c.getContext("2d", { willReadFrequently: true }); cx.drawImage(im, 0, 0, w, h);
  const d = cx.getImageData(0, 0, w, h).data, m = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) m[i] = d[4 * i] > 127 ? 1 : 0;
  return m;
}

function shuffle(a) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
function pickRounds() {   // 2 small, 2 medium, 1 large, in random order
  const by = s => shuffle(game.items.filter(it => it.size === s));
  return shuffle([...by("small").slice(0, 2), ...by("medium").slice(0, 2), ...by("large").slice(0, 1)]);
}

function gameRender() {
  const it = game.cur;
  if (!game.img) return;
  gctx.drawImage(game.img, 0, 0, it.w, it.h);
  if (game.pts.length > 1) {
    gctx.save();
    gctx.beginPath(); gctx.moveTo(game.pts[0][0], game.pts[0][1]);
    for (const [x, y] of game.pts) gctx.lineTo(x, y);
    if (!game.drawing) { gctx.closePath(); gctx.fillStyle = "rgba(255, 214, 10, .18)"; gctx.fill(); }
    gctx.strokeStyle = "#ffd60a"; gctx.lineWidth = 3; gctx.lineJoin = "round"; gctx.stroke();
    gctx.restore();
  }
}

async function startRound() {
  game.phase = "loading";
  const it = game.cur = game.order[game.round];
  game.img = await loadImage(`game/${it.id}.jpg`);
  game.gt = await loadMask(`game/${it.id}_mask.png`, it.w, it.h);
  gc.width = it.w; gc.height = it.h;
  game.pts = []; game.drawing = false;
  $("gResult").classList.remove("on"); $("gResult").innerHTML = "";
  $("gRound").textContent = `Image ${game.round + 1} of ${GAME_ROUNDS} · ${it.size} polyp`;
  $("gSubmit").classList.remove("hide"); $("gNext").classList.add("hide");
  $("gSubmit").disabled = true; $("gClear").disabled = false;
  gameRender();
  game.phase = "draw";
  game.left = GAME_SECONDS;
  $("gTimer").textContent = game.left; $("gTimer").className = "g-timer on";
  clearInterval(game.timer);
  game.timer = setInterval(() => {
    game.left--;
    $("gTimer").textContent = Math.max(0, game.left);
    $("gTimer").classList.toggle("hurry", game.left <= 5);
    if (game.left <= 0) { if (game.drawing) { game.drawing = false; } submitRound(); }
  }, 1000);
}

function userMask(w, h) {
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const cx = c.getContext("2d", { willReadFrequently: true });
  if (game.pts.length > 2) {
    cx.beginPath(); cx.moveTo(game.pts[0][0], game.pts[0][1]);
    for (const [x, y] of game.pts) cx.lineTo(x, y);
    cx.closePath(); cx.fillStyle = "#fff"; cx.fill();
  }
  const d = cx.getImageData(0, 0, w, h).data, m = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) m[i] = d[4 * i] > 127 ? 1 : 0;
  return m;
}

async function submitRound() {
  if (game.phase !== "draw") return;
  game.phase = "scoring"; game.drawing = false;
  clearInterval(game.timer); $("gTimer").className = "g-timer";
  $("gSubmit").disabled = true; $("gClear").disabled = true;
  const it = game.cur, w = it.w, h = it.h;
  const um = userMask(w, h), you = game.pts.length > 2 ? dice(um, game.gt) : 0;
  $("gResult").innerHTML = `<span class="spinner sm"></span> The AI is outlining…`; $("gResult").classList.add("on");
  let ai = 0, aiProb = null;
  try {
    const r = await predictImage(game.img, true);
    aiProb = upsample(r.prob, w, h); ai = dice(aiProb, game.gt);
  } catch (e) { console.error(e); }
  // reveal: expert (green fill + edge), AI (cyan edge), you (yellow edge)
  gctx.drawImage(game.img, 0, 0, w, h);
  const er = Math.max(2, Math.round(w / 260));
  drawLayer(gctx, game.gt, w, h, { rgb: [60, 220, 90], fill: 95, edge: er + 3 });
  if (aiProb) drawLayer(gctx, aiProb, w, h, { rgb: [40, 200, 255], fill: 0, edge: er });
  drawLayer(gctx, um, w, h, { rgb: [255, 214, 10], fill: 0, edge: er });
  const win = you > ai + 0.005 ? "you" : ai > you + 0.005 ? "ai" : "tie";
  $("gResult").innerHTML = `<div class="g-scores"><div class="${win === "you" ? "win" : ""}"><span class="sw you"></span>You <b>${you.toFixed(2)}</b></div>` +
    `<div class="${win === "ai" ? "win" : ""}"><span class="sw ai"></span>AI <b>${ai.toFixed(2)}</b></div></div>` +
    `<div class="g-verdict">${game.pts.length < 3 ? "No outline drawn in time. " : ""}${win === "you" ? "You beat the AI on this one!" : win === "ai" ? "The AI wins this round." : "Dead heat."}</div>`;
  game.rounds.push({ size: it.size, you, ai });
  $("gScore").querySelector("tbody").insertAdjacentHTML("beforeend",
    `<tr><td>${game.round + 1}</td><td>${it.size}</td><td class="${win === "you" ? "win" : ""}">${you.toFixed(2)}</td><td class="${win === "ai" ? "win" : ""}">${ai.toFixed(2)}</td></tr>`);
  game.phase = "reveal";
  $("gSubmit").classList.add("hide"); $("gNext").classList.remove("hide");
  $("gNext").textContent = game.round + 1 < GAME_ROUNDS ? "Next image →" : "See results →";
}

function endGame() {
  const mean = k => game.rounds.reduce((s, r) => s + r[k], 0) / game.rounds.length;
  const you = mean("you"), ai = mean("ai"), wins = game.rounds.filter(r => r.you > r.ai + 0.005).length;
  $("gEndTitle").textContent = you > ai ? "You beat the AI!" : "The AI wins this time";
  $("gEndText").innerHTML = `Your average overlap with the expert: <b>${you.toFixed(2)}</b><br>The AI's: <b>${ai.toFixed(2)}</b><br>You won ${wins} of ${GAME_ROUNDS} images.` +
    `<br><span class="muted small">Over all 100 test images the AI averages 0.92.</span>`;
  $("gEnd").classList.remove("hide");
  game.best = Math.max(game.best ?? 0, you);
  $("gBest").innerHTML = `Best player score: <b>${game.best.toFixed(2)}</b><br>Latest game: you ${you.toFixed(2)} vs AI ${ai.toFixed(2)}`;
  game.phase = "end";
  $("gRound").textContent = "Game over";
  $("gClear").disabled = true; $("gNext").classList.add("hide"); $("gSubmit").classList.remove("hide"); $("gSubmit").disabled = true;
}

function newGame() {
  if (!game.items.length) return;
  game.order = pickRounds(); game.round = 0; game.rounds = [];
  $("gScore").querySelector("tbody").innerHTML = "";
  $("gIntro").classList.add("hide"); $("gEnd").classList.add("hide");
  if (engine.backend === "webgpu") ensureEnsemble().catch(() => {});
  startRound();
}

function canvasPoint(e) {
  const r = gc.getBoundingClientRect();
  return [(e.clientX - r.left) * gc.width / r.width, (e.clientY - r.top) * gc.height / r.height];
}

async function setupGame() {
  $("gStart").onclick = newGame;
  $("gAgain").onclick = newGame;
  $("gClear").onclick = () => { if (game.phase === "draw") { game.pts = []; $("gSubmit").disabled = true; gameRender(); } };
  $("gSubmit").onclick = submitRound;
  $("gNext").onclick = () => { if (game.round + 1 < GAME_ROUNDS) { game.round++; startRound(); } else endGame(); };
  gc.addEventListener("pointerdown", e => {
    if (game.phase !== "draw") return;
    e.preventDefault(); gc.setPointerCapture(e.pointerId);
    game.drawing = true; game.pts = [canvasPoint(e)]; gameRender();
  });
  gc.addEventListener("pointermove", e => {
    if (!game.drawing) return;
    const p = canvasPoint(e), q = game.pts[game.pts.length - 1];
    if (Math.hypot(p[0] - q[0], p[1] - q[1]) > 2) { game.pts.push(p); gameRender(); }
  });
  const end = () => { if (!game.drawing) return; game.drawing = false; $("gSubmit").disabled = game.pts.length < 3; gameRender(); };
  gc.addEventListener("pointerup", end); gc.addEventListener("pointercancel", end);
  try { game.items = await (await fetch("game/items.json")).json(); } catch (e) { console.error(e); }
  // show a preview image behind the intro card
  if (game.items.length) {
    const it = game.items[7] || game.items[0];
    const im = await loadImage(`game/${it.id}.jpg`);
    gc.width = it.w; gc.height = it.h; gctx.drawImage(im, 0, 0, it.w, it.h);
  }
}

/* ------------------------------------------------------------------ analyze an image */
const up = { img: null, prob: null, running: false };

function setupUpload() {
  const drop = $("drop"), file = $("file");
  $("pick").onclick = () => file.click();
  file.onchange = () => file.files[0] && loadUrl(URL.createObjectURL(file.files[0]));
  drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) loadUrl(URL.createObjectURL(f)); };
  SAMPLES.forEach(src => {
    const b = document.createElement("button");
    b.innerHTML = `<img src="${src}" alt="Sample colonoscopy frame">`;
    b.onclick = () => loadUrl(src);
    $("samples").appendChild(b);
  });
  $("upMode").onchange = () => up.img && analyzeImage();
  $("upHeat").onchange = () => up.img && up.prob && renderUpload();
  $("upSave").onclick = () => {
    const a = document.createElement("a");
    a.download = "polypscope_result.png"; a.href = $("upOut").toDataURL("image/png"); a.click();
  };
}

function loadUrl(url) {
  loadImage(url).then(img => { up.img = img; up.prob = null; analyzeImage(); }).catch(() => alert("Could not read that image."));
}

async function analyzeImage() {
  if (!engine.live || up.running) return;
  up.running = true;
  const cap = $("upCap");
  try {
    const img = up.img, k = Math.min(1, 1400 / Math.max(img.naturalWidth, img.naturalHeight));
    const w = Math.round(img.naturalWidth * k), h = Math.round(img.naturalHeight * k);
    for (const c of [$("upOrig"), $("upOut")]) { c.width = w; c.height = h; }
    $("upOrig").getContext("2d").drawImage(img, 0, 0, w, h);
    cap.textContent = "Running…";
    const r = await predictImage(img, $("upMode").value === "ensemble", t => { cap.textContent = t; });
    Object.assign(up, { prob: r.prob, ms: r.ms, passes: r.passes });
    renderUpload();
  } catch (e) { console.error(e); cap.textContent = "Error: " + e.message; }
  up.running = false;
}

function renderUpload() {
  const out = $("upOut"), w = out.width, h = out.height, ctx = out.getContext("2d");
  ctx.drawImage(up.img, 0, 0, w, h);
  drawLayer(ctx, upsample(up.prob, w, h), w, h, { heat: $("upHeat").checked, edge: Math.max(1, Math.round(Math.max(w, h) / 350)) });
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
    if (live.active) video.play().catch(() => {}); else video.pause();
    if (t.dataset.tab === "upload" && !up.img) loadUrl(SAMPLES[0]);
    if (t.dataset.tab === "game" && engine.backend === "webgpu") ensureEnsemble().catch(() => {});   // load while the visitor reads the intro
  });
}

setupTabs();
setupLive();
setupGame();
setupUpload();
initEngine();
