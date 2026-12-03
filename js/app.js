import { Detector } from './detector.js';
import { BoTSORT, CONFIG } from './tracker.js';
import { toGray, clahe, downsample, backgroundShift } from './imageproc.js';
import { Scene, drawDiagram, speedColor } from './trajectories.js';

const $ = (id) => document.getElementById(id);
const video = $('video'), overlay = $('overlay'), plot = $('plot');
const work = document.createElement('canvas'), wctx = work.getContext('2d', { willReadFrequently: true });
const octx = overlay.getContext('2d'), pctx = plot.getContext('2d');

const detector = new Detector(), tracker = new BoTSORT(), scene = new Scene();
let ready = false, running = false, isStream = false, streamT0 = 0, hls = null;
let prevSmall = null, prevBoxes = [], lastShift = [0, 0], lastT = -1, lastDt = 0.04, busy = false;
let current = [], fpsEMA = 0, lastPlot = 0, stepToken = 0;

function status(msg, cls = '') { const s = $('status'); s.textContent = msg; s.className = `status ${cls}`; }

// ---------------- model ----------------
async function loadModel() {
  ready = false;
  const [iw, ih] = $('model').value.split('x').map(Number);
  status(`Loading the detector (${iw}×${ih})…`);
  try {
    const p = await detector.load(`model/detector_${iw}x${ih}.onnx`, iw, ih, status);
    ready = true; status(`Detector ready (${iw}×${ih}, ${p === 'webgpu' ? 'WebGPU' : 'WebAssembly'})`, 'ok');
  } catch (e) { status(`Could not load the detector: ${e.message}`, 'err'); }
}
loadModel();
$('model').onchange = async () => { const was = running; pause(); await loadModel(); if (was) start(); };

// ---------------- sources ----------------
function resetAll() {
  tracker.reset(); scene.reset();
  scene.setAxisMode($('axis').value); scene.manualMpp = parseFloat($('mpp').value) / 100 || 0;
  prevSmall = null; prevBoxes = []; lastShift = [0, 0]; lastT = -1; current = []; stepToken++;
  $('alerts').innerHTML = ''; draw(0);
}
function stopSource() {
  running = false; stepToken++;
  if (hls) { hls.destroy(); hls = null; }
  if (video.srcObject) { video.srcObject.getTracks().forEach((t) => t.stop()); video.srcObject = null; }
  video.removeAttribute('src'); video.load();
}
async function openSource(kind, value) {
  stopSource(); resetAll();
  $('hint').style.display = 'none';
  isStream = kind === 'camera' || kind === 'screen';
  try {
    if (kind === 'file') video.src = URL.createObjectURL(value);
    else if (kind === 'url') {
      if (/\.m3u8($|\?)/i.test(value) && window.Hls?.isSupported()) { hls = new Hls(); hls.loadSource(value); hls.attachMedia(video); isStream = true; }
      else video.src = value;
    } else if (kind === 'camera') video.srcObject = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    else if (kind === 'screen') video.srcObject = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false });
  } catch (e) { status(`Could not open the source: ${e.message}`, 'err'); return; }
  $('mode').disabled = isStream; if (isStream) $('mode').value = 'live';
  $('play').disabled = false;
  video.addEventListener('loadeddata', () => start(), { once: true });
}
$('file').onchange = (e) => e.target.files[0] && openSource('file', e.target.files[0]);
$('urlForm').onsubmit = (e) => { e.preventDefault(); const u = $('url').value.trim(); if (u) openSource('url', u); };
$('camera').onclick = () => openSource('camera');
$('screen').onclick = () => openSource('screen');
const drop = $('drop');
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add('drag'); };
drop.ondragleave = () => drop.classList.remove('drag');
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove('drag'); const f = e.dataTransfer.files[0]; if (f) openSource('file', f); };

// ---------------- controls ----------------
$('play').onclick = () => (running ? pause() : start());
$('rate').onchange = () => (video.playbackRate = +$('rate').value);
$('mode').onchange = () => { pause(); };
$('span').onchange = () => draw(lastT);
$('axis').onchange = () => { scene.setAxisMode($('axis').value); draw(lastT); };
$('mpp').onchange = () => { scene.manualMpp = parseFloat($('mpp').value) / 100 || 0; draw(lastT); };
$('csv').onclick = () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([scene.csv()], { type: 'text/csv' }));
  a.download = 'trajectories.csv'; a.click();
};

function start() {
  if (!ready) { status('The detector is still loading…'); setTimeout(start, 500); return; }
  running = true; $('play').textContent = 'Pause';
  if (isStream && !streamT0) streamT0 = performance.now();
  if ($('mode').value === 'step' && !isStream) { video.pause(); stepLoop(++stepToken); }
  else { video.playbackRate = +$('rate').value; video.play().catch(() => {}); schedule(); }
}
function pause() { running = false; stepToken++; video.pause(); $('play').textContent = 'Play'; }
video.addEventListener('ended', () => { pause(); draw(lastT); status('Finished. Download the trajectories as CSV, or open another video.', 'ok'); });

// ---------------- processing loops ----------------
function schedule() {
  if (!running) return;
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(() => liveTick());
  else requestAnimationFrame(() => liveTick());
}
async function liveTick() {
  if (!running) return;
  if (!busy && video.readyState >= 2) {
    const t = isStream ? (performance.now() - streamT0) / 1000 : video.currentTime;
    if (t > lastT) await processFrame(t);
  }
  schedule();
}
async function stepLoop(token) {
  const dt = 1 / 25;
  let t = Math.max(0, lastT + dt);
  while (running && token === stepToken && t <= video.duration) {
    await new Promise((res) => { video.addEventListener('seeked', res, { once: true }); video.currentTime = t; });
    if (token !== stepToken) return;
    await processFrame(t);
    t += dt;
  }
  if (token === stepToken && t > video.duration) { pause(); status('Finished. Download the trajectories as CSV, or open another video.', 'ok'); }
}

async function processFrame(t) {
  busy = true;
  try {
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw) return;
    const s = Math.min(1, 1280 / vw), W = Math.round(vw * s), H = Math.round(vh * s);
    if (work.width !== W || work.height !== H) { work.width = W; work.height = H; prevSmall = null; }
    wctx.drawImage(video, 0, 0, W, H);
    let rgba;
    try { rgba = wctx.getImageData(0, 0, W, H).data; }
    catch { status('This source blocks pixel access (CORS). Download the video and upload it instead.', 'err'); pause(); return; }
    const t1 = performance.now();
    const gray = toGray(rgba, W, H);
    const enhanced = clahe(gray, W, H, 3.0, 8);
    const dets = await detector.detect(enhanced, W, H, CONFIG.track_low_thresh, 0.5);
    // camera motion from the background, guided by the last estimate
    const small = downsample(gray, W, H, 4);
    let shift = [0, 0];
    if (prevSmall && lastT >= 0) {
      const dt = t - lastT, g = [lastShift[0] * dt / lastDt, lastShift[1] * dt / lastDt];
      const m = backgroundShift(prevSmall, small, prevBoxes, g);
      shift = m.ok ? [m.dx, m.dy] : g;
      lastShift = shift; lastDt = Math.max(dt, 1e-3);
    }
    prevSmall = small; prevBoxes = dets;
    current = tracker.update(dets, t, shift, scene.axis);
    scene.update(t, current, shift, W, H);
    lastT = t;
    const ms = performance.now() - t1;
    fpsEMA = fpsEMA ? 0.9 * fpsEMA + 0.1 * (1000 / ms) : 1000 / ms;
    drawOverlay(W, H);
    if (performance.now() - lastPlot > 250 || $('mode').value === 'step') { draw(t); lastPlot = performance.now(); }
    updateStats(t, dets.length);
  } finally { busy = false; }
}

// ---------------- drawing ----------------
function drawOverlay(W, H) {
  overlay.width = W; overlay.height = H;
  octx.drawImage(work, 0, 0); // the analysed frame, so boxes and image line up
  octx.lineWidth = Math.max(2, W / 400); octx.font = `${Math.max(12, W / 50)}px system-ui, sans-serif`;
  for (const tr of current) {
    const [x1, y1, x2, y2] = tr.det, k = scene.tracks.get(tr.id);
    const v = scene.currentSpeed(k);
    octx.strokeStyle = v === null ? '#e8e8e8' : speedColor(v); octx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    if (k && k.t.length > 1) { // recent path, drawn in image coordinates
      octx.beginPath();
      for (let i = Math.max(0, k.t.length - 40); i < k.t.length; i++) {
        const x = k.x[i] + scene.cam[0], y = k.y[i] + scene.cam[1];
        i === Math.max(0, k.t.length - 40) ? octx.moveTo(x, y) : octx.lineTo(x, y);
      }
      octx.stroke();
    }
    octx.fillStyle = 'rgba(20,33,61,.75)'; const label = `${tr.id} · ${v === null ? '–' : Math.round(v)} km/h`;
    const tw = octx.measureText(label).width + 8; octx.fillRect(x1, y1 - 18, tw, 18);
    octx.fillStyle = '#fff'; octx.fillText(label, x1 + 4, y1 - 4);
  }
}
function sizePlot() {
  const r = plot.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  plot.width = Math.round(r.width * dpr); plot.height = Math.round(r.height * dpr);
}
function draw(t) { sizePlot(); drawDiagram(pctx, scene, Math.max(t, 0), +$('span').value); }
window.addEventListener('resize', () => draw(lastT));

function updateStats(t, nDet) {
  const speeds = current.map((tr) => scene.currentSpeed(scene.tracks.get(tr.id))).filter((v) => v !== null);
  const mean = speeds.length ? speeds.reduce((a, b) => a + b, 0) / speeds.length : 0;
  const stat = (v, l) => `<div class="stat"><b>${v}</b><span>${l}</span></div>`;
  $('stats').innerHTML = stat(current.length, 'vehicles in view') + stat(scene.tracks.size, 'vehicles tracked')
    + stat(speeds.length ? `${Math.round(mean)} km/h` : '–', 'mean speed in view')
    + stat(`${fpsEMA.toFixed(1)}`, `frames/s · ${nDet} detections`);
  const st = scene.stopped(t);
  $('alerts').innerHTML = st.map((s) => `<div class="alert"><b>Vehicle ${s.id} stopped ${s.seconds.toFixed(0)} s</b> at ${s.x.toFixed(0)} m along the road. A stopped vehicle with traffic passing it is the first sign of an incident.</div>`).join('');
  status(`${isStream ? 'Live' : `t = ${t.toFixed(1)} s`} · ${detector.provider === 'webgpu' ? 'WebGPU' : 'WebAssembly'} · scale ${(scene.mpp() * 100).toFixed(1)} cm/px${scene.manualMpp ? ' (set)' : ' (4.5 m car)'}`, 'ok');
}
window.__titan = { scene, tracker };
draw(0);

// ?src=<url> opens a video directly (e.g. a demo clip next to the page).
const qs = new URLSearchParams(location.search).get('src');
if (qs) { $('url').value = qs; openSource('url', qs); }
