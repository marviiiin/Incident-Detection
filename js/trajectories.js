// Vehicle trajectories in road coordinates and the live time-space diagram.
//   world (px) = image position minus the accumulated camera motion
//   road axis  = principal direction of vehicle displacements (or horizontal / vertical)
//   scale      = 4.5 m / median vehicle length in pixels, unless set by hand
// The grey/white band in the diagram shows which stretch of road the camera saw at each time.

const CAR_M = 4.5, EDGE = 0.06, STOP_KMH = 5, STOP_S = 5, MOVE_M = 3;

export class Scene {
  constructor() { this.reset(); }
  reset() {
    this.cam = [0, 0];            // accumulated background motion (px)
    this.tracks = new Map();      // id -> {t, x, y, vx, vy}
    this.foot = [];               // {t, c: [[x,y] x4]} camera footprint in world px
    this.lengths = [];            // recent vehicle long sides (px)
    this.axisMode = 'auto'; this.axis = [1, 0]; this.manualMpp = 0;
    this.lastAxisT = -1; this._mpp = 0.05;
  }
  mpp() { return this.manualMpp > 0 ? this.manualMpp : this._mpp; }
  // metres per pixel from the 40th percentile vehicle length (= 4.5 m); updated once per frame
  refreshScale() {
    if (this.lengths.length < 5) { this._mpp = 0.05; return; }
    const s = [...this.lengths].sort((a, b) => a - b);
    this._mpp = CAR_M / s[Math.floor(0.4 * s.length)];
  }

  // tracks: active BoT-SORT tracks this frame; shift: background motion prev->cur.
  update(t, tracks, shift, W, H) {
    this.cam[0] += shift[0]; this.cam[1] += shift[1];
    const [ox, oy] = this.cam;
    this.foot.push({ t, c: [[0, 0], [W, 0], [W, H], [0, H]].map(([x, y]) => [x - ox, y - oy]) });
    for (const tr of tracks) {
      const [x1, y1, x2, y2] = tr.det;
      this.lengths.push(Math.max(x2 - x1, y2 - y1));
      if (this.lengths.length > 600) this.lengths.shift();
      if (x1 < EDGE * W || x2 > (1 - EDGE) * W || y1 < EDGE * H || y2 > (1 - EDGE) * H) continue; // cut-off box
      const wx = (x1 + x2) / 2 - ox, wy = (y1 + y2) / 2 - oy;
      let k = this.tracks.get(tr.id);
      if (!k) { k = { t: [], x: [], y: [], vx: [], vy: [], prov: 0 }; this.tracks.set(tr.id, k); }
      k.t.push(t); k.x.push(wx); k.y.push(wy);
      // velocity from the samples of the last ~0.6 s (backward looking, so it is live)
      let j = k.t.length - 1; while (j > 0 && t - k.t[j - 1] <= 0.6) j--;
      const dt = t - k.t[j];
      if (dt > 0.15) {
        const vx = (wx - k.x[j]) / dt, vy = (wy - k.y[j]) / dt;
        k.vx.push(vx); k.vy.push(vy);
        // the first samples had no speed yet: give them the first measured one
        for (let i = k.vx.length - 1 - k.prov; i < k.vx.length - 1; i++) { k.vx[i] = vx; k.vy[i] = vy; }
        k.prov = 0;
      } else if (k.prov > 0 || !k.vx.length) { k.vx.push(0); k.vy.push(0); k.prov++; }
      else { k.vx.push(k.vx.at(-1)); k.vy.push(k.vy.at(-1)); }
    }
    this.refreshScale();
    if (this.axisMode === 'auto' && t - this.lastAxisT > 2) { this.fitAxis(); this.lastAxisT = t; }
  }

  fitAxis() {
    let sxx = 0, sxy = 0, syy = 0, n = 0;
    for (const k of this.tracks.values()) {
      if (k.t.length < 5) continue;
      const dx = k.x.at(-1) - k.x[0], dy = k.y.at(-1) - k.y[0], L = Math.hypot(dx, dy);
      if (L * this.mpp() < MOVE_M) continue;
      sxx += dx * dx / L; sxy += dx * dy / L; syy += dy * dy / L; n++;
    }
    if (n < 3) return;
    const th = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    let a = [Math.cos(th), Math.sin(th)];
    if (Math.abs(a[0]) >= Math.abs(a[1]) ? a[0] < 0 : a[1] < 0) a = [-a[0], -a[1]]; // keep left->right / top->bottom positive
    this.axis = a;
  }
  setAxisMode(m) { this.axisMode = m; if (m === 'horizontal') this.axis = [1, 0]; if (m === 'vertical') this.axis = [0, 1]; if (m === 'auto') this.fitAxis(); }

  along(x, y) { return (x * this.axis[0] + y * this.axis[1]) * this.mpp(); }
  across(x, y) { return (-x * this.axis[1] + y * this.axis[0]) * this.mpp(); }
  // null while a vehicle has been seen too briefly to have a speed
  currentSpeed(k) { return !k || !k.t.length || k.prov > 0 ? null : this.speedKmh(k, k.t.length - 1); }
  speedKmh(k, i) { return Math.abs(k.vx[i] * this.axis[0] + k.vy[i] * this.axis[1]) * this.mpp() * 3.6; }

  // +1 / -1 by net motion along the road; stopped vehicles join the direction whose lanes they sit in.
  directions() {
    const dir = new Map(), lat = { 1: [], [-1]: [] };
    for (const [id, k] of this.tracks) {
      const d = this.along(k.x.at(-1), k.y.at(-1)) - this.along(k.x[0], k.y[0]);
      if (Math.abs(d) >= MOVE_M) { const s = Math.sign(d); dir.set(id, s); lat[s].push(this.across(k.x.at(-1), k.y.at(-1))); }
    }
    const med = (a) => (a.length ? [...a].sort((p, q) => p - q)[a.length >> 1] : null);
    const mp = med(lat[1]), mn = med(lat[-1]);
    for (const [id, k] of this.tracks) {
      if (dir.has(id)) continue;
      const y = this.across(k.x.at(-1), k.y.at(-1));
      dir.set(id, mn === null || (mp !== null && Math.abs(y - mp) <= Math.abs(y - mn)) ? 1 : -1);
    }
    return dir;
  }

  // Vehicles that have not moved for >= 5 s while in view (tool 2's obstruction cue).
  stopped(now) {
    const out = [];
    for (const [id, k] of this.tracks) {
      if (now - k.t.at(-1) > 1 || k.prov > 0) continue;
      let i = k.t.length - 1;
      while (i > 0 && this.speedKmh(k, i) < STOP_KMH) i--;
      const dur = k.t.at(-1) - k.t[i];
      if (dur >= STOP_S) out.push({ id, seconds: dur, x: this.along(k.x.at(-1), k.y.at(-1)) });
    }
    return out;
  }

  csv() {
    const dir = this.directions(), rows = ['id,direction,t_s,x_along_road_m,y_across_road_m,speed_kmh'];
    for (const [id, k] of this.tracks) for (let i = 0; i < k.t.length; i++)
      rows.push([id, dir.get(id) > 0 ? '+' : '-', k.t[i].toFixed(3), this.along(k.x[i], k.y[i]).toFixed(2),
        this.across(k.x[i], k.y[i]).toFixed(2), this.speedKmh(k, i).toFixed(1)].join(','));
    return rows.join('\n');
  }
}

// ---------------- drawing ----------------
// Red = slow, blue = fast (0-120 km/h), as in the TITAN traffic state figures.
const STOPS = [[0, [178, 24, 43]], [0.25, [239, 138, 98]], [0.5, [247, 247, 247]], [0.75, [103, 169, 207]], [1, [33, 102, 172]]];
export function speedColor(kmh) {
  const u = Math.max(0, Math.min(1, kmh / 120));
  for (let i = 1; i < STOPS.length; i++) if (u <= STOPS[i][0]) {
    const [u0, c0] = STOPS[i - 1], [u1, c1] = STOPS[i], f = (u - u0) / (u1 - u0);
    return `rgb(${c0.map((c, j) => Math.round(c + f * (c1[j] - c))).join(',')})`;
  }
  return 'rgb(33,102,172)';
}
const BINS = Array.from({ length: 13 }, (_, i) => speedColor(i * 10));

export function drawDiagram(ctx, scene, now, span) {
  const W = ctx.canvas.width, H = ctx.canvas.height, dpr = window.devicePixelRatio || 1;
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = '#fbfaf7'; ctx.fillRect(0, 0, W, H); ctx.scale(dpr, dpr);
  const w = W / dpr, h = H / dpr, L = 64, R = 16, gap = 34, top = 26, bottom = 40;
  const ph = (h - top - bottom - gap) / 2;
  const t0 = span > 0 ? Math.max(0, now - span) : 0, t1 = Math.max(now, t0 + 1);
  const X = (t) => L + (t - t0) / (t1 - t0) * (w - L - R);
  const dir = scene.directions();
  const foot = scene.foot.filter((f) => f.t >= t0 - 0.5);
  [1, -1].forEach((d, p) => {
    const y0 = top + p * (ph + gap);
    // camera view along the road, per frame
    const band = foot.map((f) => { const s = f.c.map(([x, y]) => d * scene.along(x, y)); return [f.t, Math.min(...s), Math.max(...s)]; });
    let lo = Infinity, hi = -Infinity; for (const [, a, b] of band) { lo = Math.min(lo, a); hi = Math.max(hi, b); }
    if (!isFinite(lo)) { lo = 0; hi = 50; }
    const Y = (s) => y0 + ph - (s - lo) / Math.max(hi - lo, 1) * ph;
    ctx.fillStyle = '#d9d6cc'; ctx.fillRect(L, y0, w - L - R, ph);
    if (band.length > 1) {
      ctx.fillStyle = '#ffffff'; ctx.beginPath();
      band.forEach(([t, , b], i) => (i ? ctx.lineTo(X(t), Y(b)) : ctx.moveTo(X(t), Y(b))));
      for (let i = band.length - 1; i >= 0; i--) ctx.lineTo(X(band[i][0]), Y(band[i][1]));
      ctx.closePath(); ctx.fill();
    }
    // trajectories, batched by speed bin
    const paths = BINS.map(() => new Path2D());
    let n = 0;
    ctx.save(); ctx.beginPath(); ctx.rect(L, y0, w - L - R, ph); ctx.clip();
    for (const [id, k] of scene.tracks) {
      if (dir.get(id) !== d || k.t.at(-1) < t0 || k.prov > 0) continue;
      n++;
      for (let i = 1; i < k.t.length; i++) {
        if (k.t[i] < t0 || k.t[i] - k.t[i - 1] > 1) continue;
        const b = Math.min(12, Math.round(scene.speedKmh(k, i) / 10));
        paths[b].moveTo(X(k.t[i - 1]), Y(d * scene.along(k.x[i - 1], k.y[i - 1])));
        paths[b].lineTo(X(k.t[i]), Y(d * scene.along(k.x[i], k.y[i])));
      }
    }
    ctx.lineWidth = 2; ctx.lineCap = 'round';
    paths.forEach((pth, b) => { ctx.strokeStyle = b === 6 ? '#b9b9b9' : BINS[b]; ctx.stroke(pth); });
    ctx.restore();
    // axes
    ctx.strokeStyle = '#14213D'; ctx.lineWidth = 1; ctx.strokeRect(L, y0, w - L - R, ph);
    ctx.fillStyle = '#14213D'; ctx.font = '600 13px system-ui, sans-serif';
    ctx.fillText(`Direction ${d > 0 ? '+' : '−'}  ·  ${n} vehicles`, L, y0 - 8);
    ctx.font = '12px system-ui, sans-serif'; ctx.fillStyle = '#4A5568';
    for (const s of ticks(lo, hi, 5)) { const yy = Y(s); ctx.fillText(`${Math.round(s - lo)}`, L - 34, yy + 4); ctx.fillRect(L - 4, yy, 4, 1); }
    ctx.save(); ctx.translate(16, y0 + ph / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center'; ctx.fillText('distance along road (m)', 0, 0); ctx.restore();
  });
  ctx.fillStyle = '#4A5568'; ctx.font = '12px system-ui, sans-serif'; ctx.textAlign = 'center';
  for (const t of ticks(t0, t1, 8)) { ctx.fillText(`${Math.round(t)}`, X(t), h - bottom + 16); }
  ctx.fillText('time (s)', L + (w - L - R) / 2, h - 8); ctx.textAlign = 'left';
}

function ticks(a, b, n) {
  const step0 = (b - a) / n, mag = 10 ** Math.floor(Math.log10(Math.max(step0, 1e-9)));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= step0) || mag * 10;
  const out = []; for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(v);
  return out;
}
