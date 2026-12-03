// BoT-SORT without appearance (ReID off), ported from Ultralytics with the thermal config:
//   track_high_thresh 0.1, track_low_thresh 0.05, new_track_thresh 0.1,
//   track_buffer ~2 s, match_thresh 0.8, fuse_score true, camera motion compensation on.
// Boxes are [x1, y1, x2, y2, score].

export const CONFIG = {
  track_high_thresh: 0.1,
  track_low_thresh: 0.05,
  new_track_thresh: 0.1,
  track_buffer_s: 2.0,
  match_thresh: 0.8,
  fuse_score: true,
  rescue: true,      // low-frame-rate rescue, see update()
  rescue_gate: 1.5,      // max centre distance for a track with known motion, in box diagonals
  rescue_gate_new: 3.0,  // same for a track seen once (no velocity yet)
  rescue_across: 0.35,   // max sideways move, in box diagonals (about half a lane)
};

// ---------- small dense linear algebra ----------
const zeros = (r, c) => Array.from({ length: r }, () => new Array(c).fill(0));
const matmul = (A, B) => {
  const r = A.length, c = B[0].length, n = B.length, C = zeros(r, c);
  for (let i = 0; i < r; i++) for (let k = 0; k < n; k++) { const a = A[i][k]; if (a) for (let j = 0; j < c; j++) C[i][j] += a * B[k][j]; }
  return C;
};
const T = (A) => A[0].map((_, j) => A.map((row) => row[j]));
const add = (A, B) => A.map((row, i) => row.map((v, j) => v + B[i][j]));
const inv = (M) => { // Gauss-Jordan
  const n = M.length, A = M.map((row, i) => [...row, ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]];
    const d = A[c][c]; for (let j = 0; j < 2 * n; j++) A[c][j] /= d;
    for (let r = 0; r < n; r++) if (r !== c) { const f = A[r][c]; if (f) for (let j = 0; j < 2 * n; j++) A[r][j] -= f * A[c][j]; }
  }
  return A.map((row) => row.slice(n));
};
const F = (() => { const m = zeros(8, 8); for (let i = 0; i < 8; i++) m[i][i] = 1; for (let i = 0; i < 4; i++) m[i][i + 4] = 1; return m; })();
const H = (() => { const m = zeros(4, 8); for (let i = 0; i < 4; i++) m[i][i] = 1; return m; })();
const WP = 1 / 20, WV = 1 / 160;
const diag = (v) => { const m = zeros(v.length, v.length); v.forEach((x, i) => (m[i][i] = x * x)); return m; };

// Kalman filter on (cx, cy, w, h) and their velocities, as Ultralytics KalmanFilterXYWH.
const KF = {
  initiate(z) {
    const [, , w, h] = z;
    return {
      mean: [...z, 0, 0, 0, 0],
      cov: diag([2 * WP * w, 2 * WP * h, 2 * WP * w, 2 * WP * h, 10 * WV * w, 10 * WV * h, 10 * WV * w, 10 * WV * h]),
    };
  },
  predict(s) {
    const w = s.mean[2], h = s.mean[3];
    const Q = diag([WP * w, WP * h, WP * w, WP * h, WV * w, WV * h, WV * w, WV * h]);
    s.mean = matmul(F, s.mean.map((v) => [v])).map((r) => r[0]);
    s.cov = add(matmul(matmul(F, s.cov), T(F)), Q);
  },
  update(s, z) {
    const w = s.mean[2], h = s.mean[3];
    const R = diag([WP * w, WP * h, WP * w, WP * h]);
    const PHt = matmul(s.cov, T(H));
    const S = add(matmul(H, PHt), R);
    const K = matmul(PHt, inv(S));
    const y = z.map((v, i) => v - s.mean[i]);
    s.mean = s.mean.map((v, i) => v + K[i].reduce((a, k, j) => a + k * y[j], 0));
    s.cov = add(s.cov, matmul(matmul(K, S), T(K)).map((r) => r.map((v) => -v)));
  },
};

// ---------- assignment ----------
// Hungarian algorithm (rectangular, minimisation); returns pairs with cost <= thresh.
function linearAssignment(cost, thresh, m) {
  const n = cost.length;
  if (!n || !m) return { matches: [], ua: [...Array(n).keys()], ub: [...Array(m).keys()] };
  const N = Math.max(n, m), BIG = 1e6;
  const a = zeros(N + 1, N + 1);
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) a[i + 1][j + 1] = i < n && j < m ? (cost[i][j] > thresh ? BIG : cost[i][j]) : BIG / 2;
  const u = new Array(N + 1).fill(0), v = new Array(N + 1).fill(0), p = new Array(N + 1).fill(0), way = new Array(N + 1).fill(0);
  for (let i = 1; i <= N; i++) {
    p[0] = i; let j0 = 0; const minv = new Array(N + 1).fill(Infinity), used = new Array(N + 1).fill(false);
    do {
      used[j0] = true; const i0 = p[j0]; let delta = Infinity, j1 = 0;
      for (let j = 1; j <= N; j++) if (!used[j]) {
        const cur = a[i0][j] - u[i0] - v[j];
        if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
        if (minv[j] < delta) { delta = minv[j]; j1 = j; }
      }
      for (let j = 0; j <= N; j++) if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else minv[j] -= delta;
      j0 = j1;
    } while (p[j0] !== 0);
    do { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  const matches = [], ma = new Set(), mb = new Set();
  for (let j = 1; j <= N; j++) {
    const i = p[j] - 1, jj = j - 1;
    if (i < n && jj < m && cost[i][jj] <= thresh) { matches.push([i, jj]); ma.add(i); mb.add(jj); }
  }
  return { matches, ua: [...Array(n).keys()].filter((i) => !ma.has(i)), ub: [...Array(m).keys()].filter((j) => !mb.has(j)) };
}

function iou(a, b) {
  const iw = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), ih = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (iw <= 0 || ih <= 0) return 0;
  const inter = iw * ih;
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
}
function iouDistance(tracks, dets, fuse) {
  return tracks.map((t) => { const tb = t.box(); return dets.map((d) => { const s = iou(tb, d); return 1 - (fuse ? s * d[4] : s); }); });
}

// ---------- tracks ----------
const TRACKED = 1, LOST = 2, REMOVED = 3;
let NEXT_ID = 1;
class Track {
  constructor(det) {
    this.det = det; this.score = det[4]; this.kf = null; this.state = 0; this.activated = false;
    this.id = 0; this.tLast = 0; this.start = 0;
  }
  static xywh(d) { return [(d[0] + d[2]) / 2, (d[1] + d[3]) / 2, d[2] - d[0], d[3] - d[1]]; }
  box() {
    if (!this.kf) return this.det;
    const [cx, cy, w, h] = this.kf.mean; return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2];
  }
  activate(t, first) { this.id = NEXT_ID++; this.kf = KF.initiate(Track.xywh(this.det)); this.state = TRACKED; this.activated = first; this.tLast = t; this.start = t; }
  update(det, t) { this.det = det; this.score = det[4]; KF.update(this.kf, Track.xywh(det)); this.state = TRACKED; this.activated = true; this.tLast = t; }
}

export class BoTSORT {
  constructor(cfg = CONFIG) { this.cfg = cfg; this.reset(); }
  reset() { this.tracked = []; this.lost = []; this.frame = 0; NEXT_ID = 1; }

  // dets: [[x1,y1,x2,y2,score]], t: seconds, shift: background motion [dx,dy] prev->cur (pixels)
  // axis: unit vector of the road in the image, so the rescue can allow long moves along it only
  update(dets, t, shift = [0, 0], axis = [1, 0]) {
    const c = this.cfg; this.frame++;
    const high = dets.filter((d) => d[4] >= c.track_high_thresh);
    const low = dets.filter((d) => d[4] > c.track_low_thresh && d[4] < c.track_high_thresh);
    const active = this.tracked.filter((tr) => tr.activated), unconfirmed = this.tracked.filter((tr) => !tr.activated);
    const pool = [...active, ...this.lost];
    for (const tr of [...pool, ...unconfirmed]) {
      KF.predict(tr.kf);
      tr.kf.mean[0] += shift[0]; tr.kf.mean[1] += shift[1]; // GMC
    }
    const newTracked = [], newLost = [];
    // 1) high-score detections vs tracked + lost
    let r = linearAssignment(iouDistance(pool, high, c.fuse_score), c.match_thresh, high.length);
    for (const [i, j] of r.matches) { pool[i].update(high[j], t); newTracked.push(pool[i]); }
    const restHigh = r.ub.map((j) => high[j]);
    // 2) low-score detections vs remaining tracked
    const rest = r.ua.map((i) => pool[i]).filter((tr) => tr.state === TRACKED);
    r = linearAssignment(iouDistance(rest, low, false), 0.5, low.length);
    for (const [i, j] of r.matches) { rest[i].update(low[j], t); newTracked.push(rest[i]); }
    for (const i of r.ua) { rest[i].state = LOST; }
    // 3) unconfirmed vs leftover high
    r = linearAssignment(iouDistance(unconfirmed, restHigh, c.fuse_score), 0.7, restHigh.length);
    for (const [i, j] of r.matches) { unconfirmed[i].update(restHigh[j], t); newTracked.push(unconfirmed[i]); }
    // 3b) low-frame-rate rescue (not in BoT-SORT): when the processing rate is low, a vehicle can
    // move further than its own length between processed frames, so boxes stop overlapping.
    // Remaining tracks and detections are matched by centre distance in units of box size.
    if (c.rescue) {
      const lostNow = rest.filter((tr) => tr.state === LOST).concat(r.ua.map((i) => unconfirmed[i]));
      const leftHigh = r.ub.map((j) => restHigh[j]);
      // a new track has no velocity yet, so it gets a wider gate than one whose motion is known
      const dist = lostNow.map((tr) => { const b = tr.box(), s = Math.hypot(b[2] - b[0], b[3] - b[1]);
        const gate = tr.activated ? c.rescue_gate : c.rescue_gate_new;
        return leftHigh.map((d) => {
          const dx = (d[0] + d[2] - b[0] - b[2]) / 2, dy = (d[1] + d[3] - b[1] - b[3]) / 2;
          const along = (dx * axis[0] + dy * axis[1]) / (s * gate), across = (-dx * axis[1] + dy * axis[0]) / (s * c.rescue_across);
          return Math.hypot(along, across);
        }); });
      const r2 = linearAssignment(dist, 1.0, leftHigh.length);
      for (const [i, j] of r2.matches) { lostNow[i].update(leftHigh[j], t); newTracked.push(lostNow[i]); }
      const used = new Set(r2.matches.map(([, j]) => j));
      r = { ub: leftHigh.map((_, j) => j).filter((j) => !used.has(j)) };
      restHigh.splice(0, restHigh.length, ...leftHigh);
    }
    // 4) new tracks
    for (const j of r.ub) {
      const d = restHigh[j];
      if (d[4] < c.new_track_thresh) continue;
      const tr = new Track(d); tr.activate(t, this.frame === 1); newTracked.push(tr);
    }
    // lost pool; unconfirmed tracks that found no match are dropped
    const tracked = new Set(newTracked);
    for (const tr of unconfirmed) if (!tracked.has(tr)) tr.state = REMOVED;
    for (const tr of pool) if (!tracked.has(tr) && tr.state !== REMOVED) { tr.state = LOST; if (t - tr.tLast <= c.track_buffer_s) newLost.push(tr); }
    this.tracked = newTracked; this.lost = newLost;
    return this.tracked.filter((tr) => tr.activated && tr.tLast === t);
  }
}
