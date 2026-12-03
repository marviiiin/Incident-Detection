// Image processing for thermal frames: greyscale, CLAHE (as OpenCV), and camera motion.

export function toGray(rgba, w, h) {
  const g = new Uint8Array(w * h);
  for (let i = 0, j = 0; i < g.length; i++, j += 4) {
    g[i] = (rgba[j] * 299 + rgba[j + 1] * 587 + rgba[j + 2] * 114) / 1000;
  }
  return g;
}

// CLAHE with OpenCV semantics: clipLimit 3.0, 8x8 tiles, bilinear blend of tile maps.
export function clahe(src, w, h, clipLimit = 3.0, tiles = 8) {
  const tw = Math.ceil(w / tiles), th = Math.ceil(h / tiles);
  const luts = new Array(tiles * tiles);
  for (let ty = 0; ty < tiles; ty++) {
    for (let tx = 0; tx < tiles; tx++) {
      const x0 = tx * tw, y0 = ty * th, x1 = Math.min(x0 + tw, w), y1 = Math.min(y0 + th, h);
      const hist = new Int32Array(256);
      let area = 0;
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { hist[src[y * w + x]]++; area++; }
      const lut = new Uint8Array(256);
      if (area > 0) {
        const clip = Math.max(1, Math.floor(clipLimit * area / 256));
        let excess = 0;
        for (let i = 0; i < 256; i++) if (hist[i] > clip) { excess += hist[i] - clip; hist[i] = clip; }
        const add = Math.floor(excess / 256), rest = excess - add * 256;
        for (let i = 0; i < 256; i++) hist[i] += add;
        if (rest > 0) { const step = Math.max(1, Math.floor(256 / rest)); for (let i = 0, r = rest; i < 256 && r > 0; i += step, r--) hist[i]++; }
        let sum = 0; const scale = 255 / area;
        for (let i = 0; i < 256; i++) { sum += hist[i]; lut[i] = Math.min(255, Math.round(sum * scale)); }
      }
      luts[ty * tiles + tx] = lut;
    }
  }
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const fy = (y + 0.5) / th - 0.5;
    let ty0 = Math.floor(fy), ty1 = ty0 + 1; const ay = fy - ty0;
    ty0 = Math.max(0, Math.min(tiles - 1, ty0)); ty1 = Math.max(0, Math.min(tiles - 1, ty1));
    for (let x = 0; x < w; x++) {
      const fx = (x + 0.5) / tw - 0.5;
      let tx0 = Math.floor(fx), tx1 = tx0 + 1; const ax = fx - tx0;
      tx0 = Math.max(0, Math.min(tiles - 1, tx0)); tx1 = Math.max(0, Math.min(tiles - 1, tx1));
      const v = src[y * w + x];
      const a = luts[ty0 * tiles + tx0][v], b = luts[ty0 * tiles + tx1][v];
      const c = luts[ty1 * tiles + tx0][v], d = luts[ty1 * tiles + tx1][v];
      out[y * w + x] = Math.round((1 - ay) * ((1 - ax) * a + ax * b) + ay * ((1 - ax) * c + ax * d));
    }
  }
  return out;
}

// Downsample a grey image by an integer factor (box filter).
export function downsample(g, w, h, f) {
  const W = Math.floor(w / f), H = Math.floor(h / f), out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let s = 0;
    for (let j = 0; j < f; j++) for (let i = 0; i < f; i++) s += g[(y * f + j) * w + x * f + i];
    out[y * W + x] = s / (f * f);
  }
  return { img: out, w: W, h: H };
}

// Camera (drone) motion between two frames, translation only, from the background.
// Patches with texture are chosen away from vehicle boxes and matched by block search.
// Returns {dx, dy, ok}: how far the background moved in full-resolution pixels, prev -> cur.
export function backgroundShift(prev, cur, boxes, guess = [0, 0], factor = 4, radius = 8, patch = 4) {
  const gx0 = Math.round(guess[0] / factor), gy0 = Math.round(guess[1] / factor);
  const { img: A, w, h } = prev, B = cur.img;
  const mask = new Uint8Array(w * h);
  for (const b of boxes) {
    const x0 = Math.max(0, Math.floor((b[0] - 15) / factor)), x1 = Math.min(w - 1, Math.ceil((b[2] + 15) / factor));
    const y0 = Math.max(0, Math.floor((b[1] - 15) / factor)), y1 = Math.min(h - 1, Math.ceil((b[3] + 15) / factor));
    for (let y = y0; y <= y1; y++) mask.fill(1, y * w + x0, y * w + x1 + 1);
  }
  const m = radius + patch + 1 + Math.max(Math.abs(gx0), Math.abs(gy0)), gx = 8, gy = 6, pts = [];
  for (let cy = 0; cy < gy; cy++) for (let cx = 0; cx < gx; cx++) {
    const X0 = m + Math.floor(cx * (w - 2 * m) / gx), X1 = m + Math.floor((cx + 1) * (w - 2 * m) / gx);
    const Y0 = m + Math.floor(cy * (h - 2 * m) / gy), Y1 = m + Math.floor((cy + 1) * (h - 2 * m) / gy);
    let best = 0, bx = -1, by = -1;
    for (let y = Y0; y < Y1; y += 2) for (let x = X0; x < X1; x += 2) {
      if (mask[y * w + x]) continue;
      const gxv = A[y * w + x + 1] - A[y * w + x - 1], gyv = A[(y + 1) * w + x] - A[(y - 1) * w + x];
      const e = Math.min(Math.abs(gxv), Math.abs(gyv)) + 0.1 * (Math.abs(gxv) + Math.abs(gyv));
      if (e > best) { best = e; bx = x; by = y; }
    }
    if (bx >= 0 && best > 2) pts.push([bx, by]);
  }
  const shifts = [];
  for (const [px, py] of pts) {
    let bestS = Infinity, sx = 0, sy = 0;
    for (let dy = gy0 - radius; dy <= gy0 + radius; dy++) for (let dx = gx0 - radius; dx <= gx0 + radius; dx++) {
      let s = 0;
      for (let j = -patch; j <= patch && s < bestS; j++) {
        const ra = (py + j) * w + px, rb = (py + j + dy) * w + px + dx;
        for (let i = -patch; i <= patch; i++) s += Math.abs(A[ra + i] - B[rb + i]);
      }
      if (s < bestS) { bestS = s; sx = dx; sy = dy; }
    }
    shifts.push([sx, sy]);
  }
  if (w - 2 * m < 16 || h - 2 * m < 16 || shifts.length < 6) return { dx: 0, dy: 0, ok: false };
  const med = (a) => { const s = [...a].sort((p, q) => p - q); return s[s.length >> 1]; };
  const mx = med(shifts.map((s) => s[0])), my = med(shifts.map((s) => s[1]));
  const inl = shifts.filter((s) => Math.abs(s[0] - mx) <= 1 && Math.abs(s[1] - my) <= 1);
  if (inl.length < 6 || inl.length < 0.3 * shifts.length) return { dx: 0, dy: 0, ok: false };
  const mean = (a) => a.reduce((p, q) => p + q, 0) / a.length;
  return { dx: mean(inl.map((s) => s[0])) * factor, dy: mean(inl.map((s) => s[1])) * factor, ok: true };
}
